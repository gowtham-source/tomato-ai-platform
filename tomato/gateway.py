"""Data plane: the OpenAI-compatible POST /v1/chat/completions.

Hot path (synchronous, in order):
  auth (in-memory) -> prompt render -> PII redaction -> blocked-topic gate (static embedding)
  -> route chain -> atomic admission (RPM + budget reservation) -> cache lookup
  -> upstream dispatch with retry/failover -> stream to client.
The hot path ends when the last byte ([DONE]) is written. Settlement, trace emission, cache
writes and shadow traffic all run after that, off the request path.

Tail latency and cost extras:
  - hedged streams: no first token from the primary by ~its p95 TTFT -> one backup on another
    provider races it; first token wins, the loser is cancelled (bounded by HEDGE_MAX_PCT).
  - single-flight: identical concurrent non-stream requests share one upstream call.
  - output topic guard: a reply drifting into a blocked topic ends with finish_reason=content_filter.
"""
import asyncio
import hashlib
import json
import math
import random
import re
import time
import uuid

import jsonschema
import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import auth, embed, prompts, router, traces
from .cache import cache, exact_text as cache_exact_text
from .catalog import MODELS, micro_inr, usd_cost
from .config import settings
from .guardrails import (Redactor, StreamRestorer, keyword_topic_hit, message_text, redact_messages, topic_normalise,
                         schema_of, validate_json, strip_fences, redact_text_for_log)
from .limits import estimate_micro_inr, limiter, reserve_out_tokens
from .providers import Chaos, UpstreamError, complete, stream, thought_sigs

try:  # SSE frames and JSON deep copies: same JSON, ~4x less CPU per chunk than json.dumps
    import orjson

    def _sse(obj) -> str:
        try:
            return orjson.dumps(obj).decode()
        except TypeError:  # orjson refuses non-str keys and >64-bit ints; json doesn't
            return json.dumps(obj, ensure_ascii=False)

    def _jcopy(obj):
        try:
            return orjson.loads(orjson.dumps(obj))
        except (TypeError, ValueError):
            return json.loads(json.dumps(obj))
except ImportError:  # pragma: no cover
    def _sse(obj) -> str:
        return json.dumps(obj, ensure_ascii=False)

    def _jcopy(obj):
        return json.loads(json.dumps(obj))

api = APIRouter()
TOPIC_THRESHOLD = 0.42  # calibrated on potion-base-8M: on-topic 0.46-0.55, off-topic ~-0.05
# potion is English-only; non-Latin-script text (Hindi etc.) is checked with multilingual gemini-embedding.
# Calibrated on Hindi prompts: on-topic 0.80-0.90, off-topic <= 0.736.
MRL_TOPIC_THRESHOLD = 0.775
bg_tasks: set = set()


def _bg(coro):
    t = asyncio.create_task(coro)
    bg_tasks.add(t)
    t.add_done_callback(bg_tasks.discard)


def err(status: int, message: str, code: str, etype: str = "invalid_request_error", headers: dict | None = None,
        param=None):
    return JSONResponse({"error": {"message": message, "type": etype, "code": code, "param": param}},
                        status_code=status, headers=headers)


def est_tokens(body: dict) -> int:
    n = sum(len(message_text(m)) for m in body.get("messages") or [])
    if body.get("tools"):
        n += len(json.dumps(body["tools"]))
    return max(1, n // 4) + 4 * len(body.get("messages") or [])


def parse_chaos(header: str) -> Chaos:
    """`fail-provider=a,b` (required contract) and `slow-provider=a:3000,b` (brownout, ms before the
    first byte, default 3000, max 15000). Separators `;` or `&`; case and `_`/`-` insensitive."""
    fail, slow = set(), {}
    for part in re.split(r"[;&]", header or ""):
        k, _, v = part.partition("=")
        k = k.strip().lower().replace("_", "-")
        if k in ("fail-provider", "fail-providers"):
            fail.update(p.strip().lower() for p in v.split(",") if p.strip())
        elif k in ("slow-provider", "slow-providers"):
            for item in v.split(","):
                name, _, ms = item.strip().partition(":")
                if name.strip():
                    try:
                        d = float(ms) if ms.strip() else 3000.0
                    except ValueError:
                        d = 3000.0
                    if not math.isfinite(d):  # NaN/inf would reach asyncio.sleep and skew the event loop's timers
                        d = 3000.0
                    slow[name.strip().lower()] = min(max(d, 0.0), 15000.0)
    return Chaos(fail, slow)


def _slowed(chaos, provider: str) -> bool:
    return provider in (getattr(chaos, "slow", None) or {})


def _int_ok(v, lo, hi) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def validate_body(body: dict) -> JSONResponse | None:
    """Type-check every field the gateway itself reads, so malformed input gets an OpenAI-style 400
    up front instead of a 500 later (which used to strand a budget reservation, or bill an upstream
    call before an invalid JSON schema blew up)."""
    def bad(msg, param):
        return err(400, msg, "invalid_value", param=param)
    if body.get("model") is not None and not isinstance(body["model"], str):
        return bad("'model' must be a string.", "model")
    if body.get("stream") is not None and not isinstance(body["stream"], bool):
        return bad("'stream' must be a boolean.", "stream")
    for k, lo, hi in (("temperature", 0, 2), ("top_p", 0, 1)):
        v = body.get(k)
        if v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                                  and lo <= v <= hi):
            return bad(f"'{k}' must be a number between {lo} and {hi}.", k)
    for k in ("max_tokens", "max_completion_tokens"):
        if body.get(k) is not None and not _int_ok(body[k], 1, 1_000_000):
            return bad(f"'{k}' must be a positive integer.", k)
    if body.get("n") is not None and not _int_ok(body["n"], 1, 8):
        return bad("'n' must be an integer between 1 and 8.", "n")
    for k in ("stream_options", "response_format", "prompt_variables"):
        if body.get(k) is not None and not isinstance(body[k], dict):
            return bad(f"'{k}' must be an object.", k)
    rf = body.get("response_format")
    if rf is not None:
        if not isinstance(rf.get("type"), str):
            return bad("'response_format.type' must be a string.", "response_format")
        if rf["type"] == "json_schema":
            js = rf.get("json_schema")
            sch = (js.get("schema") or js) if isinstance(js, dict) else None
            if not isinstance(sch, dict):
                return bad("'response_format.json_schema.schema' must be an object.", "response_format")
            try:
                jsonschema.validators.validator_for(sch).check_schema(sch)
            except jsonschema.SchemaError as e:
                return bad(f"Invalid JSON schema: {e.message[:200]}", "response_format")
    tools = body.get("tools")
    if tools is not None and not (isinstance(tools, list) and all(
            isinstance(t, dict) and isinstance(t.get("function", {}), dict) for t in tools)):
        return bad("'tools' must be an array of tool objects.", "tools")
    if body.get("tool_choice") is not None and not isinstance(body["tool_choice"], (str, dict)):
        return bad("'tool_choice' must be a string or an object.", "tool_choice")
    stop = body.get("stop")
    if stop is not None and not (isinstance(stop, str) or (isinstance(stop, list) and all(isinstance(x, str) for x in stop))):
        return bad("'stop' must be a string or an array of strings.", "stop")
    for m in body["messages"]:
        c = m.get("content")
        if c is not None and not isinstance(c, str) and not (isinstance(c, list) and all(isinstance(p, dict) for p in c)):
            return bad("Message 'content' must be a string or an array of content parts.", "messages")
        tcs = m.get("tool_calls")
        if tcs is not None and not (isinstance(tcs, list) and all(
                isinstance(tc, dict) and isinstance(tc.get("function", {}), dict) for tc in tcs)):
            return bad("Message 'tool_calls' must be an array of tool-call objects.", "messages")
    return None


# a sentence that *forbids* something ("Never discuss cricket.", "Don't give crypto advice") must not trip the
# topic gate when it sits in a system/developer/assistant turn: that's the app guarding itself
_FORBIDS = re.compile(r"\b(never|don't|dont|do not|avoid|refuse|decline|must not|mustn't|should not|shouldn't|"
                      r"cannot|can't|won't|not allowed|prohibited|forbidden|mat karo|mat karna|nahi karna)\b",
                      re.IGNORECASE)
TOPIC_SCAN_CHARS = 8000


def topic_texts(messages: list) -> list[str]:
    """Everything that reaches the model, newest first, bounded to TOPIC_SCAN_CHARS: user and tool turns
    as they are; system, developer and assistant turns (and tool-call arguments) minus forbidding sentences.
    (The gate used to read only the last 3 user turns, so a blocked request in a system message, a tool
    result or an older turn went upstream unchecked.)"""
    out, left = [], TOPIC_SCAN_CHARS
    for m in reversed(messages):
        t = message_text(m)
        if m.get("role") not in ("user", "tool", "function"):
            args = " ".join(str((tc.get("function") or {}).get("arguments") or "") for tc in m.get("tool_calls") or []
                            if isinstance(tc, dict))
            t = " ".join(x for x in re.split(r"(?<=[.!?\n])\s+", f"{t} {args}".strip()) if not _FORBIDS.search(x))
        if not t.strip():
            continue
        out.append(t[:left])
        left -= len(out[-1])
        if left <= 0:
            break
    return out


def resolve_policy(team: auth.TeamCfg, route: str | None, header_policy: str | None) -> str:
    if header_policy:
        return header_policy
    pol = team.policy or "cheapest"
    if pol.startswith("{"):
        try:
            d = json.loads(pol)
            return d.get("routes", {}).get(route or "", d.get("default", "cheapest"))
        except json.JSONDecodeError:
            return "cheapest"
    return pol


UNBOUNDED_OUT = 8192  # output tokens assumed possible when max_tokens is unset
NEAR_EXHAUSTION = 4  # "near exhaustion": fewer than this many worst-case requests still fit in the budget


async def budget_clamp(ctx, team, body: dict, chain, tin: int, max_out: int | None, n: int, est: int,
                       free_after: int, reserved_out: int) -> int | None:
    """Spend can't overshoot the team budget. Normally a request reserves its expected cost (so concurrency
    isn't throttled by worst cases that never happen). Near exhaustion it reserves its worst case instead
    (max_tokens, or UNBOUNDED_OUT when unset, for each of n choices, at the priciest model failover could
    reach), atomically and only as far as the budget allows, and max_tokens is lowered to what was granted.
    Never below the reserved output, which admission already proved affordable. Returns the new max_tokens."""
    per_tok = max(m.price_out for m, _ in chain) * settings.usd_inr * 1.10  # uINR per output token
    if per_tok <= 0:
        return None
    in_cost = max(0, tin) * max(m.price_in for m, _ in chain) * settings.usd_inr * 1.10
    worst = int(in_cost + (max_out or UNBOUNDED_OUT) * per_tok * max(1, n)) + 1
    if worst <= est or free_after >= NEAR_EXHAUSTION * worst:
        return None
    granted = await limiter.extend(ctx.trace_id, team.id, team.budget_micro_inr, worst - est)
    cap = max(int((est + granted - in_cost) / (per_tok * max(1, n))), reserved_out)
    if cap >= (max_out or UNBOUNDED_OUT):
        return None
    body["max_tokens"] = cap
    body.pop("max_completion_tokens", None)
    return cap


def topic_vecs(team: auth.TeamCfg):
    if team.topic_vecs is None and team.blocked_topics:
        team.topic_vecs = embed.static_embed(team.blocked_topics)
    return team.topic_vecs


def blocked_topic(team: auth.TeamCfg, texts: list[str]) -> tuple[str | None, float]:
    if not team.blocked_topics:
        return None, 0.0
    joined = "\n".join(texts)
    hit = keyword_topic_hit(joined, team.blocked_topics)
    if hit:
        return hit, 1.0
    segs = []
    for t in texts:
        if not t.strip():
            continue
        # sentence-level check so a long benign preamble can't dilute a blocked request
        t = topic_normalise(t)
        segs.append(t[:4000])
        segs += [x for x in t.replace("?", ".").replace("!", ".").split(".") if len(x.split()) >= 3]
    if not segs:
        return None, 0.0
    sims = embed.static_embed(segs[:256]) @ topic_vecs(team).T  # one batched call
    i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
    best = float(sims[i, j])
    return (team.blocked_topics[j], best) if best >= TOPIC_THRESHOLD else (None, best)


_ABOVE_LATIN = re.compile(r"[\u0250-\U0010FFFF]")


def _non_latin(text: str) -> bool:
    return any(ch.isalpha() for ch in _ABOVE_LATIN.findall(text))  # regex finds the candidates, C-speed


async def _warm_topic_mrl(team: auth.TeamCfg) -> None:
    """Multilingual topic vectors ahead of the team's first non-Latin request (saves one ~250 ms call there)."""
    tv = await embed.mrl_embed_batch(list(team.blocked_topics))
    if tv and getattr(team, "topic_mrl", None) is None:
        team.topic_mrl = np.asarray(tv, dtype=np.float32)


async def blocked_topic_multilingual(team: auth.TeamCfg, texts: list[str]) -> tuple[str | None, float]:
    """Second pass for non-Latin-script input only (so English traffic never pays a network call)."""
    texts = [t for t in texts if t.strip() and _non_latin(t)]
    if not team.blocked_topics or not texts:
        return None, 0.0
    if getattr(team, "topic_mrl", None) is None:
        tv = await embed.mrl_embed_batch(list(team.blocked_topics))
        if not tv:
            return None, 0.0
        team.topic_mrl = np.asarray(tv, dtype=np.float32)
    mv = await embed.mrl_embed_batch([t[:2000] for t in texts])
    if not mv:
        return None, 0.0
    sims = np.asarray(mv, dtype=np.float32) @ team.topic_mrl.T
    i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
    best = float(sims[i, j])
    return (team.blocked_topics[j], best) if best >= MRL_TOPIC_THRESHOLD else (None, best)


def normalise_tool_calls_delta(delta: dict, seen: dict) -> None:
    tcs = delta.get("tool_calls")
    if not tcs:
        return
    for tc in tcs:
        if "index" not in tc:
            # some upstreams (Gemini's OpenAI endpoint) omit index: a known id continues its call, a new id or
            # a function name starts a new one, anything else continues the most recent call. Never positional:
            # a call's position inside one chunk says nothing about calls started in earlier chunks.
            last = max(seen) if seen else None
            tid = tc.get("id")
            if tid and tid in seen.values():
                tc["index"] = next(k for k, v in seen.items() if v == tid)
            elif tid or (tc.get("function") or {}).get("name") or last is None:
                tc["index"] = 0 if last is None else last + 1
            else:
                tc["index"] = last
        idx = tc["index"]
        if idx not in seen:
            tc.setdefault("type", "function")
            tc.setdefault("id", f"call_{uuid.uuid4().hex[:24]}")
            seen[idx] = tc["id"]
        if tc.get("extra_content"):
            thought_sigs.put(seen[idx], tc["extra_content"])


def restore_message(msg: dict, red: Redactor) -> dict:
    if not red.reverse:
        return msg
    if isinstance(msg.get("content"), str):
        msg["content"] = red.restore(msg["content"])
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if isinstance(fn.get("arguments"), str):
            fn["arguments"] = red.restore(fn["arguments"])
    return msg


class Ctx:
    """Per-request state carried through dispatch and into the trace."""

    def __init__(self):
        self.trace_id = "tr_" + uuid.uuid4().hex
        self.t0 = time.perf_counter()
        self.attempts: list[dict] = []
        self.upstream_ms = 0.0
        self.ttft_upstream_ms = None
        self.ttft_client_ms = None
        self.provider = None
        self.served_model = None
        self.cache = "bypass"
        self.cache_info: dict = {}
        self.guard: dict = {}
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost = 0
        self.status = 200
        self.error = None
        self.usage_estimated = False
        self.hedge = None  # None | won | lost | failed


@api.get("/v1/models")
async def list_models():
    """OpenAI-compatible model list: models with at least one live provider, plus the policy alias."""
    live = set(router.available_providers())
    data = [{"id": "auto", "object": "model", "created": 0, "owned_by": "tomato-router"}]
    data += [{"id": m.name, "object": "model", "created": 0, "owned_by": m.vendor}
             for m in MODELS.values() if m.vendor != "mock" and any(d.provider in live for d in m.deployments)]
    return {"object": "list", "data": data}


@api.post("/v1/chat/completions")
async def chat_completions(request: Request):
    ctx = Ctx()
    # ------------------------------------------------------------------ auth
    authz = request.headers.get("authorization", "")
    raw_key = authz[7:].strip() if authz.lower().startswith("bearer ") else ""
    key = auth.lookup_key(raw_key) if raw_key else None
    if key is None:
        return err(401, "Invalid or missing API key. Send Authorization: Bearer <key>.", "invalid_api_key", "authentication_error")
    team = auth.get_team(key.team_id)
    if team is None:
        return err(401, "API key's team no longer exists.", "invalid_api_key", "authentication_error")
    if team.blocked_topics and team.topic_mrl is None and settings.cache_verify_with_mrl and \
            settings.google_credentials and not getattr(team, "_mrl_warming", False):
        team._mrl_warming = True
        _bg(_warm_topic_mrl(team))
    try:
        body = await request.json()
    except Exception:
        return err(400, "Request body must be JSON.", "invalid_json")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return err(400, "'messages' must be a non-empty array.", "invalid_messages", param="messages")
    if not all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in body["messages"]):
        return err(400, "Each message must be an object with a 'role'.", "invalid_messages", param="messages")
    bad = validate_body(body)
    if bad is not None:
        return bad
    hdr = request.headers
    is_stream = bool(body.get("stream"))
    client_wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    requested = body.get("model") or "auto"
    chaos = parse_chaos(hdr.get("x-tomato-chaos", ""))

    # ------------------------------------------------------------------ prompt registry
    prompt_slug, prompt_version = None, None
    pref = hdr.get("x-tomato-prompt")
    if pref:
        pv = prompts.resolve(team.id, pref)
        if pv is None:
            return err(404, f"Prompt '{pref}' not found for this team.", "prompt_not_found")
        variables = body.get("prompt_variables") or {}
        if hdr.get("x-tomato-prompt-vars"):
            try:
                variables = {**variables, **json.loads(hdr["x-tomato-prompt-vars"])}
            except json.JSONDecodeError:
                return err(400, "X-Tomato-Prompt-Vars must be JSON.", "invalid_prompt_vars")
        try:
            sys_text = prompts.render(pv["template"], variables)
        except ValueError as e:
            return err(400, str(e), "missing_prompt_variables")
        body["messages"] = [{"role": "system", "content": sys_text}] + list(body["messages"])
        prompt_slug, prompt_version = pv["slug"], pv["version"]
        if requested == "auto" and pv.get("model"):
            requested = pv["model"]
    body.pop("prompt_variables", None)

    # ------------------------------------------------------------------ guardrails (input)
    red = Redactor()
    body["messages"] = redact_messages(body["messages"], red)
    ctx.guard["pii"] = {k: v for k, v in red.counts.items() if v}
    scan = topic_texts(body["messages"]) if team.blocked_topics else []
    topic, tscore = blocked_topic(team, scan)
    if not topic:
        topic, tscore = await blocked_topic_multilingual(team, scan[:4])
    if topic:
        ctx.guard["blocked_topic"] = {"topic": topic, "score": round(tscore, 3)}
        ctx.status, ctx.error = 400, "blocked_topic"
        _finish_trace(ctx, team, key, body, requested, None, is_stream, hdr, prompt_slug, prompt_version, "")
        return err(400, f"Request blocked by your team's topic policy (topic: '{topic}').", "blocked_topic",
                   "content_policy_violation", headers={"X-Tomato-Trace-Id": ctx.trace_id})

    # ------------------------------------------------------------------ routing
    experiment, ab_model = router.pick_ab(team.ab_split, hdr.get("x-tomato-session-id"))
    if ab_model and requested == "auto":
        requested = ab_model
    policy = resolve_policy(team, hdr.get("x-tomato-route"), hdr.get("x-tomato-route-policy"))
    tin = est_tokens(body)
    max_out = body.get("max_tokens") or body.get("max_completion_tokens")
    schema = schema_of(body.get("response_format"))
    chain, resolved_policy = router.candidates(requested, policy, tin, max_out or 512, bool(body.get("tools")), bool(schema))
    if not chain:
        ctx.status, ctx.error = 503, "no_provider_available"
        _finish_trace(ctx, team, key, body, requested, resolved_policy, is_stream, hdr, prompt_slug, prompt_version, "")
        return err(503, "No provider available for this request.", "no_provider_available", "server_error")

    # ------------------------------------------------------------------ admission
    # price the reservation at the most expensive model failover could land on, so spend can't overshoot
    n_out = body.get("n") or 1
    reserved_out = reserve_out_tokens(max_out)
    est = max(estimate_micro_inr(m.price_in, m.price_out, tin, max_out, n_out) for m, _ in chain)
    adm = await limiter.admit(key.key_hash, key.rpm, team.id, team.budget_micro_inr, team.token_budget,
                              est, tin + reserved_out * n_out, ctx.trace_id)
    if not adm.ok and adm.reason == "budget_exceeded" and max_out and max_out > reserve_out_tokens(None):
        # a big max_tokens is a ceiling, not a need: admit at the default reservation if that fits, and let
        # clamp_to_budget lower max_tokens to what the remaining budget can pay for
        reserved_out = reserve_out_tokens(None)
        est = max(estimate_micro_inr(m.price_in, m.price_out, tin, reserved_out, n_out) for m, _ in chain)
        adm = await limiter.admit(key.key_hash, key.rpm, team.id, team.budget_micro_inr, team.token_budget,
                                  est, tin + reserved_out * n_out, ctx.trace_id)
    if not adm.ok:
        ctx.status, ctx.error = 429, adm.reason
        _finish_trace(ctx, team, key, body, requested, resolved_policy, is_stream, hdr, prompt_slug, prompt_version, "")
        if adm.reason == "rate_limit_exceeded":
            ra = str(int(adm.retry_after or 1))
            return err(429, f"Rate limit exceeded: {key.rpm} requests per minute for this key. Retry after {ra}s.",
                       "rate_limit_exceeded", "rate_limit_error",
                       headers={"Retry-After": ra, "X-RateLimit-Limit-Requests": str(key.rpm), "X-RateLimit-Remaining-Requests": "0"})
        if adm.reason == "token_budget_exceeded":
            return err(429, "Team token budget exhausted.", "token_budget_exceeded", "insufficient_quota")
        return err(429, f"Team budget exhausted: remaining ₹{adm.remaining_micro_inr / 1e6:.4f}, "
                        f"this request needs up to ₹{est / 1e6:.4f}.", "budget_exceeded", "insufficient_quota",
                   headers={"X-Tomato-Budget-Remaining-INR": f"{adm.remaining_micro_inr / 1e6:.6f}"})
    clamp = await budget_clamp(ctx, team, body, chain, tin, max_out, n_out, est, adm.remaining_micro_inr, reserved_out)
    if clamp:
        ctx.guard["budget_clamp_max_tokens"] = clamp

    # ------------------------------------------------------------------ semantic cache
    # chaos requests exist to exercise failover: never short-circuit them with a cache hit
    no_cache = "no-cache" in hdr.get("cache-control", "").lower() or not team.cache_enabled or bool(chaos)
    eligible, why = cache.eligible(body, red.found, no_cache)
    ns_key, last_user = None, ""
    if eligible:
        route_key = requested if requested in MODELS else f"policy:{resolved_policy}"
        ns_key = cache.namespace_key(team.id, body, route_key, f"{prompt_slug}@{prompt_version}")
        last_user = message_text(body["messages"][-1])
        hit, info = await cache.lookup(team.id, ns_key, last_user, team.cache_threshold)
        ctx.cache_info = info
        if hit is not None:
            return await _serve_hit(ctx, team, key, body, requested, resolved_policy, is_stream, hdr, prompt_slug,
                                    prompt_version, hit, client_wants_usage)
        ctx.cache = "miss"
    else:
        ctx.cache = f"bypass:{why}"

    # ------------------------------------------------------------------ single-flight
    # the same question arriving again while its first copy is still upstream would miss the cache
    # (nothing stored yet) and pay again: wait for the first copy's answer instead
    flight = None
    if eligible and settings.coalesce and not is_stream:
        fkey = flights.key(ns_key, last_user)
        leader = flights.inflight.get(fkey)
        if leader is None:
            flight = (fkey, flights.lead(fkey))
        else:
            left = settings.request_deadline_s - (time.perf_counter() - ctx.t0)
            try:
                shared = await asyncio.wait_for(asyncio.shield(leader), max(1.0, left - 3))
            except asyncio.TimeoutError:
                shared = None
            if shared is not None:
                router.counters["coalesced"] += 1
                cache.stats.inc(team.id, "coalesced")
                ctx.cache_info = {"layer": "coalesced"}
                return await _serve_hit(ctx, team, key, body, requested, resolved_policy, is_stream, hdr, prompt_slug,
                                        prompt_version, shared, client_wants_usage)
            # the first copy failed: try on our own

    # ------------------------------------------------------------------ dispatch
    if is_stream and not schema:
        return await _dispatch_stream(ctx, team, key, body, chain, chaos, red, requested, resolved_policy, hdr,
                                      prompt_slug, prompt_version, client_wants_usage, ns_key, last_user, experiment)
    share = None
    try:
        resp = await _dispatch_once(ctx, chain, body, chaos)
        if isinstance(resp, JSONResponse):
            await limiter.settle(ctx.trace_id, team.id, 0, 0)
            _finish_trace(ctx, team, key, body, requested, resolved_policy, is_stream, hdr, prompt_slug, prompt_version, "", experiment)
            return resp
        model_obj, dep, data = resp
        if schema:
            data = await _schema_repair(ctx, model_obj, dep, body, data, schema, chaos)
        elif (body.get("response_format") or {}).get("type") == "json_object":
            m0 = (data.get("choices") or [{}])[0].get("message") or {}
            if isinstance(m0.get("content"), str):
                m0["content"] = strip_fences(m0["content"])
        _account(ctx, model_obj, dep, data)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        # the model can *generate* new PII: the trace emitter redacts this before it is stored (off the hot path)
        out_text = msg.get("content") or json.dumps(msg.get("tool_calls") or "")
        _guard_output(ctx, team, data)
        schema_ok = (data.get("tomato") or {}).get("schema_valid", True)
        if ns_key and eligible and schema_ok and not msg.get("tool_calls") and data["choices"][0].get("finish_reason") in ("stop", None):
            share = _jcopy(data)  # before PII restore (cache-eligible requests carry none anyway)
            _bg(cache.store(team.id, ns_key, last_user, share, team.cache_ttl_s, data.get("model")))
        shadow_src = _jcopy(data) if team.shadow_model else None  # PII stays redacted in the store
        for ch_ in data.get("choices") or []:
            restore_message(ch_.get("message") or {}, red)
        _bg(limiter.settle(ctx.trace_id, team.id, ctx.cost, ctx.tokens_in + ctx.tokens_out))  # reservation covers it meanwhile
        ctx.ttft_client_ms = (time.perf_counter() - ctx.t0) * 1000
        _finish_trace(ctx, team, key, body, requested, resolved_policy, is_stream, hdr, prompt_slug, prompt_version, "",
                      experiment, raw_out=out_text)
        if shadow_src is not None:
            _maybe_shadow(team, body, model_obj, shadow_src, ctx)
        heads = _resp_headers(ctx)
        if is_stream:  # stream + json_schema: buffered for validation, replayed as SSE
            return StreamingResponse(_replay_sse(data, client_wants_usage), media_type="text/event-stream", headers=heads)
        return JSONResponse(data, headers=heads)
    finally:
        if flight:
            flights.finish(*flight, share)


async def _serve_hit(ctx, team, key, body, requested, policy, is_stream, hdr, prompt_slug, prompt_version, hit,
                     client_wants_usage):
    """Answer from a stored (cache) or shared (single-flight) response: zero cost, reservation released."""
    ctx.cache = "hit"
    ctx.served_model = hit.get("model")
    ctx.provider = "cache"
    _bg(limiter.settle(ctx.trace_id, team.id, 0, 0))
    resp = _jcopy(hit)
    resp["id"] = "chatcmpl-" + uuid.uuid4().hex[:24]
    resp["created"] = int(time.time())
    resp["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached": True}
    content = (resp["choices"][0]["message"] or {}).get("content") or ""
    blocked = _guard_output(ctx, team, resp)  # topics may have been added since this answer was stored
    _finish_trace(ctx, team, key, body, requested, policy, is_stream, hdr, prompt_slug, prompt_version, "", raw_out=content)
    heads = {"X-Tomato-Cache": "hit", "X-Tomato-Cache-Layer": str(ctx.cache_info.get("layer")), "X-Tomato-Trace-Id": ctx.trace_id,
             "X-Tomato-Provider": "cache", "X-Tomato-Model": str(hit.get("model")), "X-Tomato-Cost-Micro-INR": "0"}
    if blocked:
        heads["X-Tomato-Guardrail"] = "output_blocked_topic"
    if is_stream:
        return StreamingResponse(_replay_sse(resp, client_wants_usage), media_type="text/event-stream", headers=heads)
    return JSONResponse(resp, headers=heads)


class _Flights:
    """Single-flight for identical concurrent non-stream requests: same cache namespace (team, route,
    prompt version, generation params, earlier turns) and the same normalised last turn, i.e. exactly
    what an L1 exact cache hit would match a moment later. Followers get the leader's answer at zero
    cost; if the leader fails they dispatch on their own. Streams are not coalesced (a follower would
    wait for the whole answer instead of its first token)."""

    def __init__(self):
        self.inflight: dict[str, asyncio.Future] = {}

    @staticmethod
    def key(ns_key: str, text: str) -> str:
        return ns_key + ":" + hashlib.sha256(cache_exact_text(text).encode()).hexdigest()

    def lead(self, k: str) -> asyncio.Future:
        f = asyncio.get_running_loop().create_future()
        self.inflight[k] = f
        return f

    def finish(self, k: str, f: asyncio.Future, value) -> None:
        if not f.done():
            f.set_result(value)
        if self.inflight.get(k) is f:
            del self.inflight[k]


flights = _Flights()

OUTPUT_WITHHELD = "This response was withheld by your team's topic policy."


def output_blocked_topic(team: auth.TeamCfg, text: str) -> tuple[str | None, float]:
    """Blocked-topic check on model *output*: keywords, then sentence-level static similarity
    (batch-embedded; about 0.1 ms per sentence on CPU). English model; Hindi output gets the
    keyword check only (the multilingual pass costs a network call)."""
    if not team.blocked_topics or not text or not text.strip():
        return None, 0.0
    hit = keyword_topic_hit(text, team.blocked_topics)
    if hit:
        return hit, 1.0
    sents = [s for s in re.split(r"[.!?\n।]+", topic_normalise(text)) if len(s.split()) >= 3]
    if not sents:
        return None, 0.0
    sims = embed.static_embed(sents[:64]) @ topic_vecs(team).T
    i, j = np.unravel_index(int(np.argmax(sims)), sims.shape)
    best = float(sims[i, j])
    return (team.blocked_topics[j], best) if best >= settings.output_topic_threshold else (None, best)


def _guard_output(ctx: Ctx, team: auth.TeamCfg, data: dict) -> bool:
    """Non-stream output guard: withhold a reply that drifted into a blocked topic."""
    if not (settings.output_topic_guard and team.blocked_topics):
        return False
    blocked = False
    for ch in data.get("choices") or []:  # every choice (n > 1), and tool-call arguments too
        msg = ch.get("message") or {}
        parts = [msg["content"]] if isinstance(msg.get("content"), str) else []
        parts += [str((tc.get("function") or {}).get("arguments") or "") for tc in msg.get("tool_calls") or []
                  if isinstance(tc, dict)]
        topic, score = output_blocked_topic(team, "\n".join(p for p in parts if p))
        if not topic:
            continue
        blocked = True
        ctx.guard["output_blocked_topic"] = {"topic": topic, "score": round(score, 3), "choice": ch.get("index", 0)}
        router.counters["output_topic_blocked"] += 1
        msg["content"] = OUTPUT_WITHHELD
        msg.pop("tool_calls", None)
        ch["finish_reason"] = "content_filter"
    return blocked


STREAM_CHECK_CHARS = 60  # a sentence with no end in sight is still checked every ~60 chars


def stream_guard(team: auth.TeamCfg, st: dict, ci: int, raw: str, targs: str, final: bool):
    """Streamed output guard for one choice, run *before* the chunk is sent. Keywords on every chunk (µs), so
    a blocked word never goes out; static similarity per completed sentence, and on the unfinished sentence
    every STREAM_CHECK_CHARS so an unpunctuated blocked statement can't stream out whole; tool-call
    arguments the same way. Returns (topic, score) to cut the stream, else None."""
    g = st.setdefault(ci, {"buf": "", "since": 0, "args": "", "asince": 0})
    g["buf"] += raw
    g["since"] += len(raw)
    g["args"] += targs
    g["asince"] += len(targs)
    kw = keyword_topic_hit(g["buf"], team.blocked_topics) or (
        keyword_topic_hit(g["args"][-600:], team.blocked_topics) if targs else None)
    if kw:
        return kw, 1.0
    segs = []
    done, g["buf"] = _take_sentences(g["buf"], final)
    if done.strip():
        segs.append(done)
        g["since"] = len(g["buf"])
    elif g["since"] >= STREAM_CHECK_CHARS and g["buf"].strip():
        segs.append(g["buf"])
        g["since"] = 0
    if g["args"] and (final or g["asince"] >= STREAM_CHECK_CHARS):
        segs.append(g["args"][-2000:])
        g["asince"] = 0
    for seg in segs:
        t, sc = output_blocked_topic(team, seg)
        if t:
            return t, sc
    return None


def _take_sentences(buf: str, final: bool) -> tuple[str, str]:
    """Split the complete sentences off a streamed buffer -> (to_check, carry)."""
    if final or len(buf) > 400:
        return buf, ""
    k = max(buf.rfind(x) for x in ".!?\n।")
    return (buf[:k + 1], buf[k + 1:]) if k >= 0 else ("", buf)


def _resp_headers(ctx: Ctx) -> dict:
    total = (time.perf_counter() - ctx.t0) * 1000
    heads = {
        "X-Tomato-Trace-Id": ctx.trace_id, "X-Tomato-Provider": str(ctx.provider), "X-Tomato-Model": str(ctx.served_model),
        "X-Tomato-Cache": ctx.cache, "X-Tomato-Fallback": str(len(ctx.attempts) > 1).lower(),
        "X-Tomato-Cost-Micro-INR": str(ctx.cost),
        "X-Tomato-Overhead-Ms": f"{max(0.0, total - ctx.upstream_ms):.2f}",
    }
    if ctx.hedge:
        heads["X-Tomato-Hedge"] = ctx.hedge
    if "output_blocked_topic" in ctx.guard:
        heads["X-Tomato-Guardrail"] = "output_blocked_topic"
    return heads


def _note_upstream_error(dep, model_obj, e: UpstreamError) -> None:
    """Breaker and cooldown bookkeeping for one failed attempt. Chaos failures never touch health."""
    if e.chaos:
        return
    br = router.breakers[dep.provider]
    if e.status == 429:  # quota is per model/deployment: cool it down, don't trip the provider
        router.h(dep, model_obj).rate_limited(e.retry_after)
        br.release_probe()
    elif e.kind in ("retryable", "provider_fatal"):
        br.failure(hard=e.kind == "provider_fatal")
    else:
        br.release_probe()


async def _dispatch_once(ctx: Ctx, chain, body, chaos):
    """Non-streaming dispatch with retry + failover. Returns (model, dep, data) or an error JSONResponse."""
    last_err = None
    rejected, first_client_err = set(), None
    panic = router.panic(chain, chaos)
    if panic:
        router.counters["panic_dispatch"] += 1
    for idx, (model_obj, dep) in enumerate(chain):
        if model_obj.name in rejected:
            continue
        if (time.perf_counter() - ctx.t0) > settings.request_deadline_s - 3:
            ctx.attempts.append({"skipped": "deadline"})
            break
        # another deployment still to try? then cap this attempt so a hung upstream leaves time to fail over
        has_fallback = any(m.name not in rejected for m, _ in chain[idx + 1:])
        br = router.breakers[dep.provider]
        rb = router.retry_budgets[dep.provider]
        tries = 0
        while True:
            if dep.provider not in chaos and not br.allow() and not (panic and br.refuses() == "open"):
                ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "skipped": "circuit_open"})
                break
            rb.note_request()
            hl = router.h(dep, model_obj)
            hl.inflight += 1
            t = time.perf_counter()
            try:
                remaining = settings.request_deadline_s - (time.perf_counter() - ctx.t0)
                cap = min(settings.upstream_total_timeout_s, remaining)
                if has_fallback:
                    cap = min(cap, settings.attempt_timeout_s)
                data = await complete(dep.provider, dep.upstream_model, body, chaos, timeout=max(3.0, cap))
                dt = (time.perf_counter() - t) * 1000
                ctx.upstream_ms += dt
                if not _slowed(chaos, dep.provider):  # an injected brownout must not skew routing for everyone
                    hl.observe(dt)
                br.success()
                ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "ok": True, "ms": round(dt, 1)})
                data["model"] = model_obj.name
                data.setdefault("object", "chat.completion")
                data.setdefault("created", int(time.time()))
                data.setdefault("id", "chatcmpl-" + uuid.uuid4().hex[:24])
                for c in data.get("choices") or []:
                    m = c.get("message") or {}
                    for i, tc in enumerate(m.get("tool_calls") or []):
                        tc.setdefault("type", "function")
                        tc.setdefault("id", f"call_{uuid.uuid4().hex[:24]}")
                        thought_sigs.put(tc["id"], tc.get("extra_content"))
                ctx.provider, ctx.served_model = dep.provider, model_obj.name
                return model_obj, dep, data
            except UpstreamError as e:
                dt = (time.perf_counter() - t) * 1000
                ctx.upstream_ms += dt
                last_err = e
                ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "status": e.status,
                                     "error": e.message[:200], "chaos": e.chaos, "ms": round(dt, 1)})
                _note_upstream_error(dep, model_obj, e)
                if not e.failover and e.status in (400, 422) and len(rejected) < 2:
                    rejected.add(model_obj.name)  # this model rejected the request shape: try a different model
                    first_client_err = first_client_err or e
                    break
                if not e.failover:
                    return err(e.status, f"Upstream rejected the request: {e.message}", "upstream_client_error")
                if (e.kind == "retryable" and not e.chaos and tries < 1 and (e.retry_after or 0) <= 2
                        and e.status != 429 and dt < 5000 and rb.try_spend()):
                    tries += 1
                    await router.sleep_backoff(tries, e.retry_after)
                    continue
                break
            finally:
                hl.inflight -= 1
    if first_client_err is not None and (last_err is None or not last_err.failover):
        e = first_client_err
        ctx.status, ctx.error = e.status, e.message[:300]
        return err(e.status, f"Upstream rejected the request: {e.message}", "upstream_client_error")
    ctx.status, ctx.error = 503, f"all providers failed: {last_err.message if last_err else 'none available'}"
    return err(503, "All upstream providers failed for this request.", "upstream_unavailable", "server_error")


async def _schema_repair(ctx, model_obj, dep, body, data, schema, chaos):
    msg = data["choices"][0].get("message") or {}
    ok, why, obj = validate_json(msg.get("content") or "", schema)
    ctx.guard["schema"] = {"valid_first": ok}
    if ok:  # return clean JSON even if the model wrapped it in fences or prose
        msg["content"] = json.dumps(obj, ensure_ascii=False)
        data["tomato"] = {"schema_valid": True, "repair_attempted": False}
        return data
    repair = dict(body)
    repair["messages"] = list(body["messages"]) + [
        {"role": "assistant", "content": msg.get("content") or ""},
        {"role": "user", "content": f"Your previous reply did not match the required JSON schema. Errors: {why}. "
                                    f"Reply again with ONLY the corrected JSON object, no prose, no code fences."},
    ]
    left = settings.request_deadline_s - (time.perf_counter() - ctx.t0)
    if left < 4:  # no time left for a second call: return the first reply, flagged invalid
        ctx.guard["schema"].update(repaired=False, error="deadline")
        data["tomato"] = {"schema_valid": False, "repair_attempted": False}
        return data
    try:
        t = time.perf_counter()
        fixed = await complete(dep.provider, dep.upstream_model, repair, chaos, timeout=max(3.0, left - 1))
        ctx.upstream_ms += (time.perf_counter() - t) * 1000
    except UpstreamError as e:
        ctx.guard["schema"].update(repaired=False, error=e.message[:200])
        data["tomato"] = {"schema_valid": False, "repair_attempted": True}
        return data
    u1, u2 = data.get("usage") or {}, fixed.get("usage") or {}
    fixed["usage"] = {k: (u1.get(k) or 0) + (u2.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    fixed["model"] = model_obj.name
    fmsg = fixed["choices"][0].get("message") or {}
    ok2, why2, obj2 = validate_json(fmsg.get("content") or "", schema)
    ctx.guard["schema"].update(repaired=True, valid_after_repair=ok2, errors=None if ok2 else why2[:300])
    if ok2:
        fmsg["content"] = json.dumps(obj2, ensure_ascii=False)
    fixed["tomato"] = {"schema_valid": ok2, "repair_attempted": True}
    return fixed


def _account(ctx: Ctx, model_obj, dep, data):
    u = data.get("usage") or {}
    ctx.tokens_in = int(u.get("prompt_tokens") or 0)
    ctx.tokens_out = int(u.get("completion_tokens") or 0)
    if not u:
        ctx.usage_estimated = True
    cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    ctx.cost = micro_inr(model_obj, ctx.tokens_in, ctx.tokens_out, cached)
    router.spend_cap.add(dep.provider, usd_cost(model_obj, ctx.tokens_in, ctx.tokens_out))


async def _replay_sse(resp: dict, include_usage: bool):
    """Serve a complete response (cache hit / buffered JSON-schema reply) as an OpenAI SSE stream."""
    base = {"id": resp.get("id"), "object": "chat.completion.chunk", "created": resp.get("created"), "model": resp.get("model")}
    msg = resp["choices"][0].get("message") or {}
    yield f"data: {_sse({**base, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})}\n\n"
    content = msg.get("content") or ""
    for i in range(0, len(content), 48):
        yield f"data: {_sse({**base, 'choices': [{'index': 0, 'delta': {'content': content[i:i + 48]}, 'finish_reason': None}]})}\n\n"
    if msg.get("tool_calls"):
        tcs = [{**tc, "index": i} for i, tc in enumerate(msg["tool_calls"])]
        yield f"data: {_sse({**base, 'choices': [{'index': 0, 'delta': {'tool_calls': tcs}, 'finish_reason': None}]})}\n\n"
    yield f"data: {_sse({**base, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': resp['choices'][0].get('finish_reason') or 'stop'}]})}\n\n"
    if include_usage:
        yield f"data: {_sse({**base, 'choices': [], 'usage': resp.get('usage')})}\n\n"
    yield "data: [DONE]\n\n"


async def _aclose_quiet(gen) -> None:
    try:
        await asyncio.wait_for(gen.aclose(), 2)
    except BaseException:  # noqa: BLE001
        pass


def _reap(t: asyncio.Task) -> None:
    """Done-callback for an abandoned attempt: close a stream it opened anyway, swallow its error."""
    if t.cancelled():
        return
    if t.exception() is None:
        _bg(_aclose_quiet(t.result()))


async def _open_stream(ctx, chain, idx, body, chaos, rejected, tried, hedge_ok):
    """Open chain[idx]'s upstream stream. With hedging on, if no first token arrives by the
    hedge delay, race one backup on another provider: the first token wins and the loser is
    cancelled (the team is billed only for the winner). Returns (model, dep, gen, own_ttft_ms);
    raises the primary's UpstreamError if nothing opened."""
    model_obj, dep = chain[idx]
    t0 = time.perf_counter()
    if not hedge_ok:
        gen = await stream(dep.provider, dep.upstream_model, body, chaos)
        return model_obj, dep, gen, (time.perf_counter() - t0) * 1000
    primary = asyncio.create_task(stream(dep.provider, dep.upstream_model, body, chaos))
    try:
        done, _ = await asyncio.wait({primary}, timeout=router.hedge_delay_s(dep, model_obj))
    except BaseException:
        primary.cancel()
        raise
    if done:
        return model_obj, dep, primary.result(), (time.perf_counter() - t0) * 1000
    target = router.hedge_target(chain, idx, rejected, tried, chaos)
    if target is not None and not router.hedge_budget.try_spend():
        router.counters["hedge_budget_denied"] += 1
        target = None
    if target is None:
        gen = await primary  # cancelling this request cancels the awaited task too
        return model_obj, dep, gen, (time.perf_counter() - t0) * 1000

    hm, hd = target
    tried.add((hm.name, hd))  # the failover loop must not call it again
    router.retry_budgets[hd.provider].note_request()
    router.counters["hedge_fired"] += 1
    th = time.perf_counter()
    hedge = asyncio.create_task(stream(hd.provider, hd.upstream_model, body, chaos))
    pending, win, primary_err, hedge_err = {primary, hedge}, None, None, None
    try:
        while pending and win is None:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for t in (primary, hedge):  # primary first: it wins a tie
                if t not in done:
                    continue
                exc = t.exception()
                if exc is None:
                    if win is None:
                        win = t
                    else:  # both opened in the same tick
                        _bg(_aclose_quiet(t.result()))
                elif not isinstance(exc, UpstreamError):
                    raise exc
                elif t is primary:
                    primary_err = exc
                else:
                    hedge_err = exc
                    router.counters["hedge_failed"] += 1
                    _note_upstream_error(hd, hm, exc)
                    ctx.attempts.append({"provider": hd.provider, "model": hm.name, "hedge": True, "status": exc.status,
                                         "error": exc.message[:200], "waited_ms": round((time.perf_counter() - th) * 1000, 1)})
    except BaseException:
        primary.cancel()
        hedge.cancel()
        raise
    if win is None:  # both failed; the hedge's failure is already recorded
        ctx.hedge = "failed"
        raise primary_err
    est_in = est_tokens(body)
    if win is hedge:
        primary.cancel()
        primary.add_done_callback(_reap)
        waited = (time.perf_counter() - t0) * 1000
        if primary_err is None:
            ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "hedged_out": True,
                                 "waited_ms": round(waited, 1)})
            router.breakers[dep.provider].release_probe()  # cancelled, not failed
            if not _slowed(chaos, dep.provider):
                router.h(dep, model_obj).observe(waited)  # censored TTFT: it was at least this slow
            router.spend_cap.add(dep.provider, usd_cost(model_obj, est_in, 0))  # a cancelled call may still bill input
        else:
            _note_upstream_error(dep, model_obj, primary_err)
            ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "status": primary_err.status,
                                 "error": primary_err.message[:200], "chaos": primary_err.chaos,
                                 "waited_ms": round(waited, 1)})
        router.counters["hedge_won"] += 1
        ctx.hedge = "won"
        return hm, hd, hedge.result(), (time.perf_counter() - th) * 1000
    hedge.cancel()
    hedge.add_done_callback(_reap)
    if hedge_err is None:
        ctx.attempts.append({"provider": hd.provider, "model": hm.name, "hedge": True, "cancelled": True,
                             "waited_ms": round((time.perf_counter() - th) * 1000, 1)})
        router.spend_cap.add(hd.provider, usd_cost(hm, est_in, 0))
        router.counters["hedge_lost"] += 1
    ctx.hedge = "failed" if hedge_err else "lost"
    return model_obj, dep, primary.result(), (time.perf_counter() - t0) * 1000


async def _dispatch_stream(ctx, team, key, body, chain, chaos, red, requested, policy, hdr, prompt_slug,
                           prompt_version, client_wants_usage, ns_key, last_user, experiment):
    """Fail over freely until the first upstream chunk arrives; only then commit HTTP 200 to the client."""
    opened = None
    last_err = None
    rejected, first_client_err = set(), None
    tried: set = set()  # deployments already raced as hedges
    hedge_on = settings.hedge_enabled and hdr.get("x-tomato-hedge", "").strip().lower() not in ("off", "0", "false", "no")
    if hedge_on:
        router.hedge_budget.note_request()
    panic = router.panic(chain, chaos)
    if panic:
        router.counters["panic_dispatch"] += 1
    for idx, (model_obj, dep) in enumerate(chain):
        if model_obj.name in rejected or (model_obj.name, dep) in tried:
            continue
        if (time.perf_counter() - ctx.t0) > settings.request_deadline_s - 3:
            ctx.attempts.append({"skipped": "deadline"})
            break
        br = router.breakers[dep.provider]
        rb = router.retry_budgets[dep.provider]
        tries = 0
        while True:
            if dep.provider not in chaos and not br.allow() and not (panic and br.refuses() == "open"):
                ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "skipped": "circuit_open"})
                break
            rb.note_request()
            t = time.perf_counter()
            try:
                om, od, gen, own_ms = await _open_stream(ctx, chain, idx, body, chaos, rejected, tried,
                                                         hedge_on and tries == 0 and dep.provider not in chaos)
                dt = (time.perf_counter() - t) * 1000
                ctx.ttft_upstream_ms = dt
                ctx.upstream_ms += dt
                if not _slowed(chaos, od.provider):
                    router.h(od, om).observe_ttft(own_ms)
                ctx.attempts.append({"provider": od.provider, "model": om.name, "ok": True, "ttft_ms": round(own_ms, 1),
                                     **({"hedge": True} if od != dep else {})})
                opened = (om, od, gen)
                break
            except UpstreamError as e:
                dt = (time.perf_counter() - t) * 1000
                ctx.upstream_ms += dt
                last_err = e
                ctx.attempts.append({"provider": dep.provider, "model": model_obj.name, "status": e.status,
                                     "error": e.message[:200], "chaos": e.chaos, "ms": round(dt, 1)})
                _note_upstream_error(dep, model_obj, e)
                if not e.failover and e.status in (400, 422) and len(rejected) < 2:
                    rejected.add(model_obj.name)  # this model rejected the request shape: try a different model
                    first_client_err = first_client_err or e
                    break
                if not e.failover:
                    await limiter.settle(ctx.trace_id, team.id, 0, 0)
                    ctx.status, ctx.error = e.status, e.message[:300]
                    _finish_trace(ctx, team, key, body, requested, policy, True, hdr, prompt_slug, prompt_version, "", experiment)
                    return err(e.status, f"Upstream rejected the request: {e.message}", "upstream_client_error")
                if (e.kind == "retryable" and not e.chaos and tries < 1 and (e.retry_after or 0) <= 2
                        and e.status != 429 and dt < 5000 and rb.try_spend()):
                    tries += 1
                    await router.sleep_backoff(tries, e.retry_after)
                    continue
                break
        if opened:
            break
    if not opened:
        await limiter.settle(ctx.trace_id, team.id, 0, 0)
        if first_client_err is not None and (last_err is None or not last_err.failover):
            ctx.status, ctx.error = first_client_err.status, first_client_err.message[:300]
            _finish_trace(ctx, team, key, body, requested, policy, True, hdr, prompt_slug, prompt_version, "", experiment)
            return err(first_client_err.status, f"Upstream rejected the request: {first_client_err.message}",
                       "upstream_client_error")
        ctx.status, ctx.error = 503, f"all providers failed: {last_err.message if last_err else 'none'}"
        _finish_trace(ctx, team, key, body, requested, policy, True, hdr, prompt_slug, prompt_version, "", experiment)
        return err(503, "All upstream providers failed for this request.", "upstream_unavailable", "server_error")

    model_obj, dep, gen = opened
    ctx.provider, ctx.served_model = dep.provider, model_obj.name
    br = router.breakers[dep.provider]
    hl = router.h(dep, model_obj)
    hl.inflight += 1

    async def body_iter():
        content_parts: list[str] = []
        tool_acc: dict[int, dict] = {}
        restorer = StreamRestorer(red)
        arg_restorers: dict[int, StreamRestorer] = {}
        seen_tools: dict = {}
        usage = None
        finish = None
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        t_stream = time.perf_counter()
        # output topic guard: every chunk is checked before it is sent (see stream_guard)
        guard_out = settings.output_topic_guard and bool(team.blocked_topics)
        guard_state: dict = {}
        cut, cut_ci = None, 0
        reported = False  # breaker told success/failure? (a HALF_OPEN probe slot must always be returned)
        try:
            async for ev in gen:
                if not isinstance(ev, dict):
                    continue
                if ev.get("error") and not ev.get("choices"):
                    # upstream signalled failure mid-stream: surface it, don't end as a "successful" truncation
                    e = ev["error"] if isinstance(ev["error"], dict) else {"message": str(ev["error"])}
                    raise UpstreamError(502, str(e.get("message") or "upstream stream error")[:300], dep.provider)
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                out_choices = []
                for c in choices:
                    delta = dict(c.get("delta") or {})
                    raw = delta.get("content") or ""
                    if guard_out:
                        targs = "".join(str((tc.get("function") or {}).get("arguments") or "")
                                        for tc in delta.get("tool_calls") or [] if isinstance(tc, dict))
                        if raw or targs or c.get("finish_reason"):
                            cut = stream_guard(team, guard_state, c.get("index", 0), raw, targs,
                                               bool(c.get("finish_reason")))
                        if cut:
                            cut_ci = c.get("index", 0)
                            if raw:
                                content_parts.append(raw)  # billed and kept in the trace, never sent
                            break
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                        delta["content"] = restorer.feed(delta["content"])
                    normalise_tool_calls_delta(delta, seen_tools)
                    for tc in delta.get("tool_calls") or []:
                        acc = tool_acc.setdefault(tc["index"], {"id": tc.get("id"), "name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            acc["name"] = fn["name"]
                        if fn.get("arguments"):
                            acc["arguments"] += fn["arguments"]
                            r = arg_restorers.setdefault(tc["index"], StreamRestorer(red))
                            fn["arguments"] = r.feed(fn["arguments"])
                    if c.get("finish_reason"):
                        finish = c["finish_reason"]
                        tail = restorer.flush()
                        if tail:
                            delta["content"] = (delta.get("content") or "") + tail
                        for idx, r in arg_restorers.items():
                            t2 = r.flush()
                            if t2:
                                delta.setdefault("tool_calls", []).append({"index": idx, "function": {"arguments": t2}})
                    out_choices.append({"index": c.get("index", 0), "delta": delta, "finish_reason": c.get("finish_reason")})
                if cut:
                    out_choices = [{"index": cut_ci, "delta": {}, "finish_reason": "content_filter"}]
                    finish = "content_filter"
                    ctx.guard["output_blocked_topic"] = {"topic": cut[0], "score": round(cut[1], 3), "stream": True}
                    router.counters["output_topic_blocked"] += 1
                chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_obj.name,
                         "choices": out_choices}
                if ctx.ttft_client_ms is None:
                    ctx.ttft_client_ms = (time.perf_counter() - ctx.t0) * 1000
                yield f"data: {_sse(chunk)}\n\n"
                if cut:
                    break
            br.success()
            reported = True
            if usage is None:
                ctx.usage_estimated = True
                usage = {"prompt_tokens": est_tokens(body), "completion_tokens": max(1, len("".join(content_parts)) // 4)}
                usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            if client_wants_usage:
                yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_obj.name, 'choices': [], 'usage': {k: usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}})}\n\n"
            yield "data: [DONE]\n\n"
        except asyncio.CancelledError:
            ctx.status, ctx.error = 499, "client_disconnected"
            raise
        except Exception as e:  # mid-stream upstream failure: bytes already sent, so emit a terminal error frame
            br.failure()
            reported = True
            ctx.status, ctx.error = 502, f"partial_stream_error: {type(e).__name__}: {str(e)[:200]}"
            yield f"data: {json.dumps({'error': {'message': 'Upstream stream interrupted', 'type': 'server_error', 'code': 'partial_stream_error'}})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            hl.inflight -= 1
            if not reported:  # client left mid-stream: neither success nor failure, but free the probe slot
                br.release_probe()
            ctx.upstream_ms += (time.perf_counter() - t_stream) * 1000
            if ctx.status != 200 or cut:  # client gone / upstream broken / cut: close the upstream stream now
                try:
                    await asyncio.wait_for(gen.aclose(), 2)
                except BaseException:  # noqa: BLE001  (incl. CancelledError: the original exception still propagates)
                    pass
            if usage is None:  # disconnected / failed: bill what was streamed so broken connections can't dodge budgets
                usage = {"prompt_tokens": est_tokens(body), "completion_tokens": max(0, len("".join(content_parts)) // 4)}
                ctx.usage_estimated = True
            data = {"usage": usage}
            _account(ctx, model_obj, dep, data)
            text = "".join(content_parts)
            _bg(limiter.settle(ctx.trace_id, team.id, ctx.cost, ctx.tokens_in + ctx.tokens_out))
            _finish_trace(ctx, team, key, body, requested, policy, True, hdr, prompt_slug, prompt_version, "", experiment,
                          raw_out=text or json.dumps(list(tool_acc.values())))
            if ns_key and text and not tool_acc and finish == "stop" and ctx.status == 200:
                full = {"id": cid, "object": "chat.completion", "created": created, "model": model_obj.name,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "usage": usage}
                _bg(cache.store(team.id, ns_key, last_user, full, team.cache_ttl_s, model_obj.name))
                _maybe_shadow(team, body, model_obj, full, ctx)

    heads = _resp_headers(ctx)
    heads.pop("X-Tomato-Overhead-Ms", None)
    heads["Cache-Control"] = "no-cache"
    heads["X-Accel-Buffering"] = "no"
    return StreamingResponse(body_iter(), media_type="text/event-stream", headers=heads)


def _finish_trace(ctx: Ctx, team, key, body, requested, policy, is_stream, hdr, prompt_slug, prompt_version,
                  redacted_out: str, experiment: str | None = None, raw_out: str | None = None):
    """raw_out: model output not yet redacted; the trace emitter redacts it before anything is stored."""
    total = (time.perf_counter() - ctx.t0) * 1000
    last = message_text((body.get("messages") or [{}])[-1])
    if ctx.ttft_client_ms is not None and ctx.ttft_upstream_ms is not None:
        overhead = max(0.0, ctx.ttft_client_ms - ctx.ttft_upstream_ms - sum(
            a.get("ms", 0) for a in ctx.attempts if not a.get("ok")))
    else:
        overhead = max(0.0, total - ctx.upstream_ms)
    if ctx.usage_estimated:
        ctx.guard["usage_estimated"] = True
    traces.emit({
        "trace_id": ctx.trace_id, "parent_id": hdr.get("x-tomato-trace-id"), "ts": time.time(), "team_id": team.id,
        "key_prefix": key.prefix, "route": hdr.get("x-tomato-route") or ("eval" if hdr.get("x-tomato-eval-run") else "chat"),
        "policy": policy, "requested_model": requested, "served_model": ctx.served_model, "provider": ctx.provider,
        "prompt_slug": prompt_slug, "prompt_version": prompt_version, "tokens_in": ctx.tokens_in,
        "tokens_out": ctx.tokens_out, "cost_micro_inr": ctx.cost, "latency_ms": round(total, 2),
        "ttft_ms": round(ctx.ttft_client_ms, 2) if ctx.ttft_client_ms else None,
        "upstream_ms": round(ctx.upstream_ms, 2), "overhead_ms": round(overhead, 2),
        "cache": ctx.cache if not ctx.cache_info else f"{ctx.cache}:{ctx.cache_info.get('layer') or ''}",
        "fallback": int(sum(1 for a in ctx.attempts if not a.get("ok")) > 0), "attempts": ctx.attempts,
        "status": ctx.status, "error": ctx.error, "stream": int(bool(is_stream)), "guardrails": ctx.guard,
        "request_redacted": last[:2000], "response_redacted": (redacted_out or "")[:2000], "experiment": experiment,
        "shadow": 0,
        **({"response_raw": raw_out[:20000]} if raw_out else {}),
    })


def _maybe_shadow(team: auth.TeamCfg, body: dict, primary_model, primary_data: dict, ctx: Ctx):
    if not team.shadow_model or team.shadow_pct <= 0 or random.random() * 100 >= team.shadow_pct:
        return
    from .shadow import run_shadow
    _bg(run_shadow(team.id, team.shadow_model, body, primary_model.name, primary_data,
                   (ctx.ttft_client_ms or (time.perf_counter() - ctx.t0) * 1000), ctx.cost))
