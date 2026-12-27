"""Upstream provider adapters.

All three real backends (Vertex AI global endpoint, Vertex Model-as-a-Service, Google AI
Studio) speak the OpenAI chat-completions wire format, so one adapter handles them, with
per-provider auth and base URL. Anthropic-native or other formats would plug in here as
another `Provider` subclass that converts to and from the canonical (OpenAI) shape.
"""
import asyncio
import json
import threading
import time
from typing import AsyncIterator

import httpx

try:  # ~5x faster SSE parsing; same objects
    import orjson

    _loads = orjson.loads
except ImportError:  # pragma: no cover
    _loads = json.loads

from .config import settings

RETRYABLE = {408, 429, 500, 502, 503, 504, 529}
PROVIDER_FATAL = {401, 402, 403}  # credentials or billing: fail over, open breaker hard
DEPLOYMENT_MISSING = {404}  # model not on this provider: fail over, no breaker penalty

THINKING_UPSTREAMS = ("gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.1-pro", "gemini-2.5-flash", "gpt-oss")

ALLOWED_FIELDS = {
    "messages", "model", "temperature", "top_p", "max_tokens", "max_completion_tokens", "stream",
    "stream_options", "tools", "tool_choice", "response_format", "stop", "n", "seed",
    "presence_penalty", "frequency_penalty", "reasoning_effort",
}


class UpstreamError(Exception):
    def __init__(self, status: int, message: str, provider: str, retry_after: float | None = None,
                 chaos: bool = False, kind: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.provider = provider
        self.retry_after = retry_after
        self.chaos = chaos
        if kind:
            self.kind = kind
        elif status in RETRYABLE or status == 0:
            self.kind = "retryable"
        elif status in PROVIDER_FATAL:
            self.kind = "provider_fatal"
        elif status in DEPLOYMENT_MISSING:
            self.kind = "missing"
        else:
            self.kind = "client"

    @property
    def failover(self) -> bool:
        return self.kind != "client"


class Chaos(set):
    """Per-request fault injection parsed from X-Tomato-Chaos.

    Set membership = providers forced to fail (`fail-provider=a,b`), so `p in chaos` keeps its
    meaning everywhere. `.slow` maps provider -> ms of injected delay before the first byte
    (`slow-provider=vertex:3000`): a brownout, which is what hedged requests exist for."""

    def __init__(self, fail=(), slow: dict | None = None):
        super().__init__(fail)
        self.slow = dict(slow or {})

    def __bool__(self):
        return len(self) > 0 or bool(self.slow)


async def _chaos_delay(provider: str, chaos) -> None:
    ms = (getattr(chaos, "slow", None) or {}).get(provider)
    if ms:
        await asyncio.sleep(ms / 1000)


_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.upstream_total_timeout_s, connect=5.0),
            # keep idle connections 90 s (httpx default: 5 s) so a quiet minute doesn't cost a new TCP+TLS handshake
            limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200, keepalive_expiry=90.0),
        )
    return _client


class _VertexToken:
    """Service-account token, refreshed in a thread well before expiry (never on the hot path)."""

    def __init__(self):
        self._creds = None
        self._lock = threading.Lock()
        self.project = None
        self._bg = None

    def _load(self):
        from google.oauth2 import service_account
        self._creds = service_account.Credentials.from_service_account_file(
            settings.google_credentials, scopes=["https://www.googleapis.com/auth/cloud-platform"])
        self.project = self._creds.project_id

    def _refresh(self):
        import google.auth.transport.requests
        with self._lock:
            if self._creds is None:
                self._load()
            if not self._creds.valid or (self._creds.expiry and (self._creds.expiry.timestamp() - time.time()) < 300):
                self._creds.refresh(google.auth.transport.requests.Request())
            return self._creds.token

    async def token(self) -> str:
        c = self._creds
        left = (c.expiry.timestamp() - time.time()) if (c is not None and c.valid and c.expiry) else -1
        if left > 300:
            return c.token
        if left > 60:  # refresh window: keep serving the valid token, refresh once in the background
            if self._bg is None or self._bg.done():
                self._bg = asyncio.ensure_future(asyncio.to_thread(self._refresh))
            return c.token
        return await asyncio.to_thread(self._refresh)  # first call, or truly about to expire


vertex_token = _VertexToken()


async def _endpoint(provider: str) -> tuple[str, dict]:
    if provider in ("vertex", "vertex-maas"):
        tok = await vertex_token.token()
        url = (f"https://aiplatform.googleapis.com/v1/projects/{vertex_token.project}/locations/global"
               f"/endpoints/openapi/chat/completions")
        return url, {"Authorization": f"Bearer {tok}"}
    if provider == "gemini":
        return ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                {"Authorization": f"Bearer {settings.gemini_api_key}"})
    if provider == "xai":
        return "https://api.x.ai/v1/chat/completions", {"Authorization": f"Bearer {settings.xai_api_key}"}
    if provider == "mock":
        base = settings.mock_upstream_url or "http://127.0.0.1:9900"
        return f"{base.rstrip('/')}/v1/chat/completions", {}
    raise UpstreamError(500, f"unknown provider {provider}", provider, kind="missing")


class _SigStore:
    """Gemini 3 thought signatures, keyed by tool_call id (bounded LRU).

    Gemini 3 rejects a tool-call turn unless each functionCall carries back the thought_signature
    it emitted. Stock OpenAI clients drop the vendor `extra_content` field, so the gateway keeps
    the signatures itself and re-injects them, keeping clients unmodified and OpenAI-compatible."""

    def __init__(self, cap=50_000):
        from collections import OrderedDict
        self.d = OrderedDict()
        self.cap = cap

    def put(self, tc_id, extra):
        if tc_id and extra:
            self.d[tc_id] = extra
            self.d.move_to_end(tc_id)
            while len(self.d) > self.cap:
                self.d.popitem(last=False)

    def get(self, tc_id):
        return self.d.get(tc_id)


thought_sigs = _SigStore()
_SKIP_SIG = {"google": {"thought_signature": "skip_thought_signature_validator"}}


def _fix_tool_history(messages: list, google_gemini: bool) -> list:
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            m = dict(m)
            tcs = []
            for i, tc in enumerate(m["tool_calls"]):
                tc = dict(tc)
                if google_gemini:
                    if not tc.get("extra_content"):
                        tc["extra_content"] = thought_sigs.get(tc.get("id")) or (_SKIP_SIG if i == 0 else None)
                        if tc["extra_content"] is None:
                            tc.pop("extra_content")
                else:
                    tc.pop("extra_content", None)
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def _legacy_to_tools(body: dict) -> dict:
    """OpenAI legacy `functions`/`function_call` -> `tools`/`tool_choice`; `developer` role -> `system`."""
    if body.get("functions") and not body.get("tools"):
        body = {**body, "tools": [{"type": "function", "function": f} for f in body["functions"]]}
        fc = body.get("function_call")
        if fc is not None and "tool_choice" not in body:
            body["tool_choice"] = fc if isinstance(fc, str) else {"type": "function", "function": {"name": fc.get("name")}}
    msgs = body.get("messages")
    if msgs and any(isinstance(m, dict) and m.get("role") in ("developer", "function") for m in msgs):
        fixed = []
        for m in msgs:
            if m.get("role") == "developer":
                m = {**m, "role": "system"}
            elif m.get("role") == "function":  # legacy function result
                m = {"role": "tool", "tool_call_id": m.get("tool_call_id") or m.get("name") or "call_0",
                     "content": m.get("content") or ""}
            fixed.append(m)
        body = {**body, "messages": fixed}
    return body


def build_body(body: dict, upstream_model: str, stream: bool) -> dict:
    body = _legacy_to_tools(body)
    out = {k: v for k, v in body.items() if k in ALLOWED_FIELDS}
    if "reasoning_effort" not in out and settings.default_reasoning_effort and \
            any(t in upstream_model for t in THINKING_UPSTREAMS):
        # thinking models otherwise spend 2-7 s reasoning before the first token (measured)
        out["reasoning_effort"] = settings.default_reasoning_effort
    if out.get("messages"):
        gg = "gemini" in upstream_model and "gemma" not in upstream_model
        out["messages"] = _fix_tool_history(out["messages"], gg)
    out["model"] = upstream_model
    out["stream"] = stream
    if stream:
        out["stream_options"] = {"include_usage": True}
    else:
        out.pop("stream_options", None)
    if "max_completion_tokens" in out and "max_tokens" not in out:
        out["max_tokens"] = out.pop("max_completion_tokens")
    return out


def _err_from(provider: str, status: int, text: str, headers) -> UpstreamError:
    ra = headers.get("retry-after") if headers else None
    try:
        ra_f = float(ra) if ra else None
    except ValueError:
        ra_f = None
    msg = text[:500]
    try:
        j = json.loads(text)
        if isinstance(j, list) and j:
            j = j[0]
        msg = (j.get("error") or {}).get("message", msg) if isinstance(j, dict) else msg
    except Exception:
        pass
    return UpstreamError(status, msg, provider, retry_after=ra_f)


async def complete(provider: str, upstream_model: str, body: dict, chaos: set, timeout: float | None = None) -> dict:
    if provider in chaos:
        raise UpstreamError(503, f"chaos: provider {provider} forced to fail", provider, chaos=True)
    await _chaos_delay(provider, chaos)
    url, headers = await _endpoint(provider)
    try:
        r = await client().post(url, headers=headers, json=build_body(body, upstream_model, False),
                                timeout=timeout or settings.upstream_total_timeout_s)
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise UpstreamError(0, f"transport: {type(e).__name__}", provider)
    if r.status_code != 200:
        raise _err_from(provider, r.status_code, r.text, r.headers)
    try:
        data = r.json()
    except ValueError:  # a 200 carrying an HTML edge/captive page: treat as a failed attempt and fail over
        raise UpstreamError(502, "upstream returned a non-JSON 200 response", provider)
    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        raise UpstreamError(502, "upstream returned a malformed completion", provider)
    return data


async def stream(provider: str, upstream_model: str, body: dict, chaos: set) -> AsyncIterator[dict]:
    """Open an upstream SSE stream. Raises UpstreamError *before* yielding anything if the
    upstream fails before its first chunk, so the router can fail over invisibly."""
    if provider in chaos:
        raise UpstreamError(503, f"chaos: provider {provider} forced to fail", provider, chaos=True)
    await _chaos_delay(provider, chaos)
    url, headers = await _endpoint(provider)
    req = client().build_request("POST", url, headers=headers, json=build_body(body, upstream_model, True))
    try:
        resp = await asyncio.wait_for(client().send(req, stream=True), settings.upstream_ttft_timeout_s)
    except asyncio.TimeoutError:
        raise UpstreamError(504, "upstream connect/TTFT timeout", provider)
    except (httpx.TimeoutException, httpx.TransportError) as e:
        raise UpstreamError(0, f"transport: {type(e).__name__}", provider)
    if resp.status_code != 200:
        text = (await resp.aread()).decode("utf-8", "replace")
        await resp.aclose()
        raise _err_from(provider, resp.status_code, text, resp.headers)

    lines = resp.aiter_lines()

    async def _next_event():
        async for line in lines:
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return None
            try:
                return _loads(data)
            except ValueError:  # orjson is stricter (NaN, >64-bit ints): never drop an event json can read
                try:
                    return json.loads(data)
                except ValueError:
                    continue
        return None

    # Wait for the first real event under the TTFT timeout before committing to this provider.
    try:
        first = await asyncio.wait_for(_next_event(), settings.upstream_ttft_timeout_s)
    except asyncio.TimeoutError:
        await resp.aclose()
        raise UpstreamError(504, "upstream TTFT timeout", provider)
    except (httpx.TimeoutException, httpx.TransportError) as e:
        await resp.aclose()
        raise UpstreamError(0, f"transport: {type(e).__name__}", provider)
    except BaseException:  # cancelled (lost a hedge race, or the client left): free the connection now
        try:
            await asyncio.wait_for(resp.aclose(), 2)
        except BaseException:  # noqa: BLE001
            pass
        raise
    if first is None:
        await resp.aclose()
        raise UpstreamError(502, "upstream closed stream without data", provider)
    if isinstance(first, dict) and first.get("error"):
        await resp.aclose()
        e = first["error"]
        raise UpstreamError(int(e.get("code") or 502) if str(e.get("code", "")).isdigit() else 502, str(e.get("message")), provider)

    async def _drain():
        async for _ in lines:  # read past [DONE] to the end of the body, so the connection can be reused
            pass

    return UpstreamStream(first, _next_event, resp, _drain)


_draining: set = set()


class UpstreamStream:
    """Async iterator over one opened upstream SSE stream. `aclose()` always closes the HTTP response,
    even if iteration never started (an un-started async generator's `finally` never runs, which
    leaked the losing connection of a hedge race)."""

    def __init__(self, first: dict, next_event, resp, drain=None):
        self._first, self._next, self._resp, self._closed, self._drain = first, next_event, resp, False, drain

    def __aiter__(self):
        return self

    async def __anext__(self) -> dict:
        if self._closed:
            raise StopAsyncIteration
        if self._first is not None:
            ev, self._first = self._first, None
            return ev
        try:
            ev = await self._next()
        except BaseException:
            await self.aclose()
            raise
        if ev is None:
            if self._drain is not None and not self._closed:
                # [DONE] seen: finish reading the body off the hot path, then release the connection to the pool
                # (closing a half-read response makes httpcore drop it: one new TCP+TLS handshake per stream)
                self._closed = True
                t = asyncio.ensure_future(self._drain_then_close())
                _draining.add(t)
                t.add_done_callback(_draining.discard)
            else:
                await self.aclose()
            raise StopAsyncIteration
        return ev

    async def _drain_then_close(self) -> None:
        try:
            await asyncio.wait_for(self._drain(), 2.0)
        except BaseException:  # noqa: BLE001
            pass
        try:
            await self._resp.aclose()
        except BaseException:  # noqa: BLE001
            pass

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await self._resp.aclose()
