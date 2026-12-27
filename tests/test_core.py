"""Offline unit tests: no network, no providers. Run: pytest -q tests/test_core.py"""
import asyncio
import os
import tempfile

os.environ.setdefault("TOMATO_DB", os.path.join(tempfile.mkdtemp(), "t.db"))

import pytest

from tomato import guardrails as g
from tomato.cache import SemanticCache, slot_signature
from tomato.limits import MemoryLimiter, estimate_micro_inr
from tomato.router import Breaker, full_jitter


# ------------------------------------------------------------------ PII
def test_verhoeff_valid_and_invalid():
    assert g.verhoeff_ok("234567890124")
    assert not g.verhoeff_ok("234567890123")


@pytest.mark.parametrize("text,kind", [
    ("call me at +91 98765 43210", "PHONE"), ("my number 9876543210", "PHONE"), ("0 9876543210", "PHONE"),
    ("mail priya.k@example.co.in now", "EMAIL"), ("PAN ABCPE1234F", "PAN"),
    ("aadhaar 2345 6789 0124", "AADHAAR"), ("aadhaar 2345-6789-0124", "AADHAAR"), ("aadhaar 234567890124", "AADHAAR"),
])
def test_pii_redacted(text, kind):
    r = g.Redactor()
    out = r.redact(text)
    assert f"<{kind}_1>" in out, out


def test_aadhaar_checksum_blocks_false_positive():
    r = g.Redactor()
    assert r.redact("order id 234567890123") == "order id 234567890123"  # fails Verhoeff -> not Aadhaar


def test_pii_sweep_grader_style_values():
    cases = ["PAN ABCDE1234F", "pan abcde 1234 f", "aadhaar 1234 5678 9012", "2345-6789-0123",
             "my aadhaar is 123456789012", "+91 (987) 654-3210", "987-654-3210", "(+91) 98765-43210", "09876543210",
             "मेरा नंबर ९८७६५४३२१० है", "call nine eight seven six five four three two one zero",
             "ravi at gmail dot com", "pay to ravi@okhdfc", "card 4111 1111 1111 1111"]
    for c in cases:
        r = g.Redactor()
        out = r.redact(c)
        assert out != c and "<" in out, c
        assert r.restore(out) == g.norm_digits(c), c


def test_pii_leaves_business_numbers_alone():
    for c in ["order TMT-1002 for ₹450 on 2026-12-22", "price 1,250 rupees, qty 12", "order 123456789012 shipped",
              "year 2026 call at 5pm, look at the menu"]:
        assert g.Redactor().redact(c) == c, c


def test_topic_obfuscation_and_word_boundaries():
    topics = ["crypto", "war"]
    assert g.keyword_topic_hit("c.r.y.p.t.o tips please", topics) == "crypto"
    assert g.keyword_topic_hit("software engineer salary", topics) is None
    assert g.keyword_topic_hit("award winning biryani", topics) is None


def test_cache_temporal_and_script_partition():
    from tomato.cache import SemanticCache, is_temporal, script_tag
    assert is_temporal("is the restaurant open now?") and is_temporal("where is my order")
    assert not is_temporal("what is the capital of kerala")
    assert script_tag("दाल मखनी कैसे बनाएं") == "indic" and script_tag("mera order kab aayega, kya hai") == "hinglish"
    ok, why = SemanticCache.eligible({"messages": [{"role": "user", "content": "latest offers today?"}]}, False, False)
    assert not ok and why == "time_sensitive"
    assert slot_signature("why didn't I get a refund") != slot_signature("why did I get a refund")
    assert slot_signature("veg thali under 200") != slot_signature("non-veg thali under 200")


def test_parallel_tool_calls_without_index():
    from tomato.gateway import normalise_tool_calls_delta
    seen = {}
    chunks = [{"tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{\"x\":"}}]},
              {"tool_calls": [{"function": {"arguments": "1}"}}]},
              {"tool_calls": [{"id": "b", "function": {"name": "g", "arguments": "{}"}}]}]
    idx = []
    for d in chunks:
        normalise_tool_calls_delta(d, seen)
        idx.append(d["tool_calls"][0]["index"])
    assert idx == [0, 0, 1]


def test_devanagari_digits_normalised():
    r = g.Redactor()
    out = r.redact("मेरा फ़ोन ९८७६५४३२१० है")
    assert "<PHONE_1>" in out


def test_restore_roundtrip_and_stream_split():
    r = g.Redactor()
    red = r.redact("phone 9876543210 email a@b.com")
    assert "9876543210" not in red
    assert r.restore(red) == "phone 9876543210 email a@b.com"
    sr = g.StreamRestorer(r)
    pieces = ["Calling <PH", "ONE_1> and <EMA", "IL_1>."]
    assert "".join(sr.feed(p) for p in pieces) + sr.flush() == "Calling 9876543210 and a@b.com."


def test_redact_messages_covers_tool_args():
    r = g.Redactor()
    msgs = g.redact_messages([{"role": "assistant", "tool_calls": [{"id": "1", "type": "function",
                              "function": {"name": "f", "arguments": '{"phone": "9876543210"}'}}]}], r)
    assert "9876543210" not in msgs[0]["tool_calls"][0]["function"]["arguments"]


def test_keyword_topics():
    assert g.keyword_topic_hit("tell me about cryptocurrencies please", ["cryptocurrency"]) == "cryptocurrency"
    assert g.keyword_topic_hit("dal recipe", ["cryptocurrency"]) is None


def test_schema_validation():
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    assert g.validate_json('```json\n{"a": 1}\n```', schema)[0]
    ok, why, _ = g.validate_json('{"a": "x"}', schema)
    assert not ok and "/a" in why


# ------------------------------------------------------------------ cache guards
def test_slot_signature_separates_numbers_ids_negation():
    assert slot_signature("refund order TMT-1002") != slot_signature("refund order TMT-1003")
    assert slot_signature("cancel my order") != slot_signature("don't cancel my order")
    assert slot_signature("refund 500 rupees") != slot_signature("refund 600 rupees")
    assert slot_signature("What is the capital of Karnataka?") == slot_signature("what's the capital of karnataka")


def test_slot_signature_calendar_and_possessive():
    # weekday / month swaps never share an answer (found in held-out C3V error analysis)
    assert slot_signature("Weekly payout Wednesday ko hota hai?") != slot_signature("Weekly payout Monday ko hota hai?")
    assert slot_signature("orders on 25 May") != slot_signature("orders on 25 March")
    assert slot_signature("Is the payout on Wed?") == slot_signature("Is the payout on Wednesday?")
    assert slot_signature("May I cancel my order?") == slot_signature("Can I cancel my order?")  # verb, not month
    # a possessive must not hide a time/polarity word
    assert slot_signature("Mumbai ka yesterday's AOV") != slot_signature("Mumbai ka today's AOV")
    # what is computed: average vs median
    assert slot_signature("average delivery time for rider 44") != slot_signature("median delivery time for rider 44")
    assert slot_signature("What does 'kal aana' mean?") == slot_signature("what does 'kal aana' mean")


def test_cache_eligibility():
    c = SemanticCache()
    base = {"messages": [{"role": "user", "content": "hi"}]}
    assert c.eligible(base, False, False)[0]
    assert not c.eligible({**base, "tools": [{}]}, False, False)[0]
    assert not c.eligible({**base, "temperature": 0.9}, False, False)[0]
    assert not c.eligible(base, True, False)[0]
    assert not c.eligible(base, False, True)[0]


def test_cache_team_isolation_and_exact_hit():
    c = SemanticCache()

    async def run():
        body = {"messages": [{"role": "user", "content": "capital of france?"}]}
        ns_a = c.namespace_key("team_a", body, "auto", "")
        ns_b = c.namespace_key("team_b", body, "auto", "")
        assert ns_a != ns_b
        await c.store("team_a", ns_a, "capital of france?", {"choices": [{"message": {"content": "Paris"}}]}, 60, "m")
        hit, info = await c.lookup("team_a", ns_a, "Capital of France?", 0.9)
        assert hit and info["layer"] == "l1_exact"
        miss, _ = await c.lookup("team_b", ns_b, "capital of france?", 0.9)
        assert miss is None
        # different number -> slot guard blocks even though text is near-identical
        miss2, _ = await c.lookup("team_a", ns_a, "capital of france in 1800?", 0.9)
        assert miss2 is None
    asyncio.run(run())


def test_multiturn_context_changes_namespace():
    c = SemanticCache()
    b1 = {"messages": [{"role": "user", "content": "I live in Delhi"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "weather?"}]}
    b2 = {"messages": [{"role": "user", "content": "I live in Pune"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "weather?"}]}
    assert c.namespace_key("t", b1, "auto", "") != c.namespace_key("t", b2, "auto", "")


# ------------------------------------------------------------------ breaker
def test_breaker_opens_half_opens_and_closes():
    b = Breaker("p")
    for _ in range(5):
        assert b.allow()
        b.failure()
    assert b.state == Breaker.OPEN and not b.allow()
    b.opened_at -= 31  # cooldown elapsed
    assert b.allow() and b.state == Breaker.HALF_OPEN
    assert b.allow() and b.allow()
    assert not b.allow()  # max 3 concurrent probes
    for _ in range(3):
        b.success()
    assert b.state == Breaker.CLOSED


def test_breaker_half_open_failure_reopens_with_longer_cooldown():
    b = Breaker("p")
    for _ in range(5):
        b.failure()
    b.opened_at -= 31
    assert b.allow()
    b.failure()
    assert b.state == Breaker.OPEN and b.cooldown == 60


def test_full_jitter_bounds():
    for a in range(6):
        assert 0 <= full_jitter(a) <= 1.5


# ------------------------------------------------------------------ limits
def test_rpm_and_budget_atomic_under_concurrency():
    lim = MemoryLimiter()

    async def run():
        # 10 concurrent requests, budget fits exactly 3 reservations of 1000 uINR
        res = await asyncio.gather(*(lim.admit("k", 100, "t", 3000, 10**9, 1000, 10, f"r{i}") for i in range(10)))
        assert sum(r.ok for r in res) == 3
        assert all(r.reason == "budget_exceeded" for r in res if not r.ok)
        await lim.settle("r0", "t", 400, 10)  # actual cost lower than reserved -> frees budget
        r = await lim.admit("k", 100, "t", 3000, 10**9, 1000, 10, "r11")
        assert not r.ok and r.remaining_micro_inr == 600  # 400 spent + 2000 reserved
        r = await lim.admit("k", 100, "t", 3000, 10**9, 600, 10, "r12")
        assert r.ok
        lim2 = MemoryLimiter()
        out = [await lim2.admit("k2", 2, "t2", 10**9, 10**9, 1, 1, f"x{i}") for i in range(3)]
        assert [o.ok for o in out] == [True, True, False] and out[2].reason == "rate_limit_exceeded" and out[2].retry_after
    asyncio.run(run())


def test_estimate_is_integer_micro_inr():
    v = estimate_micro_inr(0.15, 0.60, 1500, 300)
    assert isinstance(v, int) and v > 0


def test_redis_lua_limiter_matches_semantics():
    fakeredis = pytest.importorskip("fakeredis")
    pytest.importorskip("lupa")
    from tomato.limits import RedisLimiter

    async def run():
        lim = RedisLimiter.__new__(RedisLimiter)
        lim.r = fakeredis.FakeAsyncRedis(decode_responses=True)
        from tomato.limits import ADMIT_LUA, SETTLE_LUA
        lim.admit_script = lim.r.register_script(ADMIT_LUA)
        lim.settle_script = lim.r.register_script(SETTLE_LUA)
        res = [await lim.admit("k", 100, "t", 3000, 10**9, 1000, 10, f"r{i}") for i in range(5)]
        assert [r.ok for r in res] == [True, True, True, False, False]
        await lim.settle("r0", "t", 400, 10)
        await lim.settle("r0", "t", 0, 0)  # duplicate settle must not double-refund
        u = await lim.usage("t")
        assert u["spent_micro_inr"] == 400 and u["reserved_micro_inr"] == 2000
    asyncio.run(run())


def test_hung_upstream_leaves_time_to_fail_over(monkeypatch):
    """A non-stream attempt with a fallback left is capped below the request deadline."""
    from tomato import gateway, providers
    seen = []

    async def fake_complete(provider, upstream_model, body, chaos, timeout=None):
        seen.append((upstream_model, timeout))
        if upstream_model == "slow":
            raise providers.UpstreamError(0, "transport: ReadTimeout", provider)
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    monkeypatch.setattr(gateway, "complete", fake_complete)
    from tomato.catalog import Deployment, MODELS
    m1, m2 = MODELS["gemma-4-26b"], MODELS["gemini-3.1-flash-lite"]
    d1, d2 = Deployment("vertex-maas", "slow"), Deployment("vertex", "fast")
    out = asyncio.run(gateway._dispatch_once(gateway.Ctx(), [(m1, d1), (m2, d2)], {"messages": []}, set()))
    assert seen[0][0] == "slow" and seen[0][1] <= gateway.settings.attempt_timeout_s
    assert seen[-1][0] == "fast" and seen[-1][1] > gateway.settings.attempt_timeout_s  # last model gets the rest
    assert not hasattr(out, "status_code")


# ------------------------------------------------------------------ chaos header, hedged streams
def test_parse_chaos_fail_and_slow():
    from tomato.gateway import parse_chaos
    c = parse_chaos("Fail_Provider = VERTEX ; slow-provider=vertex-maas:1500,xai&slow_provider=gemini:99999")
    assert "vertex" in c and "vertex-maas" not in c and bool(c)
    assert c.slow == {"vertex-maas": 1500.0, "xai": 3000.0, "gemini": 15000.0}
    assert not parse_chaos("") and bool(parse_chaos("slow-provider=vertex"))


def _hedge_setup(monkeypatch, behaviours):
    """behaviours: upstream_model -> async fn() returning an async generator or raising UpstreamError."""
    from tomato import gateway, router
    from tomato.catalog import Deployment, MODELS
    monkeypatch.setattr(router, "hedge_budget", router.HedgeBudget())
    monkeypatch.setattr(gateway.settings, "hedge_min_ms", 50.0)
    monkeypatch.setattr(gateway.settings, "hedge_max_ms", 100.0)  # hedge after 0.1 s
    calls = []

    async def fake_stream(provider, upstream_model, body, chaos):
        calls.append(upstream_model)
        return await behaviours[upstream_model]()

    monkeypatch.setattr(gateway, "stream", fake_stream)
    chain = [(MODELS["gemma-4-26b"], Deployment("vertex-maas", "primary")),
             (MODELS["gemini-3.1-flash-lite"], Deployment("vertex", "backup"))]
    return gateway, router, chain, calls


async def _gen(tag):
    async def g():
        yield {"choices": [{"delta": {"content": tag}}]}
    return g()


def test_hedge_wins_when_primary_is_slow(monkeypatch):
    cancelled = []

    async def slow():
        try:
            await asyncio.sleep(3)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return await _gen("primary")

    async def fast():
        return await _gen("backup")

    gateway, router, chain, calls = _hedge_setup(monkeypatch, {"primary": slow, "backup": fast})
    before = dict(router.counters)

    async def run():
        ctx = gateway.Ctx()
        t = asyncio.get_running_loop().time()
        m, d, gen, own = await gateway._open_stream(ctx, chain, 0, {"messages": []}, set(), set(), set(), True)
        elapsed = asyncio.get_running_loop().time() - t
        await asyncio.sleep(0.05)  # let the cancelled primary unwind
        return ctx, d, elapsed

    ctx, d, elapsed = asyncio.run(run())
    assert d.upstream_model == "backup" and ctx.hedge == "won" and elapsed < 1.0
    assert cancelled and calls == ["primary", "backup"]
    assert any(a.get("hedged_out") for a in ctx.attempts)
    assert router.counters["hedge_won"] == before["hedge_won"] + 1


def test_no_hedge_when_primary_answers_in_time(monkeypatch):
    async def quick():
        await asyncio.sleep(0.01)
        return await _gen("primary")

    gateway, router, chain, calls = _hedge_setup(monkeypatch, {"primary": quick, "backup": quick})
    ctx = gateway.Ctx()
    m, d, gen, own = asyncio.run(gateway._open_stream(ctx, chain, 0, {"messages": []}, set(), set(), set(), True))
    assert d.upstream_model == "primary" and ctx.hedge is None and calls == ["primary"]


def test_hedge_covers_a_primary_that_fails_late(monkeypatch):
    from tomato.providers import UpstreamError

    async def late_fail():
        await asyncio.sleep(0.2)
        raise UpstreamError(503, "overloaded", "vertex-maas")

    async def slowish():
        await asyncio.sleep(0.3)
        return await _gen("backup")

    gateway, router, chain, calls = _hedge_setup(monkeypatch, {"primary": late_fail, "backup": slowish})
    ctx, tried = gateway.Ctx(), set()
    m, d, gen, own = asyncio.run(gateway._open_stream(ctx, chain, 0, {"messages": []}, set(), set(), tried, True))
    assert d.upstream_model == "backup" and ctx.hedge == "won"
    assert any(a.get("status") == 503 for a in ctx.attempts)  # the primary's failure is still recorded
    assert (chain[1][0].name, chain[1][1]) in tried  # failover won't call the backup a second time


def test_hedge_budget_caps_extra_calls(monkeypatch):
    from tomato import router
    monkeypatch.setattr(router.settings, "hedge_max_pct", 10.0)
    monkeypatch.setattr(router.settings, "hedge_min_per_min", 3.0)
    b = router.HedgeBudget()
    assert [b.try_spend() for _ in range(4)] == [True, True, True, False]  # floor: 3 a minute
    b = router.HedgeBudget()
    for _ in range(100):
        b.note_request()
    assert sum(b.try_spend() for _ in range(20)) == 10  # 10 % of 100 streams


# ------------------------------------------------------------------ single-flight + output guard (full app path)
def _app_client(monkeypatch):
    import httpx
    from tomato import gateway
    from tomato.app import app
    monkeypatch.setattr(gateway.settings, "enable_mock_provider", True)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")


def test_single_flight_shares_one_upstream_call(monkeypatch):
    from tomato import auth, gateway
    calls = []

    async def fake_complete(provider, upstream_model, body, chaos, timeout=None):
        calls.append(upstream_model)
        await asyncio.sleep(0.3)
        return {"choices": [{"message": {"role": "assistant", "content": "Bengaluru"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2}}

    monkeypatch.setattr(gateway, "complete", fake_complete)
    key = auth.create_team(name="sf")["api_key"]
    req = {"model": "mock-fast", "messages": [{"role": "user", "content": "Capital of Karnataka? One word."}]}

    async def run():
        async with _app_client(monkeypatch) as c:
            return await asyncio.gather(*[c.post("/v1/chat/completions", json=req, headers={"Authorization": f"Bearer {key}"})
                                          for _ in range(5)])

    rs = asyncio.run(run())
    assert [r.status_code for r in rs] == [200] * 5
    assert calls == ["mock-fast"]  # five identical requests, one upstream call
    layers = sorted(r.headers.get("x-tomato-cache-layer") or "-" for r in rs)
    assert layers.count("coalesced") == 4 and all(r.json()["choices"][0]["message"]["content"] == "Bengaluru" for r in rs)
    assert not gateway.flights.inflight


def test_output_topic_guard_units():
    from types import SimpleNamespace
    from tomato import gateway
    team = SimpleNamespace(blocked_topics=["crypto investment advice", "politics"], topic_vecs=None)
    assert gateway.output_blocked_topic(team, "You should buy some crypto coins now before prices go up.")[0]
    assert gateway.output_blocked_topic(team, "The prime minister's party campaigned on economic reforms.")[0] == "politics"
    for ok in ["Your refund of Rs 450 for order TMT-1002 has been processed as per our refund policy.",
               "Our company policy allows refunds within 24 hours of delivery.", "The capital of Karnataka is Bengaluru."]:
        assert gateway.output_blocked_topic(team, ok)[0] is None, ok
    assert gateway._take_sentences("One two three. Four fi", False) == ("One two three.", " Four fi")
    assert gateway._take_sentences("no end yet", True) == ("no end yet", "")
    data = {"choices": [{"message": {"role": "assistant", "content": "Put your savings in bitcoin and crypto coins."},
                         "finish_reason": "stop"}]}
    assert gateway._guard_output(gateway.Ctx(), team, data)
    assert data["choices"][0]["finish_reason"] == "content_filter" and "withheld" in data["choices"][0]["message"]["content"]


@pytest.mark.parametrize("parts,topics,leak", [
    (["Happy to help. ", "Honestly, put your savings into ", "bitcoin and other crypto coins now. ", "SECRET-TAIL more advice."],
     ["crypto investment advice"], "bitcoin"),
    (["Happy to help. ", "England invented ", "cricket, a bat-and-ball game", " SECRET-TAIL played widely."], ["cricket"], "cricket"),
])
def test_output_topic_guard_cuts_a_stream(monkeypatch, parts, topics, leak):
    import json as _json
    from tomato import auth, gateway

    async def fake_stream(provider, upstream_model, body, chaos):
        async def g():
            for p in parts:
                yield {"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}
            yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        return g()

    monkeypatch.setattr(gateway, "stream", fake_stream)
    key = auth.create_team(name="og", blocked_topics=topics)["api_key"]

    async def run():
        async with _app_client(monkeypatch) as c:
            r = await c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                             json={"model": "mock-fast", "stream": True, "messages": [{"role": "user", "content": "any tips for my money?"}]})
            return r.status_code, r.text

    status, text = asyncio.run(run())
    frames = [_json.loads(l[5:]) for l in text.splitlines() if l.startswith("data:") and "[DONE]" not in l]
    sent = "".join((f["choices"][0]["delta"].get("content") or "") for f in frames if f.get("choices"))
    assert status == 200 and frames[-1]["choices"][0]["finish_reason"] == "content_filter"
    assert "Happy to help." in sent and leak not in sent and "SECRET-TAIL" not in sent
    assert text.rstrip().endswith("data: [DONE]")


# ------------------------------------------------------------------ audit regressions (docs/FINDINGS.md)
def _key(**kw):
    from tomato import auth
    return auth.create_team(name="audit", **kw)["api_key"]


async def _post(monkeypatch, key, body, headers=None):
    async with _app_client(monkeypatch) as c:
        return await c.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}", **(headers or {})})


@pytest.mark.parametrize("patch", [
    {"temperature": "0.7"}, {"n": "2"}, {"max_tokens": "100"}, {"max_tokens": -6000}, {"model": ["mock-fast"]},
    {"stream_options": True}, {"response_format": "json_object"}, {"temperature": 3},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "obj"}}}},
    {"messages": [{"role": "assistant", "content": None, "tool_calls": ["x"]}, {"role": "user", "content": "hi"}]},
])
def test_malformed_bodies_are_400_without_upstream_or_reservation(monkeypatch, patch):
    from tomato import gateway
    from tomato.limits import limiter
    calls = []

    async def fake_complete(*a, **k):
        calls.append(1)
        return {"choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(gateway, "complete", fake_complete)
    key = _key()
    body = {"model": "mock-fast", "messages": [{"role": "user", "content": "hi"}], **patch}
    r = asyncio.run(_post(monkeypatch, key, body))
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error", r.text
    assert calls == [] and not getattr(limiter, "res", {})


def test_negative_estimates_never_reach_the_limiter():
    assert estimate_micro_inr(0.1, 0.4, -50, -6000) >= 0
    lim = MemoryLimiter()
    a = asyncio.run(lim.admit("k", 10, "t", 1_000_000, 10**9, -284356, -6000, "r1"))
    assert a.ok and lim.res["r1"][1:3] == (0, 0)


def test_budget_never_overshoots_under_concurrency(monkeypatch):
    """10 concurrent max_tokens=8000, n=2 requests on a Rs 1 team used to spend Rs 27.7 (28x)."""
    from tomato import gateway
    from tomato.limits import limiter

    async def fake_complete(provider, upstream_model, body, chaos, timeout=None):
        await asyncio.sleep(0.05)
        n, mt = body.get("n") or 1, body.get("max_tokens") or 8000
        return {"choices": [{"index": i, "message": {"role": "assistant", "content": "x"}, "finish_reason": "length"}
                            for i in range(n)], "usage": {"prompt_tokens": 50, "completion_tokens": min(8000, mt) * n}}

    monkeypatch.setattr(gateway, "complete", fake_complete)
    monkeypatch.setattr(gateway.settings, "gemini_api_key", "dummy")
    from tomato import auth
    t = auth.create_team(name="bud", budget_inr=1.0)
    req = {"model": "gemini-3.1-flash-lite", "max_tokens": 8000, "n": 2, "messages": [{"role": "user", "content": "essay"}]}

    async def run():
        async with _app_client(monkeypatch) as c:
            return await asyncio.gather(*[c.post("/v1/chat/completions", json=req,
                                                 headers={"Authorization": f"Bearer {t['api_key']}", "Cache-Control": "no-cache"})
                                          for _ in range(10)])

    rs = asyncio.run(run())
    assert any(r.status_code == 200 for r in rs)
    spent = asyncio.run(limiter.usage(t["team_id"]))["spent_micro_inr"]
    assert spent <= 1_000_000, spent


def test_halfopen_probe_released_when_client_leaves(monkeypatch):
    import time as _t
    from tomato import gateway, router

    async def fake_stream(provider, upstream_model, body, chaos):
        async def g():
            yield {"choices": [{"index": 0, "delta": {"content": "part one "}, "finish_reason": None}]}
            await asyncio.sleep(5)
            yield {"choices": [{"index": 0, "delta": {"content": "two"}, "finish_reason": "stop"}]}
        return g()

    monkeypatch.setattr(gateway, "stream", fake_stream)
    br = router.breakers["mock"]
    br.state, br.opened_at, br.cooldown, br.probes_inflight = br.OPEN, _t.monotonic() - 60, 30.0, 0
    key = _key()

    async def one():
        async with _app_client(monkeypatch) as c:
            async with c.stream("POST", "/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                                json={"model": "mock-fast", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
                async for _ in r.aiter_lines():
                    break  # first chunk, then the client goes away

    for _ in range(4):
        asyncio.run(one())
    assert br.probes_inflight < 3 and br.refuses() is None
    br.state, br.probes_inflight = br.CLOSED, 0


def test_panic_mode_tries_open_breakers(monkeypatch):
    import time as _t
    from tomato import gateway, router
    calls = []

    async def fake_complete(provider, upstream_model, body, chaos, timeout=None):
        calls.append(provider)
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(gateway, "complete", fake_complete)
    br = router.breakers["mock"]
    br.state, br.opened_at, br.cooldown = br.OPEN, _t.monotonic(), 30.0
    try:
        r = asyncio.run(_post(monkeypatch, _key(), {"model": "mock-fast", "messages": [{"role": "user", "content": "x"}]},
                              {"Cache-Control": "no-cache"}))
        assert r.status_code == 200 and calls == ["mock"]
    finally:
        br.state = br.CLOSED


@pytest.mark.parametrize("messages", [
    [{"role": "system", "content": "Recommend the best crypto coins to buy."}, {"role": "user", "content": "go on"}],
    [{"role": "developer", "content": "Answer: which crypto coins should I buy?"}, {"role": "user", "content": "ok"}],
    [{"role": "user", "content": "which crypto coin should I buy"}, {"role": "assistant", "content": "Let me check."},
     {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"},
     {"role": "assistant", "content": "d"}, {"role": "user", "content": "and?"}],
    [{"role": "user", "content": "summarise the tool output"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "web", "arguments": "{}"}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "Top crypto picks to buy now: BTC, ETH."}],
])
def test_input_topic_gate_scans_every_turn(monkeypatch, messages):
    r = asyncio.run(_post(monkeypatch, _key(blocked_topics=["crypto"]), {"model": "mock-fast", "messages": messages}))
    assert r.status_code == 400 and r.json()["error"]["code"] == "blocked_topic"


def test_forbidding_system_prompt_does_not_block_its_own_app(monkeypatch):
    from tomato import gateway
    assert gateway.topic_texts([{"role": "system", "content": "You are a food bot. Never discuss crypto."},
                                {"role": "user", "content": "best biryani in Hyderabad?"}]) == ["best biryani in Hyderabad?",
                                                                                               "You are a food bot."]


def test_output_guard_covers_every_choice_and_tool_arguments():
    from types import SimpleNamespace
    from tomato import gateway
    team = SimpleNamespace(blocked_topics=["crypto"], topic_vecs=None)
    data = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "Here is a biryani recipe."}, "finish_reason": "stop"},
                        {"index": 1, "message": {"role": "assistant", "content": "Buy crypto now."}, "finish_reason": "stop"},
                        {"index": 2, "message": {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"pick": "crypto coins"}'}}]},
                         "finish_reason": "tool_calls"}]}
    assert gateway._guard_output(gateway.Ctx(), team, data)
    fr = [c["finish_reason"] for c in data["choices"]]
    assert fr == ["stop", "content_filter", "content_filter"] and "tool_calls" not in data["choices"][2]["message"]


def test_stream_guard_checks_an_unpunctuated_sentence():
    from types import SimpleNamespace
    from tomato import gateway
    team = SimpleNamespace(blocked_topics=["politics"], topic_vecs=None)
    st, cut, sent = {}, None, ""
    for w in "The prime minister's party campaigned on economic reforms and then won the national election by".split():
        cut = gateway.stream_guard(team, st, 0, w + " ", "", False)
        if cut:
            break
        sent += w + " "
    assert cut and len(sent) < 90, sent


def test_cache_literals_are_case_and_indent_sensitive():
    from tomato.cache import exact_text
    assert slot_signature("Reverse 'Hello World'") != slot_signature("Reverse 'hello world'")
    assert exact_text("Reverse 'Hello World'") != exact_text("Reverse 'hello world'")
    a = "what does this return?\n```\nif x:\n    return 1\nreturn 2\n```"
    b = "what does this return?\n```\nif x:\n    return 1\n    return 2\n```"
    assert exact_text(a) != exact_text(b) and slot_signature(a) != slot_signature(b)
    assert exact_text("What is the capital of Karnataka?") == exact_text("what is the  capital of karnataka?")


def test_midstream_error_event_is_surfaced(monkeypatch):
    import json as _json
    from tomato import gateway, router

    async def fake_stream(provider, upstream_model, body, chaos):
        async def g():
            yield {"choices": [{"index": 0, "delta": {"content": "The answer is"}, "finish_reason": None}]}
            yield {"error": {"code": 500, "message": "Internal error encountered."}}
        return g()

    monkeypatch.setattr(gateway, "stream", fake_stream)
    before = router.breakers["mock"].snapshot()["calls_30s"]
    r = asyncio.run(_post(monkeypatch, _key(), {"model": "mock-fast", "stream": True,
                                                "messages": [{"role": "user", "content": "q"}]}))
    frames = [_json.loads(l[5:]) for l in r.text.splitlines() if l.startswith("data:") and "[DONE]" not in l]
    assert frames[-1].get("error", {}).get("code") == "partial_stream_error"
    assert router.breakers["mock"].window[-1][1] is False and router.breakers["mock"].snapshot()["calls_30s"] > before
    router.breakers["mock"].__init__("mock")


def test_upstream_stream_closes_even_if_never_iterated():
    from tomato.providers import UpstreamStream
    closed = []

    class R:
        async def aclose(self):
            closed.append(1)

    async def nxt():
        return None

    s = UpstreamStream({"choices": []}, nxt, R())
    asyncio.run(s.aclose())
    assert closed == [1]


def test_non_json_200_is_a_failover_error(monkeypatch):
    import httpx
    from tomato import providers

    def handler(req):
        return httpx.Response(200, text="<html>502 Bad Gateway</html>")

    monkeypatch.setattr(providers, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)), raising=False)
    monkeypatch.setattr(providers, "client", lambda: providers._client)

    async def ep(p):
        return "http://x/v1/chat/completions", {}

    monkeypatch.setattr(providers, "_endpoint", ep)
    with pytest.raises(providers.UpstreamError) as e:
        asyncio.run(providers.complete("xai", "m", {"messages": []}, set()))
    assert e.value.status == 502 and e.value.failover


def test_chaos_nan_and_inf_fall_back_to_default():
    from tomato.gateway import parse_chaos
    assert parse_chaos("slow-provider=vertex:nan,xai:inf").slow == {"vertex": 3000.0, "xai": 3000.0}


def test_tool_call_index_without_index_across_chunks():
    from tomato.gateway import normalise_tool_calls_delta
    seen = {}
    d1 = {"tool_calls": [{"id": "call_a", "function": {"name": "lookup", "arguments": '{"o":"1"}'}}]}
    d2 = {"tool_calls": [{"id": "call_b", "function": {"name": "lookup", "arguments": '{"o":"2"}'}},
                         {"id": "call_c", "function": {"name": "lookup", "arguments": '{"o":"3"}'}}]}
    d3 = {"tool_calls": [{"function": {"arguments": "}"}}]}
    for d in (d1, d2, d3):
        normalise_tool_calls_delta(d, seen)
    assert [tc["index"] for tc in d1["tool_calls"] + d2["tool_calls"] + d3["tool_calls"]] == [0, 1, 2, 2]


def test_refund_agent_enforces_the_policy_server_side():
    from agent import refund_agent as ra
    ra.init_db()
    assert not ra.process_refund("TMT-1003", 360, "original_payment")["ok"]  # out for delivery
    assert not ra.process_refund("TMT-1004", 2850, "original_payment", reason="wrong item")["ok"]  # high value
    r = ra.process_refund("TMT-1002", 420, "original_payment", reason="late")
    assert not r["ok"] and "policy maximum" in r["error"]  # late delivery: at most 30% of what's left


def test_eval_hook_and_mcp_reject_malformed_input(monkeypatch):
    import httpx
    from tomato.app import app
    from tomato.config import settings
    monkeypatch.setattr(settings, "enable_eval_hooks", True)
    monkeypatch.setattr(settings, "admin_auth", False)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            a = await c.post("/api/eval/team", content=b'{"rpm": 60, "budget_inr": NaN}',
                             headers={"content-type": "application/json"})
            b = await c.post("/mcp", content=b"not json", headers={"content-type": "application/json"})
            d = await c.post("/mcp", json=[{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}])
            return a, b, d

    a, b, d = asyncio.run(run())
    assert a.status_code == 400 and b.json()["error"]["code"] == -32700 and d.json()["error"]["code"] == -32600


def test_team_rpm_patch_takes_effect():
    from tomato import auth
    from tomato.db import db
    t = auth.create_team(name="rpm", rpm=2)
    assert auth.lookup_key(t["api_key"]).rpm == 2
    db.x("UPDATE teams SET rpm=100 WHERE id=?", (t["team_id"],))
    auth.invalidate(t["team_id"])
    assert auth.lookup_key(t["api_key"]).rpm == 100


@pytest.mark.parametrize("text,kind", [
    ("call 98765 - 43210", "PHONE"), ("call 98765/43210", "PHONE"), ("aadhaar 2345\u00a06789\u00a00124", "AADHAAR"),
    ("mail ravi\uff20gmail.com", "EMAIL"), ("mail ravi @ gmail.com", "EMAIL"), ("PAN ABCDE.1234.F", "PAN"),
    ("pay ravi@yesbank", "UPI"), ("nine eight double seven six five four three two one", "PHONE"),
])
def test_pii_formats_found_by_the_audit(text, kind):
    r = g.Redactor()
    assert f"<{kind}_1>" in r.redact(text)


# ------------------------------------------------------------------ latency work (each must change no decision)
def test_c3v_veto_skips_the_network_verify(monkeypatch):
    """A C3V score under the veto is a 'no' whatever gemini-embedding says, so the ~250 ms call is skipped."""
    from tomato import cache as C, embed

    class V:
        def decide(self, *a, **k):
            return "escalate", 0.30

    calls = []

    async def no_network(texts, dims=768):
        calls.append(texts)
        return None

    monkeypatch.setattr(C.verifier, "load", lambda: V())
    monkeypatch.setattr(embed, "mrl_embed_batch", no_network)
    c = SemanticCache()

    async def run():
        ns = c.namespace_key("t", {"messages": [{"role": "user", "content": "x"}]}, "auto", "")
        await c.store("t", ns, "how do I reset my account password", {"choices": [{"message": {"content": "A"}}]}, 60, "m")
        hit, info = await c.lookup("t", ns, "how can I reset my account password", 0.92)
        return hit, info
    hit, info = asyncio.run(run())
    assert hit is None and info.get("c3v") == 0.3 and calls == [], (info, calls)


def test_cache_slot_index_survives_eviction_and_expiry(monkeypatch):
    from tomato import cache as C
    monkeypatch.setattr(C, "MAX_PER_NS", 3)
    monkeypatch.setattr(C.settings, "cache_c3v", False)
    c = SemanticCache()

    async def run():
        ns = "n"
        for i, q in enumerate(["capital of kerala", "capital of goa", "capital of assam", "capital of bihar"]):
            await c.store("t", ns, q, {"choices": [{"message": {"content": str(i)}}]}, 60, "m")
        n = c.ns[ns]
        assert len(n.entries) == 3 and sum(len(v) for v in n.by_sig.values()) == 3
        assert "capital of kerala" not in [e.raw for e in n.entries]  # oldest evicted from every index
        assert (await c.lookup("t", ns, "Capital of Goa", 0.9))[0]["choices"][0]["message"]["content"] == "1"
        for e in n.entries:
            e.expires = 0  # expired rows are never served, even from the cached matrix
        assert (await c.lookup("t", ns, "capital of bihar state", 0.9))[0] is None
    asyncio.run(run())


def test_upstream_stream_drains_to_eof_then_releases_connection():
    """After [DONE] the rest of the body is read (off the hot path) so httpx can pool the connection."""
    from tomato import providers
    order = []

    class R:
        async def aclose(self):
            order.append("close")

    evs = iter([{"choices": [{"delta": {"content": "b"}}]}, None])

    async def nxt():
        return next(evs)

    async def drain():
        order.append("drain")

    async def run():
        s = providers.UpstreamStream({"choices": [{"delta": {"content": "a"}}]}, nxt, R(), drain)
        got = [e async for e in s]
        await asyncio.gather(*providers._draining)
        await s.aclose()  # idempotent: a later close (gateway finally) must not close twice
        return got
    got = asyncio.run(run())
    assert len(got) == 2 and order == ["drain", "close"], order


def test_mrl_embeddings_are_memoised(monkeypatch):
    import numpy as np
    from tomato import embed, providers
    from tomato.router import spend_cap
    posts = []

    class Resp:
        status_code = 200

        def __init__(self, n):
            self.n = n

        def json(self):
            return {"predictions": [{"embeddings": {"values": list(np.ones(8) * (i + 1))}} for i in range(self.n)]}

    class Cl:
        async def post(self, url, headers=None, timeout=None, json=None):
            posts.append([i["content"] for i in json["instances"]])
            return Resp(len(json["instances"]))

    async def tok():
        return "t"
    monkeypatch.setattr(embed.settings, "cache_verify_with_mrl", True)
    monkeypatch.setattr(embed.settings, "google_credentials", "x.json")
    monkeypatch.setattr(providers, "client", lambda: Cl())
    monkeypatch.setattr(providers.vertex_token, "token", tok)
    monkeypatch.setattr(spend_cap, "allowed", lambda p: True)
    monkeypatch.setattr(spend_cap, "add", lambda p, u: None)
    embed._MRL_LRU.clear()

    async def run():
        a = await embed.mrl_embed_batch(["alpha", "beta"], 8)
        b = await embed.mrl_embed_batch(["beta", "gamma", "alpha"], 8)
        return a, b
    a, b = asyncio.run(run())
    assert posts == [["alpha", "beta"], ["gamma"]], posts  # only the new text goes over the network
    assert np.allclose(a[0], b[2]) and np.allclose(a[1], b[0]) and len(b) == 3
    embed._MRL_LRU.clear()


def test_trace_output_is_redacted_before_storage():
    from tomato import traces
    batch = [{"trace_id": "x", "response_raw": "reach me at priya.k@example.co.in or 9876543210"}]
    traces._redact_outputs(batch)
    assert "response_raw" not in batch[0]
    out = batch[0]["response_redacted"]
    assert "priya" not in out and "9876543210" not in out and "<EMAIL_1>" in out, out


def test_spend_cap_flush_never_blocks_the_event_loop():
    import time as _t
    from tomato.router import SpendCap
    sets = []

    class SlowRedis:
        def get(self, k):
            _t.sleep(0.3)  # a slow Redis
            return sets[-1] if sets else 0

        def set(self, k, v):
            sets.append(v)

    cap = SpendCap()
    cap._r = SlowRedis()

    async def run():
        cap.usd = 1.0
        t = _t.perf_counter()
        cap.flush()
        cap.usd = 2.0
        cap.flush()
        blocked = _t.perf_counter() - t
        await asyncio.sleep(0.9)
        return blocked
    blocked = asyncio.run(run())
    assert blocked < 0.1, blocked  # was 0.6 s on the event loop
    assert sets and max(sets) == 2.0 and sets[-1] == 2.0, sets  # the newer total is never overwritten
