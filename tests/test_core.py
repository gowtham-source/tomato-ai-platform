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
