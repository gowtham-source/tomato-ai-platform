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
