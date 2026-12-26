"""Per-key RPM limits and per-team token + INR budgets, with a reserve -> settle protocol.

All money is integer micro-INR (1 INR = 1,000,000 uINR), so there's no float drift.
Admission is one atomic step: refill the key's token bucket, sweep expired reservations,
check that spent + reserved + estimate <= budget (and the same for tokens), then reserve.
Settlement replaces the reservation with the actual cost from the provider's usage numbers.

Backends: in-process (one asyncio lock, single replica) or Redis (one EVALSHA Lua
script, using Redis server TIME, so any number of gateway replicas share the same limits).
"""
import asyncio
import math
import time
from dataclasses import dataclass

from .config import settings

RES_TTL = 300.0


@dataclass
class Admission:
    ok: bool
    reason: str = ""
    retry_after: float | None = None
    remaining_rpm: int = 0
    remaining_micro_inr: int = 0


class MemoryLimiter:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, ts)
        self.spent: dict[str, int] = {}
        self.tokens_used: dict[str, int] = {}
        self.res: dict[str, tuple[str, int, int, float]] = {}  # req_id -> (team, micro, tokens, exp)

    def _reserved(self, team):
        now = time.monotonic()
        micro = toks = 0
        for rid, (t, m, k, exp) in list(self.res.items()):
            if exp < now:
                del self.res[rid]
                continue
            if t == team:
                micro += m
                toks += k
        return micro, toks

    async def admit(self, key: str, rpm: int, team: str, budget: int, token_budget: int,
                    est_micro: int, est_tokens: int, req_id: str) -> Admission:
        est_micro, est_tokens = max(0, int(est_micro)), max(0, int(est_tokens))
        async with self.lock:
            now = time.monotonic()
            tokens, ts = self.buckets.get(key, (float(rpm), now))
            tokens = min(float(rpm), tokens + (now - ts) * rpm / 60.0)
            if tokens < 1.0:
                self.buckets[key] = (tokens, now)
                return Admission(False, "rate_limit_exceeded", retry_after=math.ceil((1 - tokens) * 60.0 / max(rpm, 1)))
            r_micro, r_tok = self._reserved(team)
            spent = self.spent.get(team, 0)
            if spent + r_micro + est_micro > budget:
                self.buckets[key] = (tokens, now)
                return Admission(False, "budget_exceeded", remaining_micro_inr=max(0, budget - spent - r_micro))
            if self.tokens_used.get(team, 0) + r_tok + est_tokens > token_budget:
                self.buckets[key] = (tokens, now)
                return Admission(False, "token_budget_exceeded")
            self.buckets[key] = (tokens - 1.0, now)
            self.res[req_id] = (team, est_micro, est_tokens, now + RES_TTL)
            return Admission(True, remaining_rpm=int(tokens - 1), remaining_micro_inr=budget - spent - r_micro - est_micro)

    async def extend(self, req_id: str, team: str, budget: int, want: int) -> int:
        """Grow a live reservation by up to `want` uINR, as far as the budget allows. Returns the amount granted."""
        async with self.lock:
            r = self.res.get(req_id)
            if r is None or want <= 0:
                return 0
            r_micro, _ = self._reserved(team)
            g = max(0, min(int(want), budget - self.spent.get(team, 0) - r_micro))
            if g:
                self.res[req_id] = (r[0], r[1] + g, r[2], r[3])
            return g

    async def settle(self, req_id: str, team: str, micro: int, tokens: int) -> None:
        async with self.lock:
            self.res.pop(req_id, None)
            self.spent[team] = self.spent.get(team, 0) + micro
            self.tokens_used[team] = self.tokens_used.get(team, 0) + tokens

    async def usage(self, team: str) -> dict:
        r_micro, r_tok = self._reserved(team)
        return {"spent_micro_inr": self.spent.get(team, 0), "reserved_micro_inr": r_micro,
                "tokens_used": self.tokens_used.get(team, 0)}


ADMIT_LUA = """
-- KEYS[1]=bucket KEYS[2]=budget hash KEYS[3]=reservations zset
-- ARGV: rpm, budget, token_budget, est_micro, est_tokens, req_id, res_ttl
local t = redis.call('TIME'); local now = tonumber(t[1]) + tonumber(t[2]) / 1e6
local rpm = tonumber(ARGV[1])
local b = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(b[1]) or rpm; local ts = tonumber(b[2]) or now
tokens = math.min(rpm, tokens + (now - ts) * rpm / 60.0)
-- sweep expired reservations (at most 20 per call)
local expired = redis.call('ZRANGEBYSCORE', KEYS[3], '-inf', now, 'LIMIT', 0, 20)
for _, rid in ipairs(expired) do
  local m = redis.call('HGET', KEYS[2], 'r:' .. rid)
  if m then
    local mm, kk = string.match(m, '(-?%d+):(-?%d+)')
    redis.call('HINCRBY', KEYS[2], 'reserved', -(tonumber(mm) or 0))
    redis.call('HINCRBY', KEYS[2], 'reserved_tokens', -(tonumber(kk) or 0))
    redis.call('HDEL', KEYS[2], 'r:' .. rid)
  end
  redis.call('ZREM', KEYS[3], rid)
end
if tokens < 1 then
  redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now); redis.call('EXPIRE', KEYS[1], 120)
  return {0, 'rate_limit_exceeded', math.ceil((1 - tokens) * 60 / math.max(rpm, 1)), 0}
end
local h = redis.call('HMGET', KEYS[2], 'spent', 'reserved', 'tokens_used', 'reserved_tokens')
local spent = tonumber(h[1]) or 0; local reserved = tonumber(h[2]) or 0
local tused = tonumber(h[3]) or 0; local rtok = tonumber(h[4]) or 0
local est = math.max(0, tonumber(ARGV[4]) or 0); local estk = math.max(0, tonumber(ARGV[5]) or 0)
if spent + reserved + est > tonumber(ARGV[2]) then
  redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now); redis.call('EXPIRE', KEYS[1], 120)
  return {0, 'budget_exceeded', 0, math.max(0, tonumber(ARGV[2]) - spent - reserved)}
end
if tused + rtok + estk > tonumber(ARGV[3]) then
  redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now); redis.call('EXPIRE', KEYS[1], 120)
  return {0, 'token_budget_exceeded', 0, 0}
end
redis.call('HSET', KEYS[1], 'tokens', tokens - 1, 'ts', now); redis.call('EXPIRE', KEYS[1], 120)
redis.call('HINCRBY', KEYS[2], 'reserved', est); redis.call('HINCRBY', KEYS[2], 'reserved_tokens', estk)
redis.call('HSET', KEYS[2], 'r:' .. ARGV[6], est .. ':' .. estk)
redis.call('ZADD', KEYS[3], now + tonumber(ARGV[7]), ARGV[6])
return {1, 'ok', math.floor(tokens - 1), tonumber(ARGV[2]) - spent - reserved - est}
"""

SETTLE_LUA = """
-- idempotent: a settle after the sweep (or a duplicate settle) never double-refunds
local m = redis.call('HGET', KEYS[1], 'r:' .. ARGV[1])
if m then
  local mm, kk = string.match(m, '(-?%d+):(-?%d+)')
  redis.call('HINCRBY', KEYS[1], 'reserved', -(tonumber(mm) or 0))
  redis.call('HINCRBY', KEYS[1], 'reserved_tokens', -(tonumber(kk) or 0))
  redis.call('HDEL', KEYS[1], 'r:' .. ARGV[1])
  redis.call('ZREM', KEYS[2], ARGV[1])
end
redis.call('HINCRBY', KEYS[1], 'spent', tonumber(ARGV[2]))
redis.call('HINCRBY', KEYS[1], 'tokens_used', tonumber(ARGV[3]))
return 1
"""


EXTEND_LUA = """
-- KEYS[1]=budget hash; ARGV: req_id, budget, want. Grows a live reservation as far as the budget allows.
local m = redis.call('HGET', KEYS[1], 'r:' .. ARGV[1])
if not m then return 0 end
local mm, kk = string.match(m, '(-?%d+):(-?%d+)')
local h = redis.call('HMGET', KEYS[1], 'spent', 'reserved')
local free = tonumber(ARGV[2]) - (tonumber(h[1]) or 0) - (tonumber(h[2]) or 0)
local g = math.max(0, math.min(tonumber(ARGV[3]), free))
if g > 0 then
  redis.call('HINCRBY', KEYS[1], 'reserved', g)
  redis.call('HSET', KEYS[1], 'r:' .. ARGV[1], ((tonumber(mm) or 0) + g) .. ':' .. (tonumber(kk) or 0))
end
return g
"""


class RedisLimiter:
    def __init__(self, url: str):
        import redis.asyncio as aioredis
        self.r = aioredis.from_url(url, decode_responses=True)
        self.admit_script = self.r.register_script(ADMIT_LUA)
        self.settle_script = self.r.register_script(SETTLE_LUA)
        self.extend_script = self.r.register_script(EXTEND_LUA)

    async def extend(self, req_id, team, budget, want) -> int:
        if want <= 0:
            return 0
        return int(await self.extend_script(keys=[f"bud:{{{team}}}"], args=[req_id, int(budget), int(want)]))

    async def admit(self, key, rpm, team, budget, token_budget, est_micro, est_tokens, req_id) -> Admission:
        est_micro, est_tokens = max(0, int(est_micro)), max(0, int(est_tokens))
        ok, reason, a, b = await self.admit_script(
            keys=[f"rl:{key}", f"bud:{{{team}}}", f"res:{{{team}}}"],
            args=[rpm, budget, token_budget, est_micro, est_tokens, req_id, RES_TTL])
        if int(ok) == 1:
            return Admission(True, remaining_rpm=int(a), remaining_micro_inr=int(b))
        return Admission(False, reason, retry_after=float(a) if reason == "rate_limit_exceeded" else None,
                         remaining_micro_inr=int(b))

    async def settle(self, req_id, team, micro, tokens) -> None:
        await self.settle_script(keys=[f"bud:{{{team}}}", f"res:{{{team}}}"], args=[req_id, int(micro), int(tokens)])

    async def usage(self, team) -> dict:
        h = await self.r.hgetall(f"bud:{{{team}}}")
        return {"spent_micro_inr": int(h.get("spent", 0)), "reserved_micro_inr": int(h.get("reserved", 0)),
                "tokens_used": int(h.get("tokens_used", 0))}


limiter = RedisLimiter(settings.redis_url) if (settings.redis_url and settings.limiter_backend == "redis") else MemoryLimiter()


RESERVE_DEFAULT_OUT = 512  # output tokens reserved when max_tokens is unset
RESERVE_MAX_OUT = 2048  # an explicit max_tokens is reserved up to this (the budget clamp bounds the rest)


def reserve_out_tokens(max_out: int | None) -> int:
    return max(1, min(int(max_out), RESERVE_MAX_OUT)) if max_out else RESERVE_DEFAULT_OUT


def estimate_micro_inr(price_in: float, price_out: float, tokens_in: int, max_out: int | None, n: int = 1) -> int:
    """Reservation for one request: input plus the reserved output for each of its n choices. Never negative
    (a negative reservation used to corrupt the Redis limiter's reserved balance)."""
    out = reserve_out_tokens(max_out) * max(1, int(n or 1))
    usd = (max(0, tokens_in) * price_in + out * price_out) / 1e6
    return max(0, int(math.ceil(usd * settings.usd_inr * 1_000_000 * 1.10)))
