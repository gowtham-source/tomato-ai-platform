"""Routing, health tracking, circuit breakers, retries and failover.

Health is tracked per *deployment* (provider, upstream_model):
  - Peak-EWMA TTFT: a spike snaps the estimate up immediately, recovery decays with tau=10s.
    Score = ewma_ttft * (inflight + 1)  -> used by the `fastest` policy.
  - Circuit breaker per provider (CLOSED -> OPEN -> HALF_OPEN):
      CLOSED: sliding 30s window; opens at >=50% failures with >=10 calls, or 5 consecutive failures.
      OPEN: skipped by the router; cooldown 30s, doubling to 120s on repeated trips.
      HALF_OPEN: at most 3 concurrent probe requests; 3 successes close it, 1 failure re-opens.
    Chaos-injected failures never touch breaker state (per-request test hook only).
  - Panic mode: if every candidate's breaker is open, try them anyway (least recently failed first)
    rather than return a guaranteed 503.
  - Hedging (streams): each deployment keeps its last 64 TTFTs; if the primary has no first token by
    ~its p95 (<= 3x median, clamped to HEDGE_MIN_MS..HEDGE_MAX_MS), one backup on another provider
    races it. HedgeBudget caps the extra calls at HEDGE_MAX_PCT % of streams.
Retries: full-jitter backoff (base 100ms, cap 1.5s), at most 1 retry on the same deployment,
then fail over; Retry-After > 2s skips straight to failover. A per-provider retry budget caps
retries at 20% of recent traffic (min 10/s) so retries can't amplify an outage.
"""
import asyncio
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from . import catalog
from .catalog import MODELS, POLICY_POOLS, Deployment, Model
from .config import settings
from .db import db

TAU = 10.0


@dataclass
class DeployHealth:
    ewma_ttft: float
    last: float = field(default_factory=time.monotonic)
    inflight: int = 0
    cooldown_until: float = 0.0  # per-deployment 429 cooldown (quota is per model, not per provider)
    ttft: deque = field(default_factory=lambda: deque(maxlen=64))  # recent stream TTFTs (ms), for hedging

    def observe_ttft(self, ttft_ms: float) -> None:
        self.ttft.append(ttft_ms)
        self.observe(ttft_ms)

    def rate_limited(self, retry_after: float | None) -> None:
        self.cooldown_until = time.monotonic() + min(max(retry_after or 0.0, 5.0), 60.0)

    def cooling(self) -> bool:
        return time.monotonic() < self.cooldown_until

    def observe(self, ttft_ms: float) -> None:
        now = time.monotonic()
        w = math.exp(-(now - self.last) / TAU)
        self.last = now
        if ttft_ms > self.ewma_ttft:
            self.ewma_ttft = ttft_ms  # peak: snap up
        else:
            self.ewma_ttft = self.ewma_ttft * w + ttft_ms * (1 - w)

    def score(self) -> float:
        return self.ewma_ttft * (self.inflight + 1)


class Breaker:
    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self, name: str):
        self.name = name
        self.state = self.CLOSED
        self.window: deque = deque()  # (ts, ok)
        self.consecutive = 0
        self.opened_at = 0.0
        self.cooldown = 30.0
        self.trips = 0
        self.probes_inflight = 0
        self.probe_successes = 0
        self.probe_ts = 0.0
        self.last_failure = 0.0
        self.hard_disabled_until = 0.0  # credentials/billing failures

    def _trim(self, now):
        while self.window and now - self.window[0][0] > 30:
            self.window.popleft()

    def allow(self) -> bool:
        now = time.monotonic()
        if now < self.hard_disabled_until:
            return False
        if self.state == self.OPEN:
            if now - self.opened_at >= self.cooldown:
                self.state = self.HALF_OPEN
                self.probes_inflight = 0
                self.probe_successes = 0
            else:
                return False
        if self.state == self.HALF_OPEN:
            if self.probes_inflight >= 3 and now - self.probe_ts > 60:
                self.probes_inflight = 0  # probes that never reported back (defence in depth): free the slots
            if self.probes_inflight >= 3:
                return False
            self.probes_inflight += 1
            self.probe_ts = now
        return True

    def refuses(self) -> str | None:
        """Non-mutating: why allow() would say no right now ('hard' = credentials/billing, 'open')."""
        now = time.monotonic()
        if now < self.hard_disabled_until:
            return "hard"
        if self.state == self.OPEN and now - self.opened_at < self.cooldown:
            return "open"
        if self.state == self.HALF_OPEN and self.probes_inflight >= 3 and now - self.probe_ts <= 60:
            return "open"
        return None

    def release_probe(self):
        if self.state == self.HALF_OPEN and self.probes_inflight > 0:
            self.probes_inflight -= 1

    def success(self):
        now = time.monotonic()
        self.window.append((now, True))
        self._trim(now)
        self.consecutive = 0
        if self.state == self.HALF_OPEN:
            self.release_probe()
            self.probe_successes += 1
            if self.probe_successes >= 3:
                self.state = self.CLOSED
                self.cooldown = 30.0
                self.window.clear()

    def failure(self, hard: bool = False):
        now = time.monotonic()
        self.last_failure = now
        if hard:
            self.hard_disabled_until = now + 900  # renewed by the periodic re-probe
        self.window.append((now, False))
        self._trim(now)
        self.consecutive += 1
        if self.state == self.HALF_OPEN:
            self._open(now, double=True)
            return
        fails = sum(1 for _, ok in self.window if not ok)
        n = len(self.window)
        if self.consecutive >= 5 or (n >= 10 and fails / n >= 0.5):
            self._open(now)

    def _open(self, now, double=False):
        self.trips += 1
        if double or self.state == self.OPEN:
            self.cooldown = min(self.cooldown * 2, 120.0)
        self.state = self.OPEN
        self.opened_at = now

    def snapshot(self) -> dict:
        now = time.monotonic()
        self._trim(now)
        n = len(self.window)
        return {
            "state": "disabled" if now < self.hard_disabled_until else self.state,
            "error_rate_30s": round(sum(1 for _, ok in self.window if not ok) / n, 3) if n else 0.0,
            "calls_30s": n, "consecutive_failures": self.consecutive, "trips": self.trips,
            "cooldown_s": self.cooldown,
        }


class RetryBudget:
    def __init__(self):
        self.reqs: deque = deque()
        self.retries: deque = deque()

    def _trim(self, dq, now):
        while dq and now - dq[0] > 10:
            dq.popleft()

    def note_request(self):
        self.reqs.append(time.monotonic())

    def try_spend(self) -> bool:
        now = time.monotonic()
        self._trim(self.reqs, now)
        self._trim(self.retries, now)
        allowed = max(100, 0.2 * len(self.reqs))  # 10/s floor over a 10s window
        if len(self.retries) < allowed:
            self.retries.append(now)
            return True
        return False


class HedgeBudget:
    """Hedges may add at most HEDGE_MAX_PCT % extra upstream calls over a rolling 60 s window
    (floor: HEDGE_MIN_PER_MIN, so a quiet gateway can still hedge)."""

    def __init__(self):
        self.reqs: deque = deque()
        self.hedges: deque = deque()

    def _trim(self, now):
        for dq in (self.reqs, self.hedges):
            while dq and now - dq[0] > 60:
                dq.popleft()

    def note_request(self):
        self.reqs.append(time.monotonic())

    def try_spend(self) -> bool:
        now = time.monotonic()
        self._trim(now)
        if len(self.hedges) < max(settings.hedge_min_per_min, settings.hedge_max_pct / 100 * len(self.reqs)):
            self.hedges.append(now)
            return True
        return False


health: dict[Deployment, DeployHealth] = {}
breakers: dict[str, Breaker] = {p: Breaker(p) for p in catalog.ALL_PROVIDERS}
retry_budgets: dict[str, RetryBudget] = {p: RetryBudget() for p in catalog.ALL_PROVIDERS}
hedge_budget = HedgeBudget()
counters = {"hedge_fired": 0, "hedge_won": 0, "hedge_lost": 0, "hedge_failed": 0, "hedge_budget_denied": 0,
            "coalesced": 0, "output_topic_blocked": 0, "panic_dispatch": 0}


def h(dep: Deployment, model: Model) -> DeployHealth:
    x = health.get(dep)
    if x is None:
        x = health[dep] = DeployHealth(model.prior_ttft_ms)
    return x


def hedge_delay_s(dep: Deployment, model: Model) -> float:
    """When to fire the backup: about the primary's p95 TTFT, but at most 3x its median (so a
    heavy tail can't push hedging out of reach), clamped to [HEDGE_MIN_MS, HEDGE_MAX_MS].
    Until 8 samples exist, 2x the model's prior TTFT."""
    s = sorted(h(dep, model).ttft)
    if len(s) >= 8:
        base = min(s[min(len(s) - 1, int(0.95 * len(s)))], 3 * s[len(s) // 2])
    else:
        base = 2 * model.prior_ttft_ms
    return min(max(base, settings.hedge_min_ms), settings.hedge_max_ms) / 1000


def hedge_target(chain, idx: int, rejected: set, tried: set, chaos) -> tuple[Model, Deployment] | None:
    """Backup for chain[idx]: among the next few candidates on a *different* provider whose breaker
    is closed and not in a 429 cooldown, the one with the best Peak-EWMA score."""
    d0 = chain[idx][1]
    now = time.monotonic()
    best, seen = None, 0
    for m, d in chain[idx + 1:]:
        if d.provider == d0.provider or m.name in rejected or (m.name, d) in tried or d.provider in chaos:
            continue
        seen += 1
        if seen > 4:
            break
        b = breakers[d.provider]
        if b.state != Breaker.CLOSED or now < b.hard_disabled_until or not spend_cap.allowed(d.provider):
            continue
        x = h(d, m)
        if x.cooling():
            continue
        if best is None or x.score() < best[0]:
            best = (x.score(), m, d)
    return (best[1], best[2]) if best else None


# ---------------------------------------------------------------- Vertex spend cap
class SpendCap:
    """Hard USD cap on Google Cloud (Vertex) spend, persisted across restarts."""

    REDIS_KEY = "tomato:spend:vertex_usd"

    def __init__(self):
        row = db.one("SELECT usd FROM provider_spend WHERE provider='vertex_total'")
        self.usd = row["usd"] if row else 0.0
        self._dirty = 0
        self._r = None
        self._flush_lock = threading.Lock()  # flushes run in threads: never let an older total overwrite a newer one
        if settings.redis_url:  # durable across restarts/redeploys (ephemeral disks on PaaS)
            try:
                import redis
                self._r = redis.Redis.from_url(settings.redis_url, socket_timeout=2)
                self.usd = max(self.usd, float(self._r.get(self.REDIS_KEY) or 0))
            except Exception as e:
                print("spend cap: redis unavailable, using local store:", e)
                self._r = None

    def allowed(self, provider: str) -> bool:
        if provider not in ("vertex", "vertex-maas"):
            return True
        return self.usd < settings.vertex_spend_cap_usd

    def add(self, provider: str, usd: float):
        if provider not in ("vertex", "vertex-maas") or usd <= 0:
            return
        self.usd += usd
        self._dirty += 1
        if self._dirty >= 5 or self.usd >= settings.vertex_spend_cap_usd:
            self.flush()

    def _flush_redis(self, usd: float):
        with self._flush_lock:
            self._flush_redis_locked(usd)

    def _flush_redis_locked(self, usd: float):
        try:
            cur = float(self._r.get(self.REDIS_KEY) or 0)
            if usd > cur:
                self._r.set(self.REDIS_KEY, usd)
        except Exception:
            pass

    def flush(self, inline: bool = False):
        self._dirty = 0
        if self._r is not None:
            try:  # on the event loop: the blocking Redis round trips go to a thread (a slow Redis can't freeze requests)
                if inline:
                    raise RuntimeError
                asyncio.get_running_loop().run_in_executor(None, self._flush_redis, self.usd)
            except RuntimeError:  # no loop (scripts) or shutdown: do it inline
                self._flush_redis(self.usd)
        db.x("INSERT INTO provider_spend(provider,usd) VALUES('vertex_total',?) "
             "ON CONFLICT(provider) DO UPDATE SET usd=excluded.usd", (self.usd,))


spend_cap = SpendCap()


def available_providers() -> list[str]:
    out = []
    now = time.monotonic()
    for p in catalog.ALL_PROVIDERS:
        if not catalog.provider_configured(p):
            continue
        if breakers[p].hard_disabled_until > now:
            continue
        if not spend_cap.allowed(p):
            continue
        out.append(p)
    return out


# ---------------------------------------------------------------- candidate selection
def est_cost(model: Model, tokens_in: int, max_out: int) -> float:
    return model.price_in * tokens_in + model.price_out * max_out


def panic(chain, chaos=()) -> bool:
    """Every candidate's breaker refuses, and at least one only because it is open (not because its
    credentials failed): try the open ones anyway rather than return a guaranteed 503."""
    reasons = [breakers[d.provider].refuses() for _, d in chain if d.provider not in chaos]
    return bool(reasons) and all(reasons) and "open" in reasons


def candidates(requested: str, policy: str, tokens_in: int, max_out: int, needs_tools: bool,
               needs_schema: bool) -> tuple[list[tuple[Model, Deployment]], str]:
    """Ordered (model, deployment) failover chain. Returns (chain, resolved_policy)."""
    model = MODELS.get(requested)
    usable = set(available_providers())
    if model is not None:
        # explicit model: its own deployments first, then same-policy fallbacks of other models
        chain = [(model, d) for d in model.deployments if d.provider in usable]
        pool_policy = "best_quality" if model.quality >= 80 else "cheapest"
        rest = _policy_chain(pool_policy, tokens_in, max_out, needs_tools, needs_schema, usable, exclude=model.name)
        if model.vendor == "mock":
            rest = []
        return chain + rest, "explicit"
    pol = policy if policy in POLICY_POOLS else "cheapest"
    return _policy_chain(pol, tokens_in, max_out, needs_tools, needs_schema, usable), pol


def _policy_chain(policy, tokens_in, max_out, needs_tools, needs_schema, usable, exclude=None):
    models = [MODELS[n] for n in POLICY_POOLS[policy] if n != exclude]
    models = [m for m in models if (m.tools or not needs_tools) and (m.json_schema or not needs_schema)]
    if policy == "cheapest":
        models.sort(key=lambda m: est_cost(m, tokens_in, max_out))
    elif policy == "fastest":
        models.sort(key=lambda m: min((h(d, m).score() for d in m.deployments if d.provider in usable), default=1e12))
    elif policy == "best_quality":
        models.sort(key=lambda m: -m.quality)
    chain = []
    for m in models:
        deps = [d for d in m.deployments if d.provider in usable]
        deps.sort(key=lambda d: h(d, m).score())
        chain.extend((m, d) for d in deps)
    # deployments in a 429 cooldown go to the back of the chain (still usable as a last resort)
    chain.sort(key=lambda md: h(md[1], md[0]).cooling())
    # interleave so that a provider failure doesn't walk through every model of the same provider first
    return _diversify(chain)


def _diversify(chain):
    """Keep order but ensure the 2nd candidate is on a different provider than the 1st."""
    if len(chain) < 3:
        return chain
    first = chain[0]
    for i in range(1, len(chain)):
        if chain[i][1].provider != first[1].provider:
            if i != 1:
                chain.insert(1, chain.pop(i))
            break
    return chain


def full_jitter(attempt: int, base=0.1, cap=1.5) -> float:
    return random.uniform(0, min(cap, base * (2 ** attempt)))


def pick_ab(ab: dict | None, session: str | None) -> tuple[str | None, str | None]:
    """A/B routing: {"experiment": "x", "variants": {"a": {"model":..,"weight":50}, ...}} sticky by session."""
    if not ab or not ab.get("variants"):
        return None, None
    import hashlib
    key = session or str(random.random())
    bucket = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 100
    acc = 0
    for name, v in ab["variants"].items():
        acc += int(v.get("weight", 0))
        if bucket < acc:
            return f"{ab.get('experiment', 'ab')}:{name}", v.get("model")
    return None, None


def status() -> dict:
    out = {}
    for p in catalog.ALL_PROVIDERS:
        if not catalog.provider_configured(p):
            continue
        out[p] = breakers[p].snapshot()
        out[p]["deployments"] = {
            f"{d.upstream_model}": {"ewma_ttft_ms": round(x.ewma_ttft, 1), "inflight": x.inflight}
            for d, x in health.items() if d.provider == p
        }
    out["vertex_spend_usd"] = round(spend_cap.usd, 4)
    out["vertex_spend_cap_usd"] = settings.vertex_spend_cap_usd
    return out


async def probe_providers():
    """Startup probe: a 1-token request per real provider. Credentials or billing failures
    (401/402/403) hard-disable the provider, so it's left out of routing and /api/eval/providers."""
    from .providers import UpstreamError, complete
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    probes = {}
    for m in MODELS.values():
        for d in m.deployments:
            if d.provider != "mock" and d.provider not in probes and catalog.provider_configured(d.provider):
                probes[d.provider] = d

    async def one(p, d):
        try:
            await complete(p, d.upstream_model, body, set())
            breakers[p].hard_disabled_until = 0.0  # billing/creds fixed: re-admit
            return p, "ok"
        except UpstreamError as e:
            if e.kind == "provider_fatal":
                breakers[p].failure(hard=True)
            return p, f"{e.status} {e.message[:80]}"
        except Exception as e:
            return p, f"error {e}"

    res = await asyncio.gather(*(one(p, d) for p, d in probes.items()))
    for p, r in res:
        print(f"provider probe {p}: {r}")


async def reprobe_loop(interval_s: float = 300.0):
    """Re-probe every few minutes so a hard-disabled provider stays out until it truly
    recovers (no flapping back into /api/eval/providers when a fixed timer expires)."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            await probe_providers()
        except Exception as e:  # never let the loop die
            print(f"reprobe error: {e}")


async def sleep_backoff(attempt: int, retry_after: float | None):
    d = full_jitter(attempt)
    if retry_after:
        d = max(d, retry_after)
    await asyncio.sleep(d)
