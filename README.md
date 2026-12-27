# Tomato AI Platform: the LLM gateway 40 teams ship on

**Live:** https://tomato-ai-platform-n9dx.onrender.com (launch page with architecture, coverage and test results) ·
[admin console](https://tomato-ai-platform-n9dx.onrender.com/admin)

An OpenAI-compatible LLM gateway with routing, fallbacks, circuit breakers, budgets, a semantic
cache, guardrails, a prompt registry, evals, async tracing and a dashboard. A real refund agent
runs on top of it to prove it works.

![Gateway architecture](docs/architecture-gateway.svg)

Diagrams, data model, CPU latency and trade-offs: **[ARCHITECTURE.md](ARCHITECTURE.md)**. The trained cache
verifier (C3V) and the research audit: **[research/README.md](research/README.md)**; C3V v2 [model](https://huggingface.co/Gowtham25/tomato-c3v) and [dataset](https://huggingface.co/datasets/Gowtham25/tomato-cache-equivalence) on the Hugging Face Hub. Every weak spot we found, how we
traced it back and how it was fixed: **[docs/FINDINGS.md](docs/FINDINGS.md)**.

## Contents
- [Quick start](#quick-start) · [Test logins](#test-logins) · [Feature status](#feature-status) · [Required contract & test hooks](#required-contract--test-hooks) · [Results](#results-measured)
- [Design](#design-by-requirement) · [Novel efficiency work](#novel-efficiency-work) · [Walkthrough answers](#walkthrough-answers)
- [Deployment](#deployment-render) · [Limitations & next steps](#honest-limitations--next-steps) · [AI usage log](#ai-usage-log)

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # set VERTEX_SA_JSON or GOOGLE_APPLICATION_CREDENTIALS
uvicorn tomato.app:app --port 8080                     # gateway + control plane + admin UI
open http://localhost:8080/admin                       # open by default (ADMIN_AUTH=false)

python -m agent.refund_agent --demo                    # reference agent, through the gateway only
python -m agent.refund_agent "TMT-1002 was late, refund" --chaos vertex
pytest -q tests/test_core.py                           # 85 offline unit tests
python tests/e2e_live.py http://localhost:8080         # 37 live contract checks against real providers
uvicorn tomato.mock_upstream:app --port 9900 --workers 4 &   # then:
ENABLE_MOCK_PROVIDER=true ... python loadtest/load.py  # G2 load test (50 concurrent SSE streams)
```

The default topology is one process (`SERVICE_ROLE=all`). The same image can run the planes separately:
`SERVICE_ROLE=gateway`, `SERVICE_ROLE=control`, and `python -m tomato.trace_worker` with
`TRACE_QUEUE=redis`. With `LIMITER_BACKEND=redis`, limits and budgets move into one atomic Lua script,
so any number of gateway replicas share them.

## Test logins

No password is needed anywhere: the demo runs with `ADMIN_AUTH=false`.

| What | How |
|---|---|
| Admin console | https://tomato-ai-platform-n9dx.onrender.com/admin: open, no token |
| Your own team key | `curl -X POST https://tomato-ai-platform-n9dx.onrender.com/api/eval/team -H "Content-Type: application/json" -d '{"rpm":60,"budget_inr":100,"blocked_topics":["politics"]}'` → `{"api_key":"tmt_…"}` |
| Seeded demo teams | `support` (cheapest policy; `refund-agent` route on best_quality; blocks crypto investment advice and politics), `growth`, `search`, visible in the admin console. Keys are shown once, so mint your own as above or with "+key" on a team in the console. |
| Refund agent | Admin console → Agent tab (orders TMT-1001 … TMT-1005), or `POST /api/agent/run` |
| Locked mode | Set `ADMIN_AUTH=true` and `ADMIN_TOKEN=<secret>` to require a bearer token on the admin console, admin API and MCP |

## Feature status

| ID | Requirement | Status |
|---|---|---|
| M1 | Gateway: SSE + tools across ≥ 2 providers, per-team keys | ✅ live |
| M2 | Policies, fallback on 429/5xx/timeout, retries, breaker, chaos header | ✅ live |
| M3 | Token and INR budgets, per-key RPM, clear 429s | ✅ live |
| M4 | Semantic cache, threshold + TTL, per-team isolation, hit rate | ✅ live, with the C3V verifier |
| M5 | PII redaction, blocked topics, JSON schema + one repair | ✅ live, incl. Hindi and obfuscated input |
| M6 | Versioned prompts, datasets, v1 vs v2 × 2 models, zero-deploy promotion | ✅ live |
| M7 | Trace per request; dashboard p50/p95, error rate, spend by team | ✅ live |
| M8 | Refund agent with tools on a mock DB, through the gateway | ✅ live |
| G1 | Admin UI | ✅ live |
| G2 | 50 concurrent streams, overhead p95 < 50 ms | ✅ 4.0 ms (Linux) |
| G3 | Shadow traffic + comparison report | ✅ live |
| Bonus | MCP server · A/B routing · Hindi PII | ✅ all three |
| Extra | Hedged streams · single-flight for identical requests · output topic guard | ✅ live, each with a live check |
| Latency | Upstream connections reused (−66 ms TTFT per stream on Render, −370 ms with the gateway in India), network verify skipped when it can't change the answer, embeddings memoised, settle/flush/token refresh/trace redaction off the request path, 2× less CPU on long guarded streams; every change verified to alter no decision | ✅ [FINDINGS.md, Part D](docs/FINDINGS.md#part-d-latency-where-the-time-goes-and-what-we-cut-without-a-trade-off) |
| Hardening | Weak-spot audit: 23 confirmed findings (budget limiter, breaker probes, guardrail bypasses, PII formats, …), each traced to its root cause and fixed with a regression test | ✅ [docs/FINDINGS.md](docs/FINDINGS.md) |
| Arch | Multiple services | 🟡 split roles and trace worker built; the demo runs one container + Redis |
| Providers | ≥ 2 real providers | 🟡 Vertex Gemini + Vertex MaaS (Google, OpenAI, xAI models); native xAI and AI Studio adapters wait on credits |

Verified on the live URL: 37/37 contract checks; 85/85 unit tests in CI on every push.

## Required contract & test hooks

| Hook | Behaviour |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible: `stream: true` (SSE, `stream_options.include_usage`), `tools` / `tool_choice`, streamed tool-call deltas, `response_format` (json_schema). Bearer key. |
| `GET /v1/models` | OpenAI-shaped model list: `auto` plus every model with at least one live provider. |
| `X-Tomato-Chaos: fail-provider=<name>` | Before any socket opens, the gateway raises a synthetic retryable 503 for that provider, so the real failover chain runs. Chaos failures **never** touch the shared circuit breaker, and chaos requests skip the semantic cache, so failover really runs. Extension: `slow-provider=<name>:<ms>` delays that provider's first byte (a brownout), which is what hedged streams are for. |
| `POST /api/eval/team` `{rpm, budget_inr, blocked_topics}` | Creates a team plus one key and returns `{"api_key"}` (and `team_id`). Requires `ENABLE_EVAL_HOOKS=true`. |
| `GET /api/eval/providers` | `{"providers": [...]}`: configured providers that passed the startup probe (exactly what the chaos header accepts). |
| `"model": "auto"` (or any unknown name) | Routed by the team's policy: `cheapest`, `fastest` or `best_quality`, optionally per route (`X-Tomato-Route`). |

Extra headers: `X-Tomato-Prompt: slug[:alias|version]`, `X-Tomato-Prompt-Vars` (JSON), `X-Tomato-Route`,
`X-Tomato-Route-Policy`, `X-Tomato-Trace-Id` (parent, which links an agent's calls into one tree),
`X-Tomato-Session-Id` (A/B stickiness), `X-Tomato-Hedge: off` and `Cache-Control: no-cache`. Responses carry `X-Tomato-Provider`,
`X-Tomato-Model`, `X-Tomato-Cache` (+ `X-Tomato-Cache-Layer`, incl. `coalesced`), `X-Tomato-Fallback`, `X-Tomato-Hedge` (streams: `won` / `lost` / `failed`),
`X-Tomato-Guardrail`, `X-Tomato-Cost-Micro-INR`, `X-Tomato-Overhead-Ms` and `X-Tomato-Trace-Id`.

Errors are OpenAI-shaped: `401 invalid_api_key`, `429 rate_limit_exceeded` (with `Retry-After`),
`429 budget_exceeded` / `token_budget_exceeded`, `400 blocked_topic`, `503 upstream_unavailable`.

## Results (measured)

**Live contract suite** (`tests/e2e_live.py`, real Vertex providers, run against the public Render deployment): **37/37 pass**. It covers the provider hook, `GET /v1/models`,
non-stream and stream, tool calls (stream and non-stream, via the OpenAI SDK), chaos on every provider × stream
mode, chaos on an explicit model's provider, RPM 429, budget 429, semantic blocked topics, PII absent from traces,
L1 exact hit, L2 semantic hit (MRL-verified), cross-team isolation, *no wrong answer* (Kerala ≠ Karnataka),
JSON-schema output, a hedged stream under a brownout, single-flight, the output topic guard, and the audit regressions
(topic gate on system/tool turns, a forbidding system prompt still allowed, malformed bodies → 400, the budget clamp).

**Tail latency, duplicate traffic, output safety** (live on Render, client-side, 5 runs each, streaming to `gemini-3.1-flash-lite`):

| | first token, median (range) | served by |
|---|---|---|
| normal | 1.10 s (0.94–1.36) | vertex, no hedge fired |
| Vertex slowed 5 s (`slow-provider=vertex:5000`), hedging **on** | **1.98 s** (1.92–2.87) | vertex-maas: the hedge won 5/5 |
| same brownout, hedging off (`X-Tomato-Hedge: off`) | 6.25 s (6.03–7.37) | vertex |

Five identical concurrent requests make **one** upstream call; the other four come back as hits
(`X-Tomato-Cache-Layer: coalesced`, ₹0). With `cricket` blocked, *"Which outdoor team sport did England invent…"*
passes the input gate, but the reply is withheld (`finish_reason: content_filter`); streamed, the client receives
"England invented the sport of" and then `content_filter`: the blocked word never leaves the gateway.

**Load test (G2)**: 50 concurrent SSE streams, 500 requests, deterministic mock upstream (150 ms TTFT, 20 chunks),
with every guardrail, limit and cache lookup active and unique prompts so the cache can't short-circuit:

| | value |
|---|---|
| | Linux (Ubuntu 24.04, 8 vCPU, uvloop) | Windows laptop |
|---|---|---|
| success | 500 / 500 streams, 0 errors, **118 req/s** | 500 / 500, ~44 req/s |
| **gateway overhead (server-side, provider time excluded)** | **p50 0.84 ms · p95 4.0 ms · p99 11.6 ms** | p50 23.6 · p95 48.1 · p99 63.5 ms |

Overhead per request = client TTFT − upstream TTFT − time spent on failed attempts, recorded in every trace.
The Linux run is the reference number. The laptop run shared the machine with the generator and mock workers and
had no uvloop, so it was pessimistic. Reproduce with `loadtest/load.py`. Research, audit fixes and the C3V model: [research/README.md](research/README.md).

**Eval run (M6)**: `refund-intent` prompt v1 vs v2 × `gemini-3.1-flash-lite` vs `gpt-oss-120b`, 16 labelled items, exact match:

| variant | accuracy | p50 | p95 | ₹ / 1k requests |
|---|---|---|---|---|
| v1 · gemini-3.1-flash-lite | 100% | 1328 ms | 1799 ms | ₹1.03 |
| v2 · gemini-3.1-flash-lite | 100% | 1072 ms | 1459 ms | ₹2.83 |
| v1 · gpt-oss-120b | 100% | 941 ms | 1197 ms | ₹4.95 |
| v2 · gpt-oss-120b | 93.8% | 799 ms | 911 ms | ₹5.52 |

The paired-bootstrap 95% CI on the v2−v1 difference contains 0 for both models, so v2's longer prompt buys nothing
and costs 2.7× more on flash-lite. The runner recommends `v1 · gemini-3.1-flash-lite`. (gpt-oss is a reasoning
model, and its hidden reasoning tokens show up in the ₹ figures.)

**Reference agent (M8)**: three demo conversations go through lookup → policy → refund / escalate / decline, with
4 tools, streaming, the registry prompt (v2, production alias) and per-route policy. Every LLM call is traced under
one conversation id, and it also works under `--chaos vertex`.

## Design, by requirement

**M1 Gateway**: FastAPI + httpx (async, pooled keep-alive). One canonical (OpenAI) request shape. Provider adapters
whitelist fields, force `stream_options.include_usage`, normalise streamed tool-call deltas (they add a missing `index`/`id`),
rewrite `model` to the public name, and replay complete responses as SSE when needed (cache hits, buffered
JSON-schema replies). **Gemini 3 thought signatures:** Gemini 3 rejects multi-turn tool calls unless each functionCall
echoes back its `thought_signature`, and stock OpenAI clients drop that vendor field. The gateway stores signatures
by `tool_call.id` (bounded LRU) and re-injects them upstream, so unmodified OpenAI-SDK agents just work.

**M2 Routing & resilience** (`tomato/router.py`)
- Policies: `cheapest` sorts by estimated blended cost (prompt tokens × in-price + expected output × out-price, not
  input price alone). `fastest` uses Peak-EWMA TTFT × (in-flight + 1). `best_quality` uses quality priors that eval runs
  can update. A diversity rule makes sure the second candidate is on a *different provider* than the first.
- The same model is deployed on several providers (Gemini on Vertex *and* AI Studio), so failover can keep the model.
- Retries: 1 retry on the same deployment with **full jitter** (100 ms base, 1.5 s cap). `Retry-After` > 2 s goes straight
  to failover. A per-provider **retry budget** (≤ 20% of traffic) prevents retry storms. Error classes: 429/5xx/timeouts
  are retried, then failed over. 401/402/403 hard-disable the provider; a background re-probe every 5 minutes re-admits it only once a real call succeeds (no flapping). 404 (model not on that provider)
  fails over with no breaker penalty. Other 4xx fail fast.
- **Streaming failover**: HTTP 200 is only committed once the upstream yields its first real chunk, so any pre-first-byte
  failure (including chaos) fails over invisibly. A mid-stream failure emits a terminal SSE error frame and bills the
  tokens already streamed.
- **Hedged streams**: each deployment keeps its last 64 stream TTFTs. If the primary has no first token by about
  its own p95 (at most 3× its median, clamped to 0.8–4 s; 2× the model's prior until 8 samples exist), one backup on a
  *different provider* (breaker closed, no 429 cooldown, best Peak-EWMA among the next few candidates) races it. The
  first token wins. The loser is cancelled and its connection freed; the team is billed only for the winner, and the
  loser's estimated input cost still counts against the Vertex spend cap. A hedge budget caps extra calls at 10% of
  streams (floor 6 a minute). Brownouts return slow 200s and never trip a breaker, so this is what bounds them.
  Non-stream calls are not hedged (a second full generation costs too much); they get the 25 s per-attempt cap.
- **Reasoning-effort governor**: thinking models (Gemini 3.x Flash/Pro, Gemini 2.5 Flash, gpt-oss) default to
  `reasoning_effort=low` unless the caller sets it (`DEFAULT_REASONING_EFFORT`). Measured on the agent's tool-calling
  turns: gemini-3.8-flash went from 3.5 s average (up to 7.8 s, TTFT 3.4 s) to ~1.9 s per call, still choosing the right tool.
  The gateway's own overhead on those calls is 1–3 ms.
- Startup probe: a 1-token call per provider. Billing or credential failures drop the provider from routing *and* from
  `/api/eval/providers`. (Our AI Studio key returns 402 "credits depleted", so it is auto-excluded.)

**M3 Budgets & limits** (`tomato/limits.py`): money is integer **micro-INR**, so there's no float drift. One atomic admission
step refills the key's **token bucket** (RPM), sweeps expired reservations, checks `spent + reserved + estimate ≤ budget`
for both ₹ and tokens, then **reserves**. Settlement replaces the reservation with the exact cost computed from the
**provider's own `usage`** (prompt and completion tokens, with a cached-token discount). The Redis backend is a single
`EVALSHA` Lua script using the Redis server's `TIME`. Settlement is idempotent, so a late settle can't double-refund
(tested with fakeredis). The estimate uses `min(max_tokens, 512)` + 10%, so one big `max_tokens` can't lock 10× the
real cost. Separately, a **hard USD cap on Google Cloud spend** (`VERTEX_SPEND_CAP_USD`, default $70) is persisted in
Redis, so it survives PaaS restarts. Once it's reached, Vertex is removed from routing.

**M4 Semantic cache** (`tomato/cache.py`): see [How the cache avoids wrong answers](#3-how-do-you-stop-the-cache-from-serving-a-wrong-answer).
Hit-rate metrics per team (`/api/cache/stats`, `/metrics`, dashboard): lookups, L1 and L2 hits, slot-guard blocks,
verify rejects. Each team's similarity threshold and TTL are configurable in the admin UI.
**Single-flight**: a request identical to one still upstream (same namespace and normalised last turn, exactly what
an L1 hit would match a moment later) waits for that answer instead of paying again; it comes back as a hit
(`X-Tomato-Cache-Layer: coalesced`, ₹0). If the first copy fails, the waiters dispatch on their own. Streams are
not coalesced, because a follower would wait for the whole answer instead of its first token.

**M5 Guardrails** (`tomato/guardrails.py`): **reversible** PII tokenisation. Phone (+91/0 prefixes, grouped),
email, **Aadhaar validated by the Verhoeff checksum** (so order IDs aren't false positives), and PAN with the
holder-type 4th character check. **Devanagari digits are normalised** first (Hindi text bonus). The provider and the
trace store only ever see `<PHONE_1>`-style placeholders. The gateway puts the real values back into the response for
the caller, including streamed content and tool-call arguments (a split-safe stream restorer). The agent therefore gets
real values in tool calls while the LLM never sees them. **Blocked topics** use a keyword pass plus a static-embedding
cosine (sentence-level, calibrated threshold 0.42: on-topic 0.46–0.55, off-topic ≈ −0.05). It costs microseconds,
with no LLM judge on the hot path. **JSON schema**: validated against `jsonschema` Draft 2020-12, with **exactly one
repair retry** that feeds the exact violation paths back. Token usage from both turns is billed. A streamed
json_schema request is buffered, validated, then replayed as SSE. **Output topic guard**: replies are checked
against the team's blocked topics too, so a question that slips past the input gate can't get the topic out. A
non-stream reply is withheld (`finish_reason: content_filter`, `X-Tomato-Guardrail: output_blocked_topic`). A stream
is checked before each chunk is sent: keywords on every chunk (~0.1 ms), static cosine on each finished sentence
(threshold 0.45: on-topic replies score 0.49–0.66, ordinary ones ≤ 0.21; ~0.3 ms). On a hit the stream ends with
`content_filter`, so a blocked word never reaches the client; a purely semantic match can let the start of one
sentence through. The withheld text stays in the (redacted) trace for audit.

**M6 Prompt registry & evals** (`tomato/prompts.py`, `tomato/evals.py`): immutable versions with `{{variables}}`,
plus mutable aliases (`production`, `staging`, …). **Promotion is a single alias update plus cache invalidation, with
no deploy.** The cache namespace includes `slug@version`, so v1 answers are never served under v2. The eval runner
runs a background job that calls *through the gateway* (no-cache, tagged traces), so latency, tokens and ₹ match
production. It reports accuracy, p50/p95 and ₹/1k per variant, plus a paired-bootstrap CI.

**M7 Observability** (`tomato/traces.py`, `/api/dashboard`, admin UI): one trace per request with route, policy,
requested and served model, provider, tokens, ₹, latency, TTFT, upstream ms, **gateway overhead ms**, cache layer,
fallback, every attempt (status, error, chaos flag), guardrail flags, and the redacted request and response. The
emit path is a non-blocking `put_nowait` into a bounded queue, which **never blocks a request** (overflow is dropped
and counted in `traces_dropped_total`). The dashboard shows requests, p50/p95, error rate, overhead p95, spend,
cache hit rate, fallback rate, per-minute series, **spend by team**, and breaker state per provider.

**M8 Reference agent** (`agent/refund_agent.py`): unmodified `AsyncOpenAI` client pointed at the gateway. It has
4 tools (`lookup_order`, `check_refund_policy`, `process_refund`, `escalate_ticket`) over a seeded SQLite orders DB
(Indian customers, phone and email PII). The server re-validates refund amounts and never trusts the model. You
can also run it from the admin UI, where the transcript and its traces appear side by side.

**G1** Admin UI (`/admin`): teams, keys, budgets, policies (including per-route JSON), blocked topics, cache
threshold and TTL, prompt diff and one-click promotion, eval runs, trace explorer (filter by conversation), agent
playground with a chaos selector, shadow and A/B reports.
**G2** Load test with the numbers above. **G3** Shadow traffic: a per-team `shadow_model` + `shadow_pct` mirrors redacted
requests after the primary response, off-budget. The report covers agreement rate, output similarity, latency and
projected ₹ savings.
**Bonus**: **MCP server** at `POST /mcp` (JSON-RPC, stateless, Bearer admin token). Tools: `top_teams_by_spend`
(*"which team spent the most yesterday?"*), `team_spend`, `provider_reliability`, `slowest_routes`, `eval_run_summary`.
**A/B routing** with deterministic sticky hashing on `X-Tomato-Session-Id`, and online per-variant p95, ₹/request and
errors (`/api/experiments`). **Hindi PII**: Devanagari digit normalisation plus Unicode-aware word boundaries.

## Novel efficiency work

**C3V, a trained cache verifier (new).** A 70k-parameter MLP (279 KB, ~0.3 ms on CPU) over the static
embeddings the hot path already computes, plus *residual token alignment*. v2 was trained on 21,900
Gemini-judged answer-equivalence pairs (11,705 of them targeted edge cases from an error analysis of v1) and
136k public pairs, and calibrated with Learn-Then-Test. On held-out near-duplicates that pass the slot signature,
the embedding rule alone (gemini-embedding ≥ 0.92) serves 736 wrong answers; with the C3V veto, **52: 14× fewer**.
Against v1 that's 58% fewer wrong answers and 1.9× the true hits. Full method, results, what got worse and the
honest negative result (no certified local accept at ε ≤ 5%): [research/README.md](research/README.md);
[model](https://huggingface.co/Gowtham25/tomato-c3v) and [dataset](https://huggingface.co/datasets/Gowtham25/tomato-cache-equivalence) on the Hugging Face Hub.

1. **Static embeddings on the hot path (N1).** The research baseline puts a 33M-parameter ONNX transformer (bge-small,
   ~4–6 ms on CPU) on every request. It predicted that this saturates the CPU first at 10× traffic. We use
   **model2vec `potion-base-8M`**, a distilled static embedding table (tokenise → look up → mean-pool), at ~0.1 ms on CPU
   with no ONNX, GPU or network. It drives both the blocked-topic gate and the first-stage cache search.
2. **Lazy two-tier cascade (N2).** The expensive, accurate embedding (Vertex `gemini-embedding-001`) is computed **only
   when the static tier has already found a near-candidate** (cosine ≥ 0.80). Query and candidate are then embedded in
   one batched call, and the candidate's vector is memoised. Cache *writes* and most *misses* never pay for a network
   embedding, which removed a Vertex call per request seen in the first load test.
3. **Matryoshka funnel (N3).** `gemini-embedding-001` is MRL-trained, so we request 768 dims (not 3072) at no quality
   loss for STS. Potion's dims come from PCA and are variance-ordered, so a **64-dim prefix** acts as a coarse filter
   for large namespaces (> 2048 entries), with the top 32 rescored at full width.
4. **Context-anchored namespaces (N4).** The namespace key is `sha256(team, prompt version, route, response_format,
   whole conversation except the last user turn)`. Multi-turn and cross-team collisions are impossible by construction,
   not by threshold.
5. **Slot-signature partitioning (N5).** Numbers, IDs, negations and polarity verbs become an exact-match partition
   key. "refund TMT-1002" can't even be compared with "refund TMT-1003". Number mismatches are the dominant real-world
   false-hit mode.
6. **Gateway-side thought-signature store**, which keeps Gemini 3 tool calling OpenAI-compatible.
7. **Reversible PII tokenisation**, which gives privacy without breaking agents that need the real values in tool arguments.

Designed but not yet built (written up in the design notes): conformal per-team cache thresholds driven by async
LLM-judge audits (P(wrong hit) ≤ ε), a learned `auto` router trained on eval and shadow labels, a local last-resort model (Qwen3-0.6B via llama.cpp) for "all breakers open", and replica budget leasing.

## Walkthrough answers

### 1. Where does the hot path end?
It starts at request ingress and **ends when the last SSE byte (`[DONE]`) or the JSON body is written**. In between,
everything is in-process (auth cache, regex PII, static embedding, cache index, router state) except the upstream call
and, with the Redis backend, one Lua round trip. Budget settlement, trace persistence, cache writes, shadow calls,
evals and dashboards all run after or beside the request and can't add latency to it. If the trace store is down,
requests keep flowing and traces are dropped and counted.

### 2. How does the circuit breaker open and close?
Each provider has a breaker. **CLOSED**: a 30 s sliding window of retryable outcomes (429, 5xx, timeouts, transport
errors; client 4xx ignored). It **opens** at ≥ 50% failures with ≥ 10 calls, or after 5 consecutive failures.
**OPEN**: the router skips the provider instantly. Cooldown is 30 s, doubling up to 120 s on repeated trips.
**HALF_OPEN**: once the cooldown expires, at most **3 concurrent probe requests** are let through. 3 successes close it
(the window resets and Peak-EWMA eases traffic back). Any probe failure re-opens it with a doubled cooldown.
401/402/403 **hard-disable** the provider until the 5-minute re-probe succeeds. Chaos-header failures are tagged and **never** change breaker
state, so a grader's single-request chaos can't take a provider out for everyone. If every candidate is open, the
request still gets a 503 with full attempt details in the trace (panic routing is on the roadmap).

### 3. How do you stop the cache from serving a wrong answer?
Defence in depth, and precision over hit rate. Every gate must pass:
(0) **eligibility**: no tools, temperature ≤ 0.5, no PII in the request (personalised), n = 1, and `no-cache` honoured;
(1) a **context-anchored namespace**: team, prompt version, route and full prior conversation must match exactly;
(2) **L1 exact** match on the normalised text;
(3) a **slot signature** that must match exactly: numbers, amounts, IDs, negation, polarity verbs;
(4) **static-embedding similarity ≥ 0.80** just to become a candidate;
(5) **MRL Gemini-embedding verification ≥ team threshold (0.92)**, or 0.97 static-only if tier 2 is down.
TTL is fixed at write time (no sliding refresh), so stale policy answers expire. Tested live: *"capital of Kerala"* never
gets the cached *"capital of Karnataka"* answer, and a rephrased Karnataka question does hit.

### 4. What breaks first at 10× traffic?
In this implementation, **the single Python process's event loop and the in-memory state**, before the providers.
At 50 streams we measured a server-side overhead p95 of 48 ms, so at 500 streams one process would blow the budget.
The fix is horizontal: run N gateway replicas behind a load balancer with `LIMITER_BACKEND=redis` (the atomic Lua
script already exists and is tested), move the cache index to Qdrant or Redis vector sets, and move traces to Redis
Streams plus the standalone worker and ClickHouse. Embedding is **not** the bottleneck here, because the static model
costs ~0.1 ms. Next come **provider quotas** (TPM/RPM per key and region): pool keys and regions per provider, keep
stable prompt prefixes to earn provider prompt-cache discounts, and let `cheapest` spread load. Then comes **Redis
memory** if the trace backlog and the limiter share an instance: separate them and cap streams with `MAXLEN`.

## Deployment (Render)

`render.yaml` is a Blueprint: a Docker web service plus a free Key Value instance. The static embedding model is baked
into the image. Secrets: `VERTEX_SA_JSON` (the full service-account JSON), optional `GEMINI_API_KEY` and `XAI_API_KEY`, and a
generated `ADMIN_TOKEN`. `ADMIN_AUTH=false` (demo default) leaves the admin console, admin API and MCP open; set it to
`true` to require `ADMIN_TOKEN`. CI (`.github/workflows/ci.yml`) runs the unit tests on every push. Set `plan: starter` during grading to avoid free-tier cold starts.

## Honest limitations & next steps
- **Language**: the research doc recommended Go for the data plane. We built in Python (FastAPI) to ship every
  requirement in one day. The hot-path design (in-process state, one Lua round trip, no blocking I/O) carries straight
  over to Go when needed.
- **Provider diversity**: all live traffic goes through Google Cloud: Vertex Gemini, plus Vertex Model-as-a-Service
  for OpenAI's gpt-oss-120b, Gemma 4 and xAI's Grok 4.20. The native xAI adapter (`grok-4.20` with Vertex as its
  second deployment, `grok-4.1-fast`) and the AI Studio adapter are built and probed, and are excluded only because
  those accounts currently have no credits; they re-enter routing automatically once billing works. These are separate endpoint pools, quotas and model vendors, but one cloud
  account. The adapter layer is provider-agnostic. Adding Groq, OpenAI or Anthropic is a catalog entry, plus a format
  converter for Anthropic.
- Single-replica defaults (in-memory limiter and cache, SQLite trace store). The Redis limiter, Redis Streams trace
  worker and Postgres-compatible schema are in place for scale-out. Prices in `catalog.py` are list-price estimates;
  verify them before real billing.

## AI usage log

| Where | AI used | How |
|---|---|---|
| Building the platform | Claude Code (Claude Opus) as pair programmer | Code and tests written with Claude, reviewed and run locally and live. Every number in this README comes from a test or benchmark that was run. |
| Research audit | 4 parallel Claude research agents (read-only) | Audited compatibility, resilience, cache/PII and model design; 19 findings verified against the code, then fixed with tests ([research/README.md](research/README.md)) |
| C3V training data | Gemini 3.5 Flash (seed queries, paraphrases, hard negatives, edge-case variants, judge passes), Gemini 3.1 Flash-Lite (answers, second judge) | 21,900 labelled pairs (10,195 general, 11,705 targeted edge cases); only pairs where both judges agree are kept. The model itself is trained from scratch, CPU only. |
| Runtime | Vertex Gemini 3.x, gpt-oss-120b, Gemma 4, Grok 4.20 (via Vertex MaaS); gemini-embedding-001 | The LLMs that teams' traffic is routed to; the embedding verifies cache hits and non-Latin blocked topics |
| Diagrams | Claude (Design canvas) | Generated from one layout spec, `docs/diagrams/gen_diagrams.py` |

No secrets are in the repo or its history: `.env`, the service-account JSON and `data/` are gitignored, and every commit is scanned for key patterns first.
