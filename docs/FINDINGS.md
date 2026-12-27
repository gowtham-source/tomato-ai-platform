# Findings log: what broke, how we traced it, how we fixed it

Every entry follows the same path, from the first hint back to the root cause:
**hint** (what we saw) → **backtrack** (how we followed it to the cause) → **fix** → **proof** (the test or
measurement that now guards it).

Three sources of findings:
- **Part A:** building the previous feature commit (`2da0f8d`: hedged streams, single-flight, output topic guard).
- **Part B:** a weak-spot audit of the whole gateway, run at `dd62e0a`.
  - An independent agent read every hot-path file and wrote an offline repro script for each suspicion. A few were confirmed live on Render, with throwaway teams and fewer than 40 requests.
  - 23 findings were confirmed. Each one was re-run against the fixed code.
- **Part C:** error analysis of the C3V cache verifier on held-out data, which drove a new edge-case dataset and a retrain.

Tests: 79 offline unit tests (was 40), 37 live contract checks (was 33), all passing locally.

---

## Part A: findings while building hedging, single-flight and the output guard (`2da0f8d`)

| # | Hint | Backtrack | Fix | Proof |
|---|---|---|---|---|
| A1 | Live run of the streamed output guard: the client received "England invented the outdoor team sport of **cricket**" *before* the `content_filter` cut. | The guard checked each completed sentence. A sentence is only complete after its blocked word has already been sent. | Keyword check on **every chunk**, against the unsent sentence buffer, before the chunk goes out. Semantic check per sentence. | The live re-test sent only "England invented the outdoor team sport of". Unit test `test_output_topic_guard_cuts_a_stream[cricket]`. |
| A2 | `hedge_budget_denied` rose to 2–3 during demo bursts, and some brownout streams were not hedged. | The budget floor was 3 hedges per minute, which one burst of 5 streams used up. | Floor made configurable (`HEDGE_MIN_PER_MIN`, default 6). The cap stays at 10% of streams. | `test_hedge_budget_caps_extra_calls` (floor set to 3) still caps extra calls. |
| A3 | `overhead_ms` came out at 0 on hedged requests. | The overhead formula subtracts failed attempts' `ms`. The hedged-out primary's wait was recorded as `ms` *and* was already inside the upstream TTFT, so it was subtracted twice. | Hedged-out and cancelled attempts record `waited_ms`, which is not subtracted. | Traces of hedged requests show realistic overheads (2–4 ms). |
| A4 | A cancelled hedge loser could keep its upstream connection open. | `providers.stream` waited for the first event without cleanup on cancellation. | `except BaseException: await resp.aclose()` around the first-event wait. | Superseded by B13 below: the audit found a second path. |

---

## Part B: weak-spot audit, 23 confirmed findings

Severity reflects the impact on a production gateway. "LIVE" means the auditor also reproduced it on Render.

### B1. Critical: a negative `max_tokens` corrupted (or froze) the Redis budget limiter (LIVE)
- **Hint:** on a throwaway team, three requests with `max_tokens: -6000` (each rejected by Vertex, so nothing billed) *raised* the reported remaining budget from ₹1.998 to ₹2.851.
- **Backtrack:**
  - The negative value flowed into `estimate_micro_inr`, which produced a negative reservation.
  - The Lua scripts parse reservations with `string.match(m, '(%d+):(%d+)')`, which cannot match a minus sign.
  - Admission added the negative amount, and settlement subtracted its magnitude, so `reserved` drifted down for good: free budget.
  - With a negative *token* estimate, `string.match` returned nil and the arithmetic errored. The TTL sweep then tripped over the same orphaned entry, so **every later request for that team returned 500**.
- **Fix, three layers:**
  1. `max_tokens` and `max_completion_tokens` must be integers ≥ 1 (400 otherwise).
  2. Estimates are clamped to ≥ 0 in Python and in Lua.
  3. The Lua parse accepts `-?%d+` and treats nil as 0, so one bad entry can never freeze a team.
- **Proof:** `test_malformed_bodies_are_400_without_upstream_or_reservation[patch3]`, `test_negative_estimates_never_reach_the_limiter`.

### B2. High: a HALF_OPEN breaker probe leaked when a stream client disconnected, removing a recovering provider from routing for good
- **Hint:** in the repro, `probes_inflight` rose 1→2→3 over three disconnected streams. After that, `allow()` stayed False forever.
- **Backtrack:**
  - A stream takes a probe slot via `br.allow()` and releases it only in `br.success()` or `br.failure()` inside `body_iter`.
  - A client disconnect raises `CancelledError`, so neither runs.
  - HALF_OPEN has no timer, so nothing ever frees the slot.
- **Fix:**
  - `body_iter` tracks whether it reported success or failure. If not, its `finally` block returns the probe.
  - Defence in depth: probe slots older than 60 s are freed.
  - The same repro showed that the **panic mode** described in `router.py`'s docstring did not exist (all breakers open meant a guaranteed 503). It is now implemented: if every candidate's breaker is open (and not disabled for credentials), they are tried anyway. Counter: `panic_dispatch`.
- **Proof:** `test_halfopen_probe_released_when_client_leaves`, `test_panic_mode_tries_open_breakers`.

### B3. High: plausible but malformed bodies returned HTTP 500, and some stranded reservations (LIVE)
- **Hint:** `temperature: "0.7"`, `n: "2"`, `model: [..]`, `stream_options: true`, `response_format: "json_object"` and string `tool_calls` each returned 500.
  - An invalid JSON schema (`{"type": "obj"}`) failed **after one upstream call had been billed**.
- **Backtrack:** the hot path compared and indexed these fields directly (`t > 0.5`, `.get()` on a str), and the catch-all handler turned the exceptions into 500s. The cache-eligibility TypeError happened after admission, so the reservation was held until its 300 s TTL.
- **Fix:** `validate_body()` type-checks every field the gateway reads and returns an OpenAI-style 400 before admission. It also compiles the JSON schema up front with `check_schema`.
- **Proof:** 10 parametrised cases in `test_malformed_bodies_are_400_...` assert a 400, no upstream call and no live reservation. Live check "malformed bodies are 400, not 500".

### B4. High: a hard team budget could be overspent 28×
- **Hint:** ₹1 budget, 10 concurrent requests with `max_tokens: 8000, n: 2`: **₹27.72 spent**.
- **Backtrack:**
  - Admission reserved `min(max_tokens, 512)` output tokens and ignored `n`.
  - Settlement wrote the real cost with no ceiling.
  - Every concurrent request passed admission against a small reservation.
- **Fix:**
  1. The reservation counts `n` and reserves an explicit `max_tokens` up to 2048.
  2. A big `max_tokens` that doesn't fit is admitted at the default reservation instead of being refused, because it is a ceiling, not a need.
  3. **Budget clamp.** When a team is near exhaustion (fewer than 4 worst-case requests left), the request atomically *extends* its reservation to its worst case, as far as the budget allows (`limiter.extend`, a new Lua script). `max_tokens` is then lowered to what was granted, never below the output already reserved. Teams with plenty of budget keep cheap expected-cost reservations, so concurrency isn't throttled by worst cases that never happen.
- **Proof:** `test_budget_never_overshoots_under_concurrency`: same scenario, with a provider that honours `max_tokens` as real ones do, spends **₹0.91 of ₹1**. Live: a `max_tokens: 8000` request on a ₹0.3 team was served with `max_tokens` clamped to 1180 (trace `budget_clamp_max_tokens`).

### B5. High: the input topic gate was bypassed through system, developer or tool messages and older turns (LIVE)
- **Hint:** with `blocked_topics=["crypto"]`, the user-turn request was blocked, but the same text in a **system** message returned 200 with a real BTC/ETH recommendation.
- **Backtrack:** the gate built its input from `role == "user"` only, and only the last 3 turns.
- **Fix:**
  - `topic_texts()` scans everything that reaches the model, newest first, bounded to 8,000 characters: user and tool turns as they are; system, developer and assistant turns plus tool-call arguments.
  - **Sentences that forbid** something ("Never discuss crypto.") are dropped from system, developer and assistant turns, so an app's own guard instruction doesn't block the app.
  - The semantic pass is now one batched embedding call instead of one call per sentence.
- **Proof:** `test_input_topic_gate_scans_every_turn` (4 cases), `test_forbidding_system_prompt_does_not_block_its_own_app`. Live checks for both.

### B6. High: the output guard missed `n > 1` choices and tool-call arguments (LIVE)
- **Hint:** with `n=2`, `choices[1]` carried the blocked text. A forced tool call shipped "Bitcoin (BTC) and Ethereum (ETH)…" in `function.arguments`.
- **Backtrack:** `_guard_output` and the stream guard read only `choices[0].message.content`. This was a gap in the feature added in `2da0f8d`.
- **Fix:**
  - Non-stream: every choice is checked, content and tool-call arguments together. A blocked choice has its content withheld and its tool calls removed.
  - Stream: per-choice guard state, and tool-argument deltas get the same keyword and similarity checks.
- **Proof:** `test_output_guard_covers_every_choice_and_tool_arguments`.

### B7. High: shadow traffic stored raw PII
- **Hint:** `shadow_results.primary_output` contained `9876543210` and `priya@example.com` while `shadow_output` showed `<PHONE_1>`.
- **Backtrack:** on the non-stream path, `_maybe_shadow` ran **after** PII had been restored into the response for the caller.
- **Fix:** the shadow store receives a copy taken before PII is restored.
- **Proof:** the repro now stores `<PHONE_1>`/`<EMAIL_1>` in both columns.

### B8. High (deployment): the admin API and MCP are unauthenticated on the public deployment
- **Hint:** `GET /api/teams`, `/api/traces` and `/api/dashboard` return 200 with no token.
- **Status:** this follows an explicit product decision for the judging period (the dashboard has no admin token). **Not changed in code.**
  - Turning it on is one setting: `ADMIN_AUTH=true` plus a real `ADMIN_TOKEN`.
  - The worst case while it is open is bounded by the $70 Vertex spend cap.

### B9. High: the refund agent computed the refund policy and then ignored it
- **Hint:** refunds for an undelivered order, a ₹2,850 order (policy: escalate) and ₹420 on a late order (policy maximum ₹126) all succeeded.
- **Backtrack:** `process_refund` called `check_refund_policy(order_id, "missing")` and discarded the result.
- **Fix:**
  - The policy is re-evaluated server-side with the reason the agent itself checked (run-scoped, never taken from the model's `process_refund` arguments).
  - The refund is refused unless eligible and within the policy maximum. The policy's payout method is used.
- **Proof:** `test_refund_agent_enforces_the_policy_server_side`.

### B10. High: L1 exact cache (and single-flight) ignored case and indentation, so wrong answers for literal tasks
- **Hint:** after "Reverse 'Hello World'", the prompt "Reverse 'hello world'" was served `'dlroW olleH'`. Two code snippets differing only in one line's indentation shared an answer.
- **Backtrack:**
  - The L1 key was `sha256(normalise(text))`, lowercased.
  - The static embedding is uncased too, so the L2 tier would have accepted the same pair.
- **Fix:** quoted strings, inline code and indented or fenced blocks are **literal spans**.
  - They are matched verbatim in the L1 and single-flight key (`exact_text`).
  - Their hash is part of the slot signature, so no semantic tier can match across them.
  - Ordinary questions still fold case.
- **Proof:** `test_cache_literals_are_case_and_indent_sensitive`.

### B11. High: a mid-stream upstream `{"error": …}` frame was swallowed
- **Hint:** the client got "The answer is", then `[DONE]`: no error, no `finish_reason`. The trace said 200 and the breaker counted a success.
- **Backtrack:** `body_iter` skipped events without `choices`.
- **Fix:** an error event raises inside the relay. The client gets a terminal `partial_stream_error` frame, the trace records 502, and the breaker records a failure.
- **Proof:** `test_midstream_error_event_is_surfaced`.

### B12. Medium: Indian PII formats that bypassed redaction
- **Hint:**
  - phones written `98765 - 43210`, with an en dash or a slash, or `+91 - …`;
  - Aadhaar numbers with NBSP, slash or wide gaps;
  - emails with a spaced or fullwidth `@`;
  - PANs with dots;
  - UPI handles `@yesbank` and `@sib`;
  - spoken "double seven".
- **Fix:**
  - Wider separator classes.
  - Loose Aadhaar separators (slash, dashes) require the Verhoeff checksum or an Aadhaar keyword, so invoice-like IDs stay readable.
  - The UPI handle list now includes bank families (`*bank`, `*pay`, `ok*`, `pt*`, `wa*`, `yes*`).
  - Spoken "double/triple".
- **Proof:** `test_pii_formats_found_by_the_audit` (8 cases). Every earlier PII and business-number test still passes.

### B13–B23. Medium and low

| # | Finding (hint) | Root cause (backtrack) | Fix | Proof |
|---|---|---|---|---|
| B13 | A hedge-race loser's upstream connection stayed open (a feature of `2da0f8d`) | `providers.stream` returned a not-yet-started async generator; `aclose()` on one never runs its `finally` | `UpstreamStream`, an iterator whose `aclose()` always closes the HTTP response | `test_upstream_stream_closes_even_if_never_iterated`; repro: loser closed = True |
| B14 | A 200 with an HTML body gave a 500 and no failover | `r.json()` raised `JSONDecodeError`, not `UpstreamError` | Non-JSON or malformed 200 → retryable `UpstreamError(502)` | `test_non_json_200_is_a_failover_error` |
| B15 | `slow-provider=…:nan` delayed unrelated requests' timers by 0.5–0.7 s | The clamp `min(max(d, 0), 15000)` lets NaN through to `asyncio.sleep(NaN)` | Non-finite values fall back to 3000 ms | `test_chaos_nan_and_inf_fall_back_to_default` |
| B16 | One `slow-provider` non-stream request moved the shared Peak-EWMA from 44 ms to 3,002 ms | Only the stream path skipped chaos-slowed latency | The non-stream path skips `observe()` for slowed providers | repro: EWMA stays at 46 ms |
| B17 | Three parallel tool calls (without `index`) arrived as two, with arguments merged | Calls in one chunk got positional indexes 0, 1, colliding with earlier calls | Known id continues its call; new id or a name starts one; never positional | `test_tool_call_index_without_index_across_chunks` |
| B18 | An unpunctuated blocked sentence streamed out whole; old cache hits skipped newly added topics | The semantic check ran only at sentence ends; cache hits bypassed the output guard | Check the unfinished sentence every 60 characters; cache and coalesced hits are re-screened against current topics | `test_stream_guard_checks_an_unpunctuated_sentence` |
| B19 | JSON-schema repair could run ~90 s after a slow first attempt | The repair `complete()` had no timeout | Repair uses the remaining deadline and is skipped if under 4 s | code + repro |
| B20 | `PATCH /api/teams {rpm}` had no effect | Team creation copied the rpm onto the key row, and the key rpm wins | New keys inherit the team rpm; PATCH resets keys that had inherited it | `test_team_rpm_patch_takes_effect` |
| B21 | `/api/eval/team` with NaN, Infinity or 1e400, and `/mcp` with non-JSON or a batch, returned 500 (LIVE) | Unchecked `float`/`int` conversion and `msg.get` on a list | Finite-range checks, string-only name and policy, JSON-RPC −32700/−32600/−32602 | `test_eval_hook_and_mcp_reject_malformed_input` |
| B22 | 2,000 random bad keys made 2,000 permanent entries; expired cache namespaces were never freed | Unbounded negative-key cache; no cache sweep | Key cache bounded at 10k; expired entries and empty namespaces swept once a minute | code + repro |
| B23 | Streams always report `X-Tomato-Cost-Micro-INR: 0` | Headers are sent before the cost is known | Documented: streamed cost is in the trace and in the final `usage` chunk | — |

Unconfirmed suspicions from the audit, left as follow-ups:
- the Redis sweep handles only 20 expired reservations per call;
- `SpendCap` is a monotonic maximum across replicas;
- the thought-signature store has no per-team scope.

Rejected idea, with numbers: widening the Hinglish word list for the cache's script partition would separate 60 more wrong cache answers but **243 more true hits**, because the judges label cross-language paraphrases inconsistently. Not shipped.

---

## Part C: C3V weak spots, an edge-case dataset, and a fingerprint fix

See the C3V v2 section in [research/README.md](../research/README.md#6-c3v-v2-edge-case-data-and-weak-spot-fixes) for the data, training and results.

The hint and backtrack, in short:
- On held-out pairs that reach verification, the shipped veto served 32 wrong answers out of 142 accepted (22.5%) and kept only 28.5% of true hits.
- Sorting the errors by edit type showed two failure modes:
  - **lost hits** on harmless edits: typos, reordering, aliases, filler;
  - **false hits** on near-sibling swaps: weekday or month, Pune Station vs Pune Airport, average vs median, an added constraint, a changed output format, a flipped direction.
- The weekday/month swaps are exact facts, so they went into the deterministic **slot signature**: weekday and month names (including Hindi weekday names) and unambiguous aggregate words. On the training corpus this blocks 44 wrong answers for 12 lost hits.
- Everything fuzzy went into **new training data**: targeted minimal pairs for each failure mode, labelled by two different Gemini judges.

The fix and the proof:
- **Data:** 11,705 new pairs in 9 families (`research/gen_edge.py`), kept only where both judges agreed; $6.65.
- **Retrain:** same model and recipe. The variant was chosen on the validation split.
- **Proof** on the held-out test split, under the production cache rule:

| | v1 | v2 |
|---|---|---|
| wrong answers served (all pairs that reach verification) | 123 of 324 (38.0%) | **52 of 430 (12.1%)** |
| true hits kept | 18.7% | **35.2%** |
| edge cases: wrong answers · AUC | 96 of 200 · 0.504 | **28 of 318 · 0.851** |
| original pairs: wrong answers · AUC | 27 of 124 · **0.834** | 24 of 112 · 0.794 |

- **Paid for:** about 2 points fewer true hits on the original pairs, and public PAWS AUC 0.741 → 0.674 (domain data weighted 10×). Both are reported in the research write-up.
- **Guarded by:** the live suite (semantic hit still served, Kerala ≠ Karnataka still missed) and the unit tests.
- **On the Hub:** [model](https://huggingface.co/Gowtham25/tomato-c3v) and [dataset](https://huggingface.co/datasets/Gowtham25/tomato-cache-equivalence).
