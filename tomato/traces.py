"""Async trace pipeline: gateway -> queue -> trace store. It never blocks a request.

The gateway does a non-blocking put into a bounded in-memory queue (10k). If the queue is
full, the event is dropped and `traces_dropped_total` goes up; the request is never stalled.
A background emitter drains the queue in batches (100 events or 100 ms) and either
  - writes directly to the trace store (single-container mode), or
  - XADDs to the Redis Stream `traces:ingest` (MAXLEN ~ 500k). A separate `trace-worker`
    process (python -m tomato.trace_worker) consumes it with XREADGROUP, bulk-inserts and XACKs.
Only PII-redacted text ever leaves the process: model output can arrive as `response_raw` and is redacted
here, in the emitter, before it is written or XADDed (that keeps the redaction CPU off the request path).
"""
import asyncio
import json
import time

from .config import settings
from .db import db

COLUMNS = ["trace_id", "parent_id", "ts", "team_id", "key_prefix", "route", "policy", "requested_model",
           "served_model", "provider", "prompt_slug", "prompt_version", "tokens_in", "tokens_out",
           "cost_micro_inr", "latency_ms", "ttft_ms", "upstream_ms", "overhead_ms", "cache", "fallback",
           "attempts", "status", "error", "stream", "guardrails", "request_redacted", "response_redacted",
           "experiment", "shadow"]
INSERT = f"INSERT OR REPLACE INTO traces({','.join(COLUMNS)}) VALUES({','.join('?' * len(COLUMNS))})"

queue: asyncio.Queue | None = None
metrics = {"traces_emitted_total": 0, "traces_dropped_total": 0, "traces_written_total": 0}
_redis = None


def _row(ev: dict) -> tuple:
    out = []
    for c in COLUMNS:
        v = ev.get(c)
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False, default=str)
        out.append(v)
    return tuple(out)


def write_batch(events: list[dict]) -> None:
    db.many(INSERT, [_row(e) for e in events])
    metrics["traces_written_total"] += len(events)


def emit(ev: dict) -> None:
    """Hot path: O(1), non-blocking, never raises."""
    if queue is None:
        return
    try:
        queue.put_nowait(ev)
        metrics["traces_emitted_total"] += 1
    except asyncio.QueueFull:
        metrics["traces_dropped_total"] += 1


def _redact_outputs(batch) -> None:
    from .guardrails import redact_text_for_log
    for ev in batch:
        raw = ev.pop("response_raw", None)
        if raw:
            ev["response_redacted"] = redact_text_for_log(raw)[:2000]


async def _flush(batch):
    if any("response_raw" in ev for ev in batch):
        await asyncio.to_thread(_redact_outputs, batch)  # a big batch must not hold the event loop
    if _redis is not None:
        pipe = _redis.pipeline(transaction=False)
        for ev in batch:
            pipe.xadd("traces:ingest", {"e": json.dumps(ev, default=str)}, maxlen=500_000, approximate=True)
        await pipe.execute()
    else:
        await asyncio.to_thread(write_batch, batch)


async def emitter_loop():
    while True:
        batch = [await queue.get()]
        deadline = time.monotonic() + 0.1
        while len(batch) < 100:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(queue.get(), timeout))
            except asyncio.TimeoutError:
                break
        try:
            await _flush(batch)
        except Exception as e:  # trace store down: drop, count, keep serving
            metrics["traces_dropped_total"] += len(batch)
            print("trace flush failed:", e)


async def start():
    global queue, _redis
    queue = asyncio.Queue(maxsize=10_000)
    if settings.redis_url and settings.trace_queue == "redis":
        import redis.asyncio as aioredis
        _redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    return asyncio.create_task(emitter_loop())


async def drain(timeout: float = 3.0):
    """Graceful shutdown: give the emitter a moment to flush."""
    t0 = time.monotonic()
    while queue is not None and not queue.empty() and time.monotonic() - t0 < timeout:
        await asyncio.sleep(0.05)
