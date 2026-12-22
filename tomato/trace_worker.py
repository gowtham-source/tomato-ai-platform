"""Standalone trace worker: Redis Stream `traces:ingest` -> trace store (bulk insert + XACK).

Run with: REDIS_URL=redis://... python -m tomato.trace_worker
Crash recovery: entries left pending by a dead consumer are reclaimed with XAUTOCLAIM.
"""
import asyncio
import json
import os
import socket

import redis.asyncio as aioredis

from .config import settings
from .traces import write_batch

STREAM, GROUP = "traces:ingest", "trace-writers"


async def main():
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    try:
        await r.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except Exception:
        pass
    consumer = f"{socket.gethostname()}-{os.getpid()}"
    while True:
        _, claimed, _ = await r.xautoclaim(STREAM, GROUP, consumer, min_idle_time=60_000, start_id="0-0", count=500)
        resp = await r.xreadgroup(GROUP, consumer, {STREAM: ">"}, count=1000, block=1000)
        entries = list(claimed or [])
        for _, msgs in resp or []:
            entries.extend(msgs)
        if not entries:
            continue
        events = [json.loads(fields["e"]) for _, fields in entries if fields and "e" in fields]
        await asyncio.to_thread(write_batch, events)
        await r.xack(STREAM, GROUP, *[i for i, _ in entries])


if __name__ == "__main__":
    asyncio.run(main())
