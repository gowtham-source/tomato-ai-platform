"""G2 load test: N concurrent SSE streams; gateway overhead = gateway latency - direct-upstream latency.

1. Hit the mock upstream directly with N concurrent streams (baseline TTFT / total).
2. Hit the gateway with the same load (model=mock-fast -> mock provider), unique prompts so the
   cache never short-circuits the request, and every guardrail and limit active.
3. Report client-side TTFT/total p50/p95 for both, the difference, and the gateway's own
   per-request overhead_ms measured server-side (from traces).

Usage: python loadtest/load.py --gateway http://127.0.0.1:8080 --mock http://127.0.0.1:9900 --concurrency 50 --requests 500
"""
import argparse
import asyncio
import json
import statistics
import time
import uuid

import httpx


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else float("nan")


async def one(client, url, headers, body):
    t0 = time.perf_counter()
    ttft = None
    async with client.stream("POST", url, headers=headers, json=body) as r:
        if r.status_code != 200:
            await r.aread()
            return None, None, r.status_code, r.headers.get("x-tomato-trace-id")
        async for line in r.aiter_lines():
            if line.startswith("data:") and ttft is None and '"content"' in line:
                ttft = (time.perf_counter() - t0) * 1000
        tid = r.headers.get("x-tomato-trace-id")
    return ttft, (time.perf_counter() - t0) * 1000, 200, tid


async def run(url, headers, n_req, conc, model):
    sem = asyncio.Semaphore(conc)
    out = []
    limits = httpx.Limits(max_connections=conc * 2, max_keepalive_connections=conc * 2)
    async with httpx.AsyncClient(timeout=60, limits=limits, verify=False) as c:
        async def task(i):
            async with sem:
                body = {"model": model, "stream": True, "max_tokens": 64,
                        "messages": [{"role": "user", "content": f"load test {uuid.uuid4()} - please stream a short answer #{i}"}]}
                out.append(await one(c, url, headers, body))
        t0 = time.perf_counter()
        await asyncio.gather(*(task(i) for i in range(n_req)))
        wall = time.perf_counter() - t0
    ok = [o for o in out if o[2] == 200]
    return {"n": len(out), "ok": len(ok), "errors": len(out) - len(ok), "wall_s": round(wall, 2),
            "rps": round(len(out) / wall, 1),
            "ttft_p50": round(pct([o[0] for o in ok if o[0]], 50), 1), "ttft_p95": round(pct([o[0] for o in ok if o[0]], 95), 1),
            "total_p50": round(pct([o[1] for o in ok], 50), 1), "total_p95": round(pct([o[1] for o in ok], 95), 1),
            "trace_ids": [o[3] for o in ok if o[3]]}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8080")
    ap.add_argument("--mock", default="http://127.0.0.1:9900")
    ap.add_argument("--concurrency", type=int, default=50)
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--admin-token", default="tomato-admin")
    a = ap.parse_args()

    key = httpx.post(f"{a.gateway}/api/eval/team", json={"rpm": 100000, "budget_inr": 100000}).json()["api_key"]
    print(f"warmup…")
    await run(f"{a.gateway}/v1/chat/completions", {"Authorization": f"Bearer {key}"}, 50, 25, "mock-fast")

    direct = await run(f"{a.mock}/v1/chat/completions", {}, a.requests, a.concurrency, "mock-fast")
    gw = await run(f"{a.gateway}/v1/chat/completions", {"Authorization": f"Bearer {key}"}, a.requests, a.concurrency, "mock-fast")
    ids = set(gw.pop("trace_ids"))
    poll = httpx.Client(verify=False, timeout=30)
    for _ in range(30):  # wait for the async trace pipeline to flush
        await asyncio.sleep(1.0)
        traces = poll.get(f"{a.gateway}/api/traces", params={"limit": 1000}, headers={"X-Admin-Token": a.admin_token}).json()
        if sum(1 for t in traces if t["trace_id"] in ids) >= len(ids) * 0.98:
            break
    direct.pop("trace_ids")
    ovh = [t["overhead_ms"] for t in traces if t["trace_id"] in ids and t["overhead_ms"] is not None]
    report = {
        "concurrency": a.concurrency, "requests": a.requests,
        "direct_upstream": direct, "through_gateway": gw,
        "client_side_overhead_ms": {"ttft_p50": round(gw["ttft_p50"] - direct["ttft_p50"], 1), "ttft_p95": round(gw["ttft_p95"] - direct["ttft_p95"], 1),
                                    "total_p50": round(gw["total_p50"] - direct["total_p50"], 1), "total_p95": round(gw["total_p95"] - direct["total_p95"], 1)},
        "server_side_overhead_ms": {"n": len(ovh), "p50": round(pct(ovh, 50), 2), "p95": round(pct(ovh, 95), 2), "p99": round(pct(ovh, 99), 2),
                                    "mean": round(statistics.mean(ovh), 2) if ovh else None},
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
