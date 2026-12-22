"""Eval runner (M6): compares prompt versions x models on a dataset, measuring accuracy, latency and cost.

Every eval call goes through the gateway itself (Cache-Control: no-cache, X-Tomato-Eval-Run),
so the measured latency, tokens and INR match production exactly. Runs execute as background
jobs. The report includes a paired-bootstrap 95% CI for the accuracy difference between
prompt versions on the same model, so a promotion decision rests on more than noise.
"""
import asyncio
import json
import os
import random
import statistics
import time

import httpx

from . import auth, prompts
from .db import db, jdump

GATEWAY_URL = os.getenv("GATEWAY_URL") or f"http://127.0.0.1:{os.getenv('PORT', '8080')}"
_eval_keys: dict[str, str] = {}


def create_dataset(name: str, items: list[dict]) -> dict:
    db.x("INSERT INTO eval_datasets(name, items) VALUES(?,?) ON CONFLICT(name) DO UPDATE SET items=excluded.items",
         (name, jdump(items)))
    return {"name": name, "items": len(items)}


def _score(output: str, expected, mode: str) -> bool:
    out = (output or "").strip().lower()
    if isinstance(expected, list):
        return any(_score(output, e, mode) for e in expected)
    exp = str(expected).strip().lower()
    if mode == "exact":
        return out.strip(" .\"'`") == exp
    if mode == "json_field":
        try:
            k, v = exp.split("=", 1)
            return str(json.loads(out).get(k)).lower() == v
        except Exception:
            return False
    return exp in out


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def paired_bootstrap(a: list[int], b: list[int], n: int = 2000) -> dict:
    """95% CI on mean(b) - mean(a) over paired items."""
    if not a or len(a) != len(b):
        return {}
    idx = range(len(a))
    diffs = []
    rnd = random.Random(7)
    for _ in range(n):
        s = [rnd.choice(idx) for _ in idx]
        diffs.append(sum(b[i] - a[i] for i in s) / len(s))
    diffs.sort()
    d = (sum(b) - sum(a)) / len(a)
    lo, hi = diffs[int(0.025 * n)], diffs[int(0.975 * n)]
    return {"diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)], "significant": lo > 0 or hi < 0}


async def _key_for(team_id: str) -> str:
    if team_id not in _eval_keys:
        _eval_keys[team_id] = auth.create_key(team_id, rpm=10_000)
    return _eval_keys[team_id]


def start_run(team_id: str, prompt_slug: str, versions: list[int], models: list[str], dataset: str,
              scoring: str = "contains", concurrency: int = 4) -> int:
    cfg = {"versions": versions, "models": models, "scoring": scoring, "concurrency": concurrency}
    run_id = db.x("INSERT INTO eval_runs(prompt_slug,team_id,dataset,config,status) VALUES(?,?,?,?,?)",
                  (prompt_slug, team_id, dataset, jdump(cfg), "queued"))
    asyncio.create_task(_execute(run_id, team_id, prompt_slug, versions, models, dataset, scoring, concurrency))
    return run_id


async def _execute(run_id, team_id, slug, versions, models, dataset, scoring, concurrency):
    try:
        ds = db.one("SELECT items FROM eval_datasets WHERE name=?", (dataset,))
        items = json.loads(ds["items"]) if ds else []
        db.x("UPDATE eval_runs SET status='running' WHERE id=?", (run_id,))
        key = await _key_for(team_id)
        sem = asyncio.Semaphore(concurrency)
        results: dict[str, list] = {}

        async with httpx.AsyncClient(timeout=120) as http:
            async def one(variant, version, model, idx, item):
                async with sem:
                    pv = prompts.resolve(team_id, f"{slug}:{version}")
                    t = time.perf_counter()
                    try:
                        r = await http.post(f"{GATEWAY_URL}/v1/chat/completions", headers={
                            "Authorization": f"Bearer {key}", "Cache-Control": "no-cache",
                            "X-Tomato-Prompt": f"{slug}:{version}", "X-Tomato-Eval-Run": str(run_id),
                            "X-Tomato-Prompt-Vars": json.dumps(item.get("variables") or {}),
                        }, json={"model": model, "temperature": 0, "max_tokens": item.get("max_tokens", 256),
                                 "messages": [{"role": "user", "content": item["input"]}]})
                        lat = (time.perf_counter() - t) * 1000
                        d = r.json()
                        out = d["choices"][0]["message"].get("content") or "" if r.status_code == 200 else f"ERROR {r.status_code}"
                        u = d.get("usage") or {}
                        cost = int(r.headers.get("x-tomato-cost-micro-inr", "0"))
                    except Exception as e:
                        lat, out, u, cost = (time.perf_counter() - t) * 1000, f"ERROR {e}", {}, 0
                    ok = _score(out, item.get("expected"), scoring)
                    db.x("INSERT INTO eval_results VALUES(?,?,?,?,?,?,?,?,?)",
                         (run_id, variant, idx, out[:1000], int(ok), lat, cost, u.get("prompt_tokens"), u.get("completion_tokens")))
                    results.setdefault(variant, []).append((idx, int(ok), lat, cost))

            jobs = []
            for v in versions:
                for m in models:
                    variant = f"v{v}|{m}"
                    for i, it in enumerate(items):
                        jobs.append(one(variant, v, m, i, it))
            await asyncio.gather(*jobs)

        summary = {"variants": {}, "comparisons": []}
        for variant, rows in results.items():
            rows.sort()
            lats = [r[2] for r in rows]
            summary["variants"][variant] = {
                "n": len(rows), "accuracy": round(sum(r[1] for r in rows) / len(rows), 4) if rows else None,
                "latency_p50_ms": round(_pct(lats, 50), 1), "latency_p95_ms": round(_pct(lats, 95), 1),
                "cost_total_inr": round(sum(r[3] for r in rows) / 1e6, 6),
                "cost_per_1k_inr": round(sum(r[3] for r in rows) / len(rows) / 1e3, 4) if rows else None,
            }
        if len(versions) >= 2:
            for m in models:
                a = [r[1] for r in sorted(results.get(f"v{versions[0]}|{m}", []))]
                b = [r[1] for r in sorted(results.get(f"v{versions[1]}|{m}", []))]
                summary["comparisons"].append({"model": m, "a": f"v{versions[0]}", "b": f"v{versions[1]}", **paired_bootstrap(a, b)})
        best = max(summary["variants"].items(), key=lambda kv: (kv[1]["accuracy"] or 0, -(kv[1]["cost_per_1k_inr"] or 0)), default=None)
        summary["recommended"] = best[0] if best else None
        db.x("UPDATE eval_runs SET status='done', summary=? WHERE id=?", (jdump(summary), run_id))
    except Exception as e:
        db.x("UPDATE eval_runs SET status='failed', summary=? WHERE id=?", (jdump({"error": str(e)}), run_id))


def get_run(run_id: int) -> dict | None:
    r = db.one("SELECT * FROM eval_runs WHERE id=?", (run_id,))
    if r:
        r["config"] = json.loads(r["config"] or "{}")
        r["summary"] = json.loads(r["summary"]) if r["summary"] else None
    return r
