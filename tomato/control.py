"""Control plane API: teams, keys, budgets, policies, prompt registry, evals, dashboard, test hooks."""
import json
import math
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse

from . import auth, evals, prompts, router, shadow, traces
from .cache import cache
from .catalog import MODELS, POLICY_POOLS
from .config import settings
from .db import db, jdump
from .limits import limiter

api = APIRouter()


def admin(x_admin_token: str = Header(default=""), token: str = ""):
    if settings.admin_auth and (x_admin_token or token) != settings.admin_token:
        raise HTTPException(401, "admin token required (X-Admin-Token)")


# ----------------------------------------------------------------------------- test hooks
def _oai_error(status: int, message: str, code: str):
    from fastapi.responses import JSONResponse
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error", "code": code, "param": None}},
                        status_code=status)


@api.post("/api/eval/team")
async def eval_team(request: Request):
    if not settings.enable_eval_hooks:
        raise HTTPException(404, "eval hooks disabled")
    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body if isinstance(body, dict) else {}
    topics = body.get("blocked_topics")
    if isinstance(topics, str):  # tolerate "a, b" instead of ["a", "b"]
        topics = [t.strip() for t in topics.split(",")]
    if topics is not None and not isinstance(topics, list):
        return _oai_error(400, "blocked_topics must be a list of strings.", "invalid_request")
    topics = [str(t).strip() for t in (topics or []) if str(t).strip()]
    try:
        rpm_f = None if body.get("rpm") is None else float(body["rpm"])
        budget = None if body.get("budget_inr") is None else float(body["budget_inr"])
    except (TypeError, ValueError, OverflowError):
        return _oai_error(400, "rpm and budget_inr must be numbers.", "invalid_request")
    if any(x is not None and (isinstance(body.get(k), bool) or not math.isfinite(x))
           for k, x in (("rpm", rpm_f), ("budget_inr", budget))):
        return _oai_error(400, "rpm and budget_inr must be finite numbers.", "invalid_request")
    if (rpm_f is not None and not 0 <= rpm_f <= 1_000_000) or (budget is not None and not 0 <= budget <= 1e9):
        return _oai_error(400, "rpm must be 0..1000000 and budget_inr 0..1e9.", "invalid_request")
    rpm = None if rpm_f is None else int(rpm_f)
    name = body.get("name") if isinstance(body.get("name"), str) else None
    policy = body.get("policy") if isinstance(body.get("policy"), str) and body.get("policy") else "cheapest"
    out = auth.create_team(name=name, rpm=rpm, budget_inr=budget, blocked_topics=topics, policy=policy)
    return {"api_key": out["api_key"], "team_id": out["team_id"]}


@api.get("/api/eval/providers")
async def eval_providers():
    if not settings.enable_eval_hooks:
        raise HTTPException(404, "eval hooks disabled")
    return {"providers": [p for p in router.available_providers() if p != "mock"]}


# ----------------------------------------------------------------------------- health / metrics
@api.get("/healthz")
async def healthz():
    from .limits import MemoryLimiter, limiter
    return {"ok": True, "providers": router.available_providers(),
            "limiter": "memory" if isinstance(limiter, MemoryLimiter) else "redis",
            "durable_control_plane": bool(settings.redis_url),
            "vertex_spend_cap_usd": settings.vertex_spend_cap_usd}


@api.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    lines = [f"tomato_{k} {v}" for k, v in traces.metrics.items()]
    for team, d in cache.stats.snapshot().items():
        for k, v in d.items():
            lines.append(f'tomato_cache_{k}{{team="{team}"}} {v}')
    for p, s in router.status().items():
        if isinstance(s, dict):
            lines.append(f'tomato_breaker_open{{provider="{p}"}} {int(s["state"] != "closed")}')
            lines.append(f'tomato_provider_error_rate{{provider="{p}"}} {s["error_rate_30s"]}')
    lines.append(f"tomato_vertex_spend_usd {router.spend_cap.usd:.6f}")
    for k, v in router.counters.items():  # hedging, single-flight, output guard
        lines.append(f"tomato_{k}_total {v}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- teams & keys
@api.get("/api/teams", dependencies=[Depends(admin)])
async def list_teams():
    rows = db.q("SELECT * FROM teams ORDER BY created_at DESC")
    for r in rows:
        r["blocked_topics"] = json.loads(r["blocked_topics"] or "[]")
        r["usage"] = await limiter.usage(r["id"])
        r["keys"] = db.q("SELECT prefix, rpm, active, created_at FROM api_keys WHERE team_id=?", (r["id"],))
    return rows


@api.post("/api/teams", dependencies=[Depends(admin)])
async def create_team(body: dict):
    return auth.create_team(name=body.get("name"), rpm=body.get("rpm"), budget_inr=body.get("budget_inr"),
                            blocked_topics=body.get("blocked_topics"), policy=body.get("policy") or "cheapest",
                            token_budget=body.get("token_budget"))


TEAM_FIELDS = {"name", "rpm", "policy", "blocked_topics", "cache_enabled", "cache_threshold", "cache_ttl_s",
               "shadow_model", "shadow_pct", "ab_split", "token_budget"}


@api.patch("/api/teams/{team_id}", dependencies=[Depends(admin)])
async def update_team(team_id: str, body: dict):
    sets, args = [], []
    old = db.one("SELECT rpm FROM teams WHERE id=?", (team_id,))
    if old is None:
        raise HTTPException(404, "team not found")
    for k, v in body.items():
        if k == "budget_inr":
            try:
                b = float(v)
            except (TypeError, ValueError):
                raise HTTPException(400, "budget_inr must be a number")
            if not math.isfinite(b) or b < 0:
                raise HTTPException(400, "budget_inr must be a finite number >= 0")
            sets.append("budget_micro_inr=?")
            args.append(int(round(b * 1_000_000)))
        elif k in TEAM_FIELDS:
            if k in ("blocked_topics", "ab_split") or (k == "policy" and isinstance(v, dict)):
                v = jdump(v) if v is not None else None
            sets.append(f"{k}=?")
            args.append(v)
    if not sets:
        raise HTTPException(400, "nothing to update")
    db.x(f"UPDATE teams SET {','.join(sets)} WHERE id=?", (*args, team_id))
    if "rpm" in body:  # keys that inherited the old team rpm follow the new one (explicit per-key rpms stay)
        db.x("UPDATE api_keys SET rpm=NULL WHERE team_id=? AND rpm=?", (team_id, old["rpm"]))
    auth.invalidate(team_id)
    return db.one("SELECT * FROM teams WHERE id=?", (team_id,))


@api.post("/api/teams/{team_id}/keys", dependencies=[Depends(admin)])
async def new_key(team_id: str, body: dict | None = None):
    return {"api_key": auth.create_key(team_id, (body or {}).get("rpm"))}


@api.delete("/api/keys/{prefix}", dependencies=[Depends(admin)])
async def revoke_key(prefix: str):
    db.x("UPDATE api_keys SET active=0 WHERE prefix=?", (prefix,))
    auth.invalidate()
    return {"revoked": prefix}


# ----------------------------------------------------------------------------- catalog & routing
@api.get("/api/models")
async def models():
    return {"models": [{"name": m.name, "vendor": m.vendor, "price_in_usd_per_m": m.price_in, "price_out_usd_per_m": m.price_out,
                        "quality": m.quality, "providers": [d.provider for d in m.deployments]} for m in MODELS.values()],
            "policies": POLICY_POOLS}


@api.get("/api/router/status")
async def router_status():
    return router.status()


# ----------------------------------------------------------------------------- prompt registry
@api.get("/api/prompts", dependencies=[Depends(admin)])
async def list_prompts(team_id: str | None = None):
    return prompts.list_prompts(team_id)


@api.post("/api/prompts", dependencies=[Depends(admin)])
async def create_prompt(body: dict):
    return prompts.create_version(body["team_id"], body["slug"], body["template"], body.get("variables"),
                                  body.get("model"), body.get("notes", ""))


@api.post("/api/prompts/promote", dependencies=[Depends(admin)])
async def promote(body: dict):
    try:
        return prompts.set_alias(body["team_id"], body["slug"], body.get("alias", "production"), int(body["version"]))
    except KeyError as e:
        raise HTTPException(404, f"not found: {e}")


# ----------------------------------------------------------------------------- evals
@api.post("/api/evals/datasets", dependencies=[Depends(admin)])
async def create_dataset(body: dict):
    return evals.create_dataset(body["name"], body["items"])


@api.get("/api/evals/datasets", dependencies=[Depends(admin)])
async def list_datasets():
    return [{"name": r["name"], "items": len(json.loads(r["items"]))} for r in db.q("SELECT * FROM eval_datasets")]


@api.post("/api/evals/runs", dependencies=[Depends(admin)])
async def start_run(body: dict):
    rid = evals.start_run(body["team_id"], body["prompt_slug"], body.get("versions", [1, 2]),
                          body.get("models", ["gemini-3.1-flash-lite", "gpt-oss-120b"]), body["dataset"],
                          body.get("scoring", "contains"), int(body.get("concurrency", 4)))
    return {"run_id": rid}


@api.get("/api/evals/runs", dependencies=[Depends(admin)])
async def list_runs():
    rows = db.q("SELECT id, prompt_slug, team_id, dataset, status, created_at, summary FROM eval_runs ORDER BY id DESC LIMIT 50")
    for r in rows:
        r["summary"] = json.loads(r["summary"]) if r["summary"] else None
    return rows


@api.get("/api/evals/runs/{run_id}", dependencies=[Depends(admin)])
async def get_run(run_id: int):
    r = evals.get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    return r


# ----------------------------------------------------------------------------- observability
def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 2)


def dashboard_data(minutes: int = 60, team_id: str | None = None) -> dict:
    since = time.time() - minutes * 60
    where, args = "WHERE ts>=? AND shadow=0", [since]
    if team_id:
        where += " AND team_id=?"
        args.append(team_id)
    rows = db.q(f"SELECT team_id, provider, served_model, latency_ms, overhead_ms, ttft_ms, status, cost_micro_inr, "
                f"cache, fallback, tokens_in, tokens_out, ts FROM traces {where}", tuple(args))
    ok = [r for r in rows if r["status"] == 200]
    by_team: dict = {}
    for r in rows:
        t = by_team.setdefault(r["team_id"], {"requests": 0, "errors": 0, "spend_inr": 0.0, "tokens": 0, "cache_hits": 0, "lat": []})
        t["requests"] += 1
        t["errors"] += int(r["status"] >= 500)
        t["spend_inr"] += (r["cost_micro_inr"] or 0) / 1e6
        t["tokens"] += (r["tokens_in"] or 0) + (r["tokens_out"] or 0)
        t["cache_hits"] += int((r["cache"] or "").startswith("hit"))
        if r["status"] == 200:
            t["lat"].append(r["latency_ms"])
    teams = {}
    names = {r["id"]: r["name"] for r in db.q("SELECT id, name FROM teams")}
    for tid, t in by_team.items():
        lat = t.pop("lat")
        teams[tid] = {**t, "name": names.get(tid, tid), "spend_inr": round(t["spend_inr"], 6),
                      "p50_ms": _pct(lat, 50), "p95_ms": _pct(lat, 95),
                      "error_rate": round(t["errors"] / t["requests"], 4) if t["requests"] else 0}
    by_provider: dict = {}
    for r in rows:
        p = by_provider.setdefault(r["provider"] or "none", {"requests": 0, "errors": 0})
        p["requests"] += 1
        p["errors"] += int(r["status"] >= 500)
    buckets: dict = {}
    for r in rows:
        b = int(r["ts"] // 60 * 60)
        x = buckets.setdefault(b, {"ts": b, "requests": 0, "errors": 0, "spend_inr": 0.0, "lat": []})
        x["requests"] += 1
        x["errors"] += int(r["status"] >= 500)
        x["spend_inr"] += (r["cost_micro_inr"] or 0) / 1e6
        if r["status"] == 200:
            x["lat"].append(r["latency_ms"])
    series = []
    for b in sorted(buckets):
        x = buckets[b]
        lat = x.pop("lat")
        series.append({**x, "p50_ms": _pct(lat, 50), "p95_ms": _pct(lat, 95), "spend_inr": round(x["spend_inr"], 6)})
    lat_ok = [r["latency_ms"] for r in ok]
    ovh = [r["overhead_ms"] for r in ok if r["overhead_ms"] is not None and r["provider"] not in ("cache",)]
    cache_rows = [r for r in rows if r["cache"] and not r["cache"].startswith("bypass")]
    return {
        "window_minutes": minutes, "requests": len(rows),
        "error_rate": round(sum(1 for r in rows if r["status"] >= 500) / len(rows), 4) if rows else 0,
        "rejected_4xx": sum(1 for r in rows if 400 <= r["status"] < 500),
        "latency_p50_ms": _pct(lat_ok, 50), "latency_p95_ms": _pct(lat_ok, 95),
        "overhead_p50_ms": _pct(ovh, 50), "overhead_p95_ms": _pct(ovh, 95),
        "spend_inr": round(sum((r["cost_micro_inr"] or 0) for r in rows) / 1e6, 6),
        "fallback_rate": round(sum(r["fallback"] or 0 for r in rows) / len(rows), 4) if rows else 0,
        "cache_hit_rate": round(sum(1 for r in cache_rows if r["cache"].startswith("hit")) / len(cache_rows), 4) if cache_rows else 0,
        "by_team": teams, "by_provider": by_provider, "series": series,
        "cache_stats": cache.stats.snapshot(team_id),
        "trace_pipeline": traces.metrics, "router": router.status(), "gateway_counters": dict(router.counters),
    }


@api.get("/api/dashboard", dependencies=[Depends(admin)])
async def dashboard(minutes: int = 60, team_id: str | None = None):
    return dashboard_data(minutes, team_id)


@api.get("/api/traces", dependencies=[Depends(admin)])
async def list_traces(limit: int = 100, team_id: str | None = None, parent_id: str | None = None, route: str | None = None):
    where, args = [], []
    if team_id:
        where.append("team_id=?")
        args.append(team_id)
    if parent_id:
        where.append("(parent_id=? OR trace_id=?)")
        args += [parent_id, parent_id]
    if route:
        where.append("route=?")
        args.append(route)
    sql = "SELECT * FROM traces" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts DESC LIMIT ?"
    rows = db.q(sql, (*args, min(limit, 1000)))
    for r in rows:
        for k in ("attempts", "guardrails"):
            try:
                r[k] = json.loads(r[k]) if r[k] else None
            except (TypeError, json.JSONDecodeError):
                pass
    return rows


@api.get("/api/cache/stats")
async def cache_stats(team_id: str | None = None):
    return cache.stats.snapshot(team_id)


@api.get("/api/shadow/report", dependencies=[Depends(admin)])
async def shadow_report(team_id: str | None = None):
    return shadow.report(team_id)


@api.get("/api/experiments", dependencies=[Depends(admin)])
async def experiments():
    """A/B routing online metrics per variant."""
    rows = db.q("SELECT experiment, served_model, COUNT(*) n, AVG(latency_ms) avg_ms, SUM(cost_micro_inr) cost, "
                "SUM(CASE WHEN status>=500 THEN 1 ELSE 0 END) errors FROM traces WHERE experiment IS NOT NULL "
                "GROUP BY experiment, served_model")
    for r in rows:
        lat = [x["latency_ms"] for x in db.q("SELECT latency_ms FROM traces WHERE experiment=? AND status=200", (r["experiment"],))]
        r["p95_ms"] = _pct(lat, 95)
        r["cost_per_req_inr"] = round((r["cost"] or 0) / r["n"] / 1e6, 6) if r["n"] else None
    return rows


# ----------------------------------------------------------------------------- reference agent (demo)
@api.post("/api/agent/run", dependencies=[Depends(admin)])
async def agent_run(body: dict):
    import sys
    from .config import ROOT
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from agent.refund_agent import run_conversation
    from .db import db as _db
    res = await run_conversation(body.get("message", "Order TMT-1002 was late and cold, refund please"),
                                 chaos=body.get("chaos") or None, api_key=body.get("api_key"))
    await traces.drain()
    import asyncio as _a
    await _a.sleep(0.3)
    res["traces"] = _db.q("SELECT trace_id, ts, provider, served_model, tokens_in, tokens_out, cost_micro_inr, latency_ms, "
                          "ttft_ms, overhead_ms, cache, fallback, attempts, status FROM traces WHERE parent_id=? ORDER BY ts",
                          (res["conversation_id"],))
    return res
