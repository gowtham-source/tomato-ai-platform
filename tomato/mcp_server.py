"""MCP server over the platform (bonus): JSON-RPC 2.0 over streamable HTTP at POST /mcp (stateless).

Tools: top_teams_by_spend, team_spend, provider_reliability, slowest_routes, eval_run_summary.
Example question: "which team spent the most yesterday?" -> top_teams_by_spend(period="yesterday").
Auth: Authorization: Bearer <ADMIN_TOKEN> when ADMIN_AUTH=true (open otherwise).
"""
import datetime as dt
import json

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .config import settings
from .db import db

api = APIRouter()

TOOLS = [
    {"name": "top_teams_by_spend", "description": "Rank teams by INR spend for a period (today, yesterday, last_7d, or an ISO date).",
     "inputSchema": {"type": "object", "properties": {"period": {"type": "string", "default": "yesterday"},
                                                      "limit": {"type": "integer", "default": 5}}}},
    {"name": "team_spend", "description": "Spend, tokens and request counts for one team over the last N hours.",
     "inputSchema": {"type": "object", "properties": {"team_id": {"type": "string"}, "hours": {"type": "integer", "default": 24}},
                     "required": ["team_id"]}},
    {"name": "provider_reliability", "description": "Per-provider request count, error rate and fallback count over the last N hours.",
     "inputSchema": {"type": "object", "properties": {"hours": {"type": "integer", "default": 24}}}},
    {"name": "slowest_routes", "description": "Slowest (team, route, model) combinations by p95 latency.",
     "inputSchema": {"type": "object", "properties": {"hours": {"type": "integer", "default": 24}, "limit": {"type": "integer", "default": 5}}}},
    {"name": "eval_run_summary", "description": "Summary of the latest eval runs for a prompt slug.",
     "inputSchema": {"type": "object", "properties": {"prompt_slug": {"type": "string"}}, "required": ["prompt_slug"]}},
]


def _period(period: str) -> tuple[float, float, str]:
    now = dt.datetime.now(dt.timezone.utc)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "today":
        a, b = today, now
    elif period == "last_7d":
        a, b = now - dt.timedelta(days=7), now
    elif period == "yesterday":
        a, b = today - dt.timedelta(days=1), today
    else:
        a = dt.datetime.fromisoformat(period).replace(tzinfo=dt.timezone.utc)
        b = a + dt.timedelta(days=1)
    return a.timestamp(), b.timestamp(), f"{a.isoformat()} .. {b.isoformat()} (UTC)"


def call_tool(name: str, args: dict):
    if name == "top_teams_by_spend":
        a, b, label = _period(args.get("period", "yesterday"))
        rows = db.q("SELECT t.team_id, COALESCE(tm.name, t.team_id) name, SUM(cost_micro_inr)/1e6 spend_inr, COUNT(*) requests, "
                    "SUM(tokens_in+tokens_out) tokens FROM traces t LEFT JOIN teams tm ON tm.id=t.team_id "
                    "WHERE ts>=? AND ts<? GROUP BY t.team_id ORDER BY spend_inr DESC LIMIT ?", (a, b, int(args.get("limit", 5))))
        return {"period": label, "teams": rows}
    if name == "team_spend":
        since = dt.datetime.now().timestamp() - 3600 * int(args.get("hours", 24))
        return db.one("SELECT team_id, SUM(cost_micro_inr)/1e6 spend_inr, SUM(tokens_in) tokens_in, SUM(tokens_out) tokens_out, "
                      "COUNT(*) requests FROM traces WHERE team_id=? AND ts>=?", (args["team_id"], since))
    if name == "provider_reliability":
        since = dt.datetime.now().timestamp() - 3600 * int(args.get("hours", 24))
        return db.q("SELECT provider, COUNT(*) requests, ROUND(AVG(CASE WHEN status>=500 THEN 1.0 ELSE 0 END),4) error_rate, "
                    "SUM(fallback) fallbacks FROM traces WHERE ts>=? GROUP BY provider", (since,))
    if name == "slowest_routes":
        since = dt.datetime.now().timestamp() - 3600 * int(args.get("hours", 24))
        rows = db.q("SELECT team_id, route, served_model, latency_ms FROM traces WHERE ts>=? AND status=200", (since,))
        groups: dict = {}
        for r in rows:
            groups.setdefault((r["team_id"], r["route"], r["served_model"]), []).append(r["latency_ms"])
        out = []
        for (t, rt, m), lat in groups.items():
            lat.sort()
            out.append({"team_id": t, "route": rt, "model": m, "n": len(lat), "p95_ms": lat[int(0.95 * (len(lat) - 1))]})
        out.sort(key=lambda x: -x["p95_ms"])
        return out[: int(args.get("limit", 5))]
    if name == "eval_run_summary":
        rows = db.q("SELECT id, status, dataset, summary, created_at FROM eval_runs WHERE prompt_slug=? ORDER BY id DESC LIMIT 3",
                    (args["prompt_slug"],))
        for r in rows:
            r["summary"] = json.loads(r["summary"]) if r["summary"] else None
        return rows
    raise KeyError(name)


@api.post("/mcp")
async def mcp(request: Request):
    authz = request.headers.get("authorization", "")
    if settings.admin_auth and authz != f"Bearer {settings.admin_token}":
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "unauthorized"}}, status_code=401)
    try:
        msg = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
    if not isinstance(msg, dict):  # JSON-RPC batches are not supported by this server
        return JSONResponse({"jsonrpc": "2.0", "id": None,
                             "error": {"code": -32600, "message": "invalid request: expected a JSON-RPC object"}})
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if not isinstance(params, dict):
        return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "params must be an object"}})

    def ok(result):
        return JSONResponse({"jsonrpc": "2.0", "id": mid, "result": result})

    if method == "initialize":
        return ok({"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                   "serverInfo": {"name": "tomato-platform", "version": "1.0"}, "capabilities": {"tools": {}}})
    if method in ("notifications/initialized",):
        return JSONResponse({}, status_code=202)
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        try:
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            res = call_tool(params.get("name"), args)
            return ok({"content": [{"type": "text", "text": json.dumps(res, default=str, indent=1)}], "structuredContent": {"result": res}})
        except Exception as e:
            return ok({"content": [{"type": "text", "text": f"error: {e}"}], "isError": True})
    return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}})
