"""Shadow traffic (G3): mirror a sample of a team's live traffic to a candidate model.

Runs entirely in the background after the primary response has been sent. Shadow calls use
the already-redacted request, never count against the team's budget, and are stored with a
similarity score (static embedding cosine between outputs) for the comparison report.
"""
import time

import numpy as np

from . import embed
from .catalog import MODELS, micro_inr, usd_cost
from .db import db
from .providers import UpstreamError, complete
from .router import spend_cap


async def run_shadow(team_id: str, shadow_model: str, body: dict, primary_model: str, primary_data: dict,
                     primary_latency_ms: float, primary_cost: int):
    m = MODELS.get(shadow_model)
    if not m or not m.deployments:
        return
    dep = next((d for d in m.deployments if spend_cap.allowed(d.provider)), None)
    if dep is None:
        return
    b = {k: v for k, v in body.items() if k != "stream"}
    t = time.perf_counter()
    try:
        data = await complete(dep.provider, dep.upstream_model, b, set())
    except UpstreamError:
        return
    lat = (time.perf_counter() - t) * 1000
    u = data.get("usage") or {}
    cost = micro_inr(m, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0))
    spend_cap.add(dep.provider, usd_cost(m, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)))
    p_out = ((primary_data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    s_out = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    sim = float(np.dot(embed.static_embed_one(p_out or " "), embed.static_embed_one(s_out or " "))) if (p_out or s_out) else 1.0
    db.x("INSERT INTO shadow_results(ts,team_id,primary_model,shadow_model,primary_latency_ms,shadow_latency_ms,"
         "primary_cost,shadow_cost,similarity,primary_output,shadow_output) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
         (time.time(), team_id, primary_model, shadow_model, primary_latency_ms, lat, primary_cost, cost, sim,
          p_out[:2000], s_out[:2000]))


def report(team_id: str | None = None) -> list[dict]:
    where = "WHERE team_id=?" if team_id else ""
    args = (team_id,) if team_id else ()
    rows = db.q(f"""SELECT team_id, primary_model, shadow_model, COUNT(*) n,
                    AVG(primary_latency_ms) primary_latency_ms, AVG(shadow_latency_ms) shadow_latency_ms,
                    SUM(primary_cost) primary_cost_micro_inr, SUM(shadow_cost) shadow_cost_micro_inr,
                    AVG(similarity) mean_similarity, SUM(CASE WHEN similarity >= 0.8 THEN 1 ELSE 0 END) agree_n
                    FROM shadow_results {where} GROUP BY team_id, primary_model, shadow_model""", args)
    for r in rows:
        r["agreement_rate"] = round(r["agree_n"] / r["n"], 3) if r["n"] else None
        pc, sc = r["primary_cost_micro_inr"] or 0, r["shadow_cost_micro_inr"] or 0
        r["projected_savings_pct"] = round(100 * (pc - sc) / pc, 1) if pc else None
    return rows
