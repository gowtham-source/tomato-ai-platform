"""Tomato AI Platform: ASGI entrypoint.

SERVICE_ROLE controls which planes this process serves:
  all (default, single container) | gateway | control
Run: uvicorn tomato.app:app --port 8080
"""
import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from . import embed, gateway, traces
from .config import settings
from .db import db
from .limits import MemoryLimiter, limiter

ROLE = os.getenv("SERVICE_ROLE", "all")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = await traces.start()
    await embed.warmup()
    if isinstance(limiter, MemoryLimiter):  # rebuild spend from the trace store after restarts
        for r in db.q("SELECT team_id, SUM(cost_micro_inr) c, SUM(tokens_in+tokens_out) t FROM traces GROUP BY team_id"):
            limiter.spent[r["team_id"]] = int(r["c"] or 0)
            limiter.tokens_used[r["team_id"]] = int(r["t"] or 0)
    from . import seed
    seed.ensure_demo()
    from .router import probe_providers, reprobe_loop
    await probe_providers()
    reprobe = asyncio.create_task(reprobe_loop())
    yield
    reprobe.cancel()
    await traces.drain()
    from .router import spend_cap
    spend_cap.flush()
    task.cancel()


app = FastAPI(title="Tomato AI Platform", version="1.0", lifespan=lifespan)

if ROLE in ("all", "gateway"):
    app.include_router(gateway.api)
if ROLE in ("all", "control"):
    from . import control, mcp_server
    app.include_router(control.api)
    app.include_router(mcp_server.api)

    @app.get("/")
    async def root():
        return RedirectResponse("/admin")

    @app.get("/admin")
    async def admin_ui():
        if not settings.admin_ui_preload_token:
            return FileResponse(STATIC / "admin.html")
        html = (STATIC / "admin.html").read_text(encoding="utf-8")
        inject = f"<script>window.TOMATO_ADMIN_TOKEN={json.dumps(settings.admin_token)};</script>"
        return HTMLResponse(html.replace("<head>", "<head>" + inject, 1), headers={"Cache-Control": "no-store"})
