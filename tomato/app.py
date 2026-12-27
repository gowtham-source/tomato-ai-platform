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

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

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
    from . import durable, seed
    restored = durable.restore()  # ephemeral disk: bring back teams/keys/prompts from Redis first
    if restored:
        print(f"durable: restored {restored}")
    seed.ensure_demo()
    snap = asyncio.create_task(durable.loop()) if settings.redis_url else None
    from .router import probe_providers, reprobe_loop
    try:  # bounded: a hung provider must not delay boot (cold starts are already ~60 s on free hosting)
        await asyncio.wait_for(probe_providers(), 12)
    except asyncio.TimeoutError:
        print("provider probe: timed out after 12 s, continuing (re-probe loop will retry)")
    reprobe = asyncio.create_task(reprobe_loop())
    yield
    reprobe.cancel()
    if snap:
        snap.cancel()
        try:
            durable.snapshot()
        except Exception:  # noqa: BLE001
            pass
    await traces.drain()
    from .router import spend_cap
    spend_cap.flush(inline=True)
    task.cancel()


app = FastAPI(title="Tomato AI Platform", version="1.0", lifespan=lifespan)


def _oai_err(status: int, message: str, code: str, etype: str = "invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": etype, "code": code, "param": None}}, status_code=status)


@app.exception_handler(StarletteHTTPException)
async def _http_exc(request: Request, exc: StarletteHTTPException):
    # OpenAI-shaped errors on the API surface (404 unknown route, 405, auth...)
    if request.url.path.startswith(("/v1", "/api", "/mcp")):
        code = {401: "invalid_api_key", 404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "error")
        return _oai_err(exc.status_code, str(exc.detail), code)
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def _val_exc(request: Request, exc: RequestValidationError):
    return _oai_err(400, f"Invalid request: {exc.errors()[:3]}", "invalid_request")


@app.exception_handler(Exception)
async def _any_exc(request: Request, exc: Exception):
    print(f"unhandled error on {request.url.path}: {type(exc).__name__}: {exc}")
    return _oai_err(500, f"Internal error: {type(exc).__name__}", "internal_error", "server_error")

if ROLE in ("all", "gateway"):
    app.include_router(gateway.api)
if ROLE in ("all", "control"):
    from . import control, mcp_server
    app.include_router(control.api)
    app.include_router(mcp_server.api)

    from fastapi.staticfiles import StaticFiles
    app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

    @app.get("/")
    async def root():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/admin")
    async def admin_ui():
        html = (STATIC / "admin.html").read_text(encoding="utf-8")
        inject = f"<script>window.TOMATO_ADMIN_AUTH={json.dumps(settings.admin_auth)};</script>"
        return HTMLResponse(html.replace("<head>", "<head>" + inject, 1), headers={"Cache-Control": "no-store"})
