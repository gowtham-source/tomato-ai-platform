"""Control-plane durability on hosts with ephemeral disks (e.g. Render free tier).

The web instance loses its SQLite file on every deploy, restart or spin-down, but the Redis
(Key Value) instance stays up. So the small control-plane tables (teams, API keys, prompts,
prompt versions/aliases, eval datasets) are mirrored to Redis and restored on boot: API keys
created through /api/eval/team keep working across restarts. Traces are not mirrored (they are
large and re-creatable); budgets live in Redis itself when LIMITER_BACKEND=redis.
"""
import asyncio
import json
import time

from .config import settings
from .db import db

TABLES = ["teams", "api_keys", "prompts", "prompt_versions", "prompt_aliases", "eval_datasets"]
PREFIX = "tomato:snap:"
_dirty = True
_last = 0.0


def _client():
    if not settings.redis_url:
        return None
    import redis
    return redis.Redis.from_url(settings.redis_url, socket_timeout=3, socket_connect_timeout=3)


def mark_dirty() -> None:
    global _dirty
    _dirty = True


def _on_write(sql: str) -> None:
    head = sql.lstrip()[:60].upper()
    if any(t.upper() in head for t in TABLES) and not head.startswith("SELECT"):
        mark_dirty()


db.write_hooks.append(_on_write)


def snapshot() -> int:
    r = _client()
    if r is None:
        return 0
    pipe = r.pipeline()
    n = 0
    for t in TABLES:
        rows = db.q(f"SELECT * FROM {t}")
        pipe.set(PREFIX + t, json.dumps(rows, default=str))
        n += len(rows)
    pipe.execute()
    return n


def restore() -> dict:
    """INSERT OR REPLACE every mirrored row. Safe to run on a fresh or an existing database."""
    r = _client()
    if r is None:
        return {}
    out = {}
    try:
        for t in TABLES:
            raw = r.get(PREFIX + t)
            if not raw:
                continue
            rows = json.loads(raw)
            if not rows:
                continue
            cols = list(rows[0].keys())
            sql = f"INSERT OR REPLACE INTO {t}({','.join(cols)}) VALUES({','.join('?' * len(cols))})"
            db.many(sql, [tuple(row.get(c) for c in cols) for row in rows])
            out[t] = len(rows)
    except Exception as e:  # Redis down at boot: start empty rather than crash
        print(f"durable restore skipped: {type(e).__name__}: {e}")
    return out


async def loop(dirty_interval: float = 1.5, max_interval: float = 30.0):
    global _dirty, _last
    while True:
        await asyncio.sleep(dirty_interval)
        if not (_dirty or time.monotonic() - _last > max_interval):
            continue
        _dirty = False
        try:
            await asyncio.to_thread(snapshot)
            _last = time.monotonic()
        except Exception as e:  # noqa: BLE001
            _dirty = True
            print(f"durable snapshot failed: {type(e).__name__}: {e}")
