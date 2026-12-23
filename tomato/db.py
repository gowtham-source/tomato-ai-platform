"""SQLite storage for the control plane (teams, keys, prompts, evals) and the trace store.

SQLite in WAL mode keeps the demo to a single container. The schema works on Postgres
as-is (swap the driver); traces would move to ClickHouse at scale (see README).
Nothing in this module is called synchronously on the gateway hot path except via the
in-memory config cache in auth.py.
"""
import json
import sqlite3
import threading
from pathlib import Path

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
  id TEXT PRIMARY KEY, name TEXT, rpm INTEGER, budget_micro_inr INTEGER, token_budget INTEGER,
  policy TEXT DEFAULT 'cheapest', blocked_topics TEXT DEFAULT '[]',
  cache_enabled INTEGER DEFAULT 1, cache_threshold REAL, cache_ttl_s INTEGER,
  shadow_model TEXT, shadow_pct REAL DEFAULT 0, ab_split TEXT,
  created_at REAL DEFAULT (strftime('%s','now'))
);
CREATE TABLE IF NOT EXISTS api_keys (
  key_hash TEXT PRIMARY KEY, prefix TEXT, team_id TEXT, rpm INTEGER, active INTEGER DEFAULT 1,
  created_at REAL DEFAULT (strftime('%s','now'))
);
CREATE TABLE IF NOT EXISTS prompts (id INTEGER PRIMARY KEY AUTOINCREMENT, team_id TEXT, slug TEXT, UNIQUE(team_id, slug));
CREATE TABLE IF NOT EXISTS prompt_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, prompt_id INTEGER, version INTEGER, template TEXT,
  variables TEXT, model TEXT, notes TEXT, created_at REAL DEFAULT (strftime('%s','now')),
  UNIQUE(prompt_id, version)
);
CREATE TABLE IF NOT EXISTS prompt_aliases (prompt_id INTEGER, alias TEXT, version INTEGER, PRIMARY KEY(prompt_id, alias));
CREATE TABLE IF NOT EXISTS eval_datasets (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE, items TEXT);
CREATE TABLE IF NOT EXISTS eval_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, prompt_slug TEXT, team_id TEXT, dataset TEXT, config TEXT,
  status TEXT, summary TEXT, created_at REAL DEFAULT (strftime('%s','now'))
);
CREATE TABLE IF NOT EXISTS eval_results (
  run_id INTEGER, variant TEXT, item_idx INTEGER, output TEXT, correct INTEGER,
  latency_ms REAL, cost_micro_inr INTEGER, tokens_in INTEGER, tokens_out INTEGER
);
CREATE TABLE IF NOT EXISTS traces (
  trace_id TEXT PRIMARY KEY, parent_id TEXT, ts REAL, team_id TEXT, key_prefix TEXT, route TEXT,
  policy TEXT, requested_model TEXT, served_model TEXT, provider TEXT, prompt_slug TEXT, prompt_version INTEGER,
  tokens_in INTEGER, tokens_out INTEGER, cost_micro_inr INTEGER, latency_ms REAL, ttft_ms REAL,
  upstream_ms REAL, overhead_ms REAL, cache TEXT, fallback INTEGER, attempts TEXT, status INTEGER,
  error TEXT, stream INTEGER, guardrails TEXT, request_redacted TEXT, response_redacted TEXT,
  experiment TEXT, shadow INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS traces_team_ts ON traces(team_id, ts);
CREATE INDEX IF NOT EXISTS traces_ts ON traces(ts);
CREATE TABLE IF NOT EXISTS provider_spend (provider TEXT PRIMARY KEY, usd REAL);
CREATE TABLE IF NOT EXISTS shadow_results (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, team_id TEXT, primary_model TEXT, shadow_model TEXT,
  primary_latency_ms REAL, shadow_latency_ms REAL, primary_cost INTEGER, shadow_cost INTEGER,
  similarity REAL, primary_output TEXT, shadow_output TEXT
);
"""


class DB:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.lock = threading.RLock()
        self.write_hooks: list = []  # called with the SQL of every write (used by durable.py)
        with self.lock:
            self.conn.executescript(SCHEMA)

    def q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()):
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def x(self, sql: str, args=()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, args)
            rid = cur.lastrowid
        for h in self.write_hooks:
            h(sql)
        return rid

    def many(self, sql: str, rows: list) -> None:
        with self.lock:
            self.conn.execute("BEGIN")
            try:
                self.conn.executemany(sql, rows)
                self.conn.execute("COMMIT")
            except Exception:
                self.conn.execute("ROLLBACK")
                raise


db = DB(settings.db_path)


def jdump(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=str)
