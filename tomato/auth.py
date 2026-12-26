"""API keys and the in-memory team/key config cache used on the hot path.

Keys look like tmt_<prefix>_<secret>; only SHA-256 hashes are stored. The gateway never
queries the DB per request: it reads an in-process dict refreshed on write (same process)
and re-validated after a short TTL (other processes), so admission is O(1) in memory.
"""
import hashlib
import json
import secrets
import time
import uuid
from dataclasses import dataclass, field

from .config import settings
from .db import db, jdump


@dataclass
class TeamCfg:
    id: str
    name: str
    rpm: int
    budget_micro_inr: int
    token_budget: int
    policy: str
    blocked_topics: list
    cache_enabled: bool
    cache_threshold: float
    cache_ttl_s: int
    shadow_model: str | None
    shadow_pct: float
    ab_split: dict | None = None
    topic_vecs: object = None  # lazily computed static embeddings of blocked topics
    topic_mrl: object = None  # lazily computed multilingual (gemini-embedding) vectors, non-Latin input only


@dataclass
class KeyCfg:
    key_hash: str
    prefix: str
    team_id: str
    rpm: int


_keys: dict[str, tuple[float, KeyCfg | None]] = {}
_teams: dict[str, tuple[float, TeamCfg]] = {}
TTL = 5.0


def hash_key(k: str) -> str:
    return hashlib.sha256(k.encode()).hexdigest()


def create_team(name: str | None = None, rpm: int | None = None, budget_inr: float | None = None,
                blocked_topics: list | None = None, policy: str = "cheapest", token_budget: int | None = None) -> dict:
    tid = "team_" + uuid.uuid4().hex[:10]
    rpm = int(rpm) if rpm is not None else settings.default_rpm
    budget = int(round(float(budget_inr if budget_inr is not None else settings.default_budget_inr) * 1_000_000))
    db.x("INSERT INTO teams(id,name,rpm,budget_micro_inr,token_budget,policy,blocked_topics,cache_threshold,cache_ttl_s)"
         " VALUES(?,?,?,?,?,?,?,?,?)",
         (tid, name or tid, rpm, budget, int(token_budget or 50_000_000), policy, jdump(blocked_topics or []),
          settings.cache_threshold, settings.cache_ttl_s))
    key = create_key(tid)  # no per-key rpm: the key follows the team's rpm, so PATCH rpm takes effect
    return {"team_id": tid, "api_key": key}


def create_key(team_id: str, rpm: int | None = None) -> str:
    prefix = secrets.token_hex(4)
    key = f"tmt_{prefix}_{secrets.token_urlsafe(24)}"
    db.x("INSERT INTO api_keys(key_hash,prefix,team_id,rpm) VALUES(?,?,?,?)", (hash_key(key), prefix, team_id, rpm))
    return key


def invalidate(team_id: str | None = None) -> None:
    if team_id:
        _teams.pop(team_id, None)
    else:
        _teams.clear()
    _keys.clear()


def lookup_key(raw: str) -> KeyCfg | None:
    h = hash_key(raw)
    now = time.monotonic()
    hit = _keys.get(h)
    if hit and now - hit[0] < TTL:
        return hit[1]
    row = db.one("SELECT k.*, t.rpm AS team_rpm FROM api_keys k JOIN teams t ON t.id=k.team_id WHERE key_hash=? AND active=1", (h,))
    cfg = KeyCfg(h, row["prefix"], row["team_id"], row["rpm"] or row["team_rpm"]) if row else None
    if len(_keys) >= 10_000:  # bounded: random invalid keys must not grow memory without limit
        for k in [k for k, (ts, _) in _keys.items() if now - ts >= TTL]:
            del _keys[k]
        if len(_keys) >= 10_000:
            _keys.clear()
    _keys[h] = (now, cfg)
    return cfg


def get_team(team_id: str) -> TeamCfg | None:
    now = time.monotonic()
    hit = _teams.get(team_id)
    if hit and now - hit[0] < TTL:
        return hit[1]
    r = db.one("SELECT * FROM teams WHERE id=?", (team_id,))
    if not r:
        return None
    old = hit[1] if hit else None
    cfg = TeamCfg(
        id=r["id"], name=r["name"], rpm=r["rpm"], budget_micro_inr=r["budget_micro_inr"], token_budget=r["token_budget"],
        policy=r["policy"] or "cheapest", blocked_topics=json.loads(r["blocked_topics"] or "[]"),
        cache_enabled=bool(r["cache_enabled"]), cache_threshold=r["cache_threshold"] or settings.cache_threshold,
        cache_ttl_s=r["cache_ttl_s"] or settings.cache_ttl_s, shadow_model=r["shadow_model"], shadow_pct=r["shadow_pct"] or 0,
        ab_split=json.loads(r["ab_split"]) if r["ab_split"] else None,
    )
    if old is not None and old.blocked_topics == cfg.blocked_topics:
        cfg.topic_vecs, cfg.topic_mrl = old.topic_vecs, old.topic_mrl
    _teams[team_id] = (now, cfg)
    return cfg
