"""Prompt registry: immutable versions + mutable aliases (production/staging/canary).

Callers reference a prompt with the header `X-Tomato-Prompt: <slug>[:<alias or version>]` (default
alias `production`), and send variables either in the `X-Tomato-Prompt-Vars` header (JSON) or
the body field `prompt_variables`. The gateway renders the template into a system message.
Promotion is one aliases UPDATE plus an in-memory cache invalidation, with no deploy needed. The
semantic-cache namespace includes the resolved version, so v1 answers are never served under v2.
"""
import json
import re
import time

from .db import db, jdump

_cache: dict[tuple, tuple[float, dict | None]] = {}
TTL = 5.0
VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


def create_version(team_id: str, slug: str, template: str, variables: list | None = None,
                   model: str | None = None, notes: str = "") -> dict:
    db.x("INSERT OR IGNORE INTO prompts(team_id, slug) VALUES(?,?)", (team_id, slug))
    p = db.one("SELECT id FROM prompts WHERE team_id=? AND slug=?", (team_id, slug))
    last = db.one("SELECT MAX(version) v FROM prompt_versions WHERE prompt_id=?", (p["id"],))
    v = (last["v"] or 0) + 1
    variables = variables if variables is not None else sorted(set(VAR.findall(template)))
    db.x("INSERT INTO prompt_versions(prompt_id,version,template,variables,model,notes) VALUES(?,?,?,?,?,?)",
         (p["id"], v, template, jdump(variables), model, notes))
    if v == 1:
        set_alias(team_id, slug, "production", 1)
    return {"slug": slug, "version": v, "variables": variables}


def set_alias(team_id: str, slug: str, alias: str, version: int) -> dict:
    p = db.one("SELECT id FROM prompts WHERE team_id=? AND slug=?", (team_id, slug))
    if not p:
        raise KeyError(slug)
    if not db.one("SELECT 1 FROM prompt_versions WHERE prompt_id=? AND version=?", (p["id"], version)):
        raise KeyError(f"{slug} v{version}")
    db.x("INSERT INTO prompt_aliases(prompt_id,alias,version) VALUES(?,?,?) "
         "ON CONFLICT(prompt_id,alias) DO UPDATE SET version=excluded.version", (p["id"], alias, version))
    _cache.clear()
    return {"slug": slug, "alias": alias, "version": version}


def resolve(team_id: str, ref: str) -> dict | None:
    slug, _, sel = ref.partition(":")
    sel = sel or "production"
    key = (team_id, slug, sel)
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and now - hit[0] < TTL:
        return hit[1]
    p = db.one("SELECT id FROM prompts WHERE team_id=? AND slug=?", (team_id, slug))
    row = None
    if p:
        if sel.lstrip("v").isdigit():
            ver = int(sel.lstrip("v"))
        else:
            a = db.one("SELECT version FROM prompt_aliases WHERE prompt_id=? AND alias=?", (p["id"], sel))
            ver = a["version"] if a else None
        if ver is not None:
            row = db.one("SELECT version, template, variables, model FROM prompt_versions WHERE prompt_id=? AND version=?",
                         (p["id"], ver))
            if row:
                row = {**row, "slug": slug, "variables": json.loads(row["variables"] or "[]")}
    _cache[key] = (now, row)
    return row


def render(template: str, variables: dict) -> str:
    missing = [v for v in VAR.findall(template) if v not in variables]
    if missing:
        raise ValueError(f"missing prompt variables: {missing}")
    return VAR.sub(lambda m: str(variables[m.group(1)]), template)


def list_prompts(team_id: str | None = None) -> list[dict]:
    rows = db.q("SELECT p.id, p.team_id, p.slug FROM prompts p" + (" WHERE team_id=?" if team_id else ""),
                (team_id,) if team_id else ())
    for r in rows:
        r["versions"] = db.q("SELECT version, template, variables, model, notes, created_at FROM prompt_versions "
                             "WHERE prompt_id=? ORDER BY version", (r["id"],))
        r["aliases"] = {a["alias"]: a["version"] for a in db.q("SELECT alias, version FROM prompt_aliases WHERE prompt_id=?", (r["id"],))}
    return rows
