"""Semantic cache built to avoid wrong answers (precision first, hit rate second).

Lookup pipeline (every step is a gate; failing any gate means a miss):
  0. Eligibility: no tools, n<=1, temperature <= 0.5 (or unset), no PII in the request, no
     `Cache-Control: no-cache` header.
  1. Context-anchored namespace (N4): sha256(team, prompt version, requested model/policy,
     response_format, the whole conversation except the last user turn). Only the last
     user turn is matched semantically, so multi-turn collisions can't happen by construction.
  2. L1 exact: sha256 of the normalised last user turn -> 100% precision, ~µs.
  3. Slot-signature partition (N5): numbers, amounts, IDs, negations and polarity verbs are
     canonicalised into a signature. Only entries with the *same* signature are candidates,
     so "refund order 1234" can never match "refund order 5678", and "cancel" never matches "don't cancel".
  4. L2 static search (tier 1, ~0.1 ms): cosine on 256-d static vectors. For large
     namespaces a 64-d Matryoshka prefix runs first, then the top 32 are rescored at 256-d.
  5. Verify (tier 2, lazy, N2): only if static cosine >= STATIC_FLOOR, embed with the
     MRL Gemini model and require cosine >= the team threshold. Without tier 2, a much
     stricter static-only threshold applies.
TTL is fixed at write time and never extended on read, so stale policy answers expire.
Each team's entries live in separate namespaces, so cross-team hits are impossible.
"""
import asyncio
import hashlib
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import embed, verifier
from .config import settings
from .guardrails import message_text

STATIC_FLOOR = 0.80  # tier-1 candidate floor before paying for tier-2 verification
STATIC_ONLY_THRESHOLD = 0.97  # used when tier-2 verification is unavailable
COARSE_DIMS = 64
MAX_PER_NS = 5000

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ID = re.compile(r"\b(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9][A-Za-z0-9\-]{3,}\b")
_NEG = {"not", "no", "never", "dont", "don't", "doesnt", "doesn't", "isnt", "isn't", "cannot", "can't",
        "won't", "wont", "without", "didnt", "didn't", "havent", "haven't", "hasnt", "hasn't", "wasnt", "wasn't",
        "werent", "weren't", "arent", "aren't", "couldnt", "couldn't", "shouldnt", "shouldn't", "wouldnt",
        "wouldn't", "except", "excluding", "avoid", "nor", "none", "nahi", "nahin", "mat", "bina", "नहीं", "मत", "बिना"}
_POLARITY = {"cancel", "refund", "return", "replace", "upgrade", "downgrade", "increase", "decrease",
             "add", "remove", "delete", "enable", "disable", "buy", "sell", "before", "after", "min",
             "max", "minimum", "maximum", "more", "less", "yesterday", "today", "tomorrow",
             "cheap", "cheaper", "cheapest", "costly", "costlier", "expensive", "best", "worst", "better", "worse",
             "under", "over", "above", "below", "first", "last", "higher", "lower", "highest", "lowest", "most",
             "least", "fastest", "slowest", "veg", "non", "nonveg", "vegan", "jain", "halal", "spicy", "mild",
             "start", "stop", "open", "close", "closed", "accept", "reject", "allow", "block", "send", "receive"}
_NUMWORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
             "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "twenty": "20", "thirty": "30",
             "fifty": "50", "hundred": "100", "thousand": "1000", "lakh": "100000", "crore": "10000000",
             "dozen": "12", "half": "0.5", "double": "x2", "triple": "x3"}
_UNITS = {"kg", "g", "gm", "gram", "grams", "mg", "ml", "l", "litre", "liter", "km", "m", "metre", "meter", "mile",
          "miles", "min", "mins", "minute", "minutes", "hr", "hrs", "hour", "hours", "day", "days", "week", "weeks",
          "month", "months", "year", "years", "inr", "usd", "rs", "rupees", "dollars", "percent", "%", "cal", "kcal"}
# answers to these depend on *when* they're asked: never served from cache
_TEMPORAL = {"now", "today", "tonight", "currently", "current", "latest", "live", "right now", "abhi", "aaj",
             "eta", "this week", "this month", "this year", "yesterday", "tomorrow", "recent", "recently",
             "where is my order", "status of my order", "आज", "अभी", "अब"}
_HINGLISH = {"hai", "kya", "mera", "meri", "mujhe", "kaise", "kab", "kitna", "kitne", "chahiye", "karo", "karna",
             "nahi", "kyun", "kahan", "aap", "hum", "wala", "wali", "ho", "gaya", "gayi", "raha", "rahi"}
_WS = re.compile(r"\s+")
# calendar slots: two queries that differ only in the weekday or month never share an answer
_CAL = {**{w: "mon" for w in ("mon", "monday", "somvar", "somwar")},
        **{w: "tue" for w in ("tue", "tues", "tuesday", "mangalvar", "mangalwar")},
        **{w: "wed" for w in ("wed", "weds", "wednesday", "budhvar", "budhwar")},
        **{w: "thu" for w in ("thu", "thur", "thurs", "thursday", "guruvar", "guruwar", "brihaspativar")},
        **{w: "fri" for w in ("fri", "friday", "shukravar", "shukrawar")},
        **{w: "sat" for w in ("sat", "saturday", "shanivar", "shaniwar")},
        **{w: "sun" for w in ("sun", "sunday", "ravivar", "raviwar", "itvaar", "itwar")},
        **{w: w[:3] for w in ("january", "february", "april", "june", "july", "august", "september", "october",
                              "november", "december")},
        **{w: w for w in ("jan", "feb", "apr", "jun", "jul", "aug", "oct", "nov", "dec")}, "sept": "sep", "sep": "sep"}
# "may" and "march" are also a verb; they count as months only next to a number ("25 May", "March 2026")
_CAL_AMBIG = re.compile(r"(?:\d[\d,]*\s*(may|march|mar)\b)|(?:\b(may|march|mar)\s*\d)")
# what is computed: "average delivery time" and "median delivery time" are different answers. Only unambiguous
# words count ("mean" and "std" have everyday meanings; acronyms like AOV/ADT hide "average", so it is left out:
# an average-vs-median swap still differs on "median")
_AGG = {"median": "median", "percentile": "pct", "p50": "p50", "p90": "p90", "p95": "p95", "p99": "p99",
        "variance": "var", "stddev": "std"}


def normalise(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


# literal spans: quoted strings and inline code are matched verbatim (case and spacing are part of the task:
# "Reverse 'Hello World'" vs "Reverse 'hello world'"); an apostrophe inside a word (what's) is not a quote
_LIT = re.compile(r'"([^"\n]{1,300})"|\u201c([^\u201d\n]{1,300})\u201d|\u2018([^\u2019\n]{1,300})\u2019|'
                  r"(?<![A-Za-z0-9])'([^'\n]{1,300})'(?![A-Za-z0-9])|`([^`]{1,2000})`")


def literal_spans(text: str) -> list[str]:
    spans = [next(g for g in m.groups() if g is not None) for m in _LIT.finditer(text)]
    if "```" in text or re.search(r"\n[ \t]+\S", text):
        spans.append(text.strip())  # code / indented block: indentation and case carry meaning
    return spans


def exact_text(text: str) -> str:
    """Key text for exact matching (L1 and single-flight): case/space-folded, plus literal spans verbatim."""
    lits = literal_spans(text)
    return normalise(text) if not lits else normalise(text) + "\x00" + "\x00".join(lits)


def slot_signature(text: str) -> str:
    t = text.lower().replace("₹", " inr ").replace("rs.", " inr ")
    nums = sorted(n.replace(",", "") for n in _NUM.findall(t))
    ids = sorted(i for i in _ID.findall(t) if not i.replace(",", "").replace(".", "").isdigit())
    toks = re.findall(r"[^\W_]+(?:'[a-z]+)?|%", t, re.UNICODE)
    words = set(toks)
    neg = sorted(words & _NEG) or any(w.endswith("n't") for w in words)
    # possessives must not hide a slot word: "yesterday's", "cheapest's" -> "yesterday", "cheapest"
    toks = [w[:-2] if w.endswith("'s") else w for w in toks]
    words = set(toks)
    nums = sorted(nums + [_NUMWORDS[w] for w in toks if w in _NUMWORDS])
    pol = sorted(words & _POLARITY)
    units = sorted(words & _UNITS)
    cal = sorted({_CAL[w] for w in words if w in _CAL} |
                 {(m.group(1) or m.group(2))[:3] for m in _CAL_AMBIG.finditer(t)})
    agg = sorted({_AGG[w] for w in words if w in _AGG})
    lits = literal_spans(text)
    lit = hashlib.sha256("\x00".join(lits).encode()).hexdigest()[:12] if lits else ""
    return json.dumps([nums, ids, bool(neg), pol, units, script_tag(text), cal, agg, lit], separators=(",", ":"))


_ABOVE_LATIN = re.compile(r"[\u0250-\U0010FFFF]")


def script_tag(text: str) -> str:
    """Language/script partition so a Hindi question is never answered from an English cache entry."""
    if _ABOVE_LATIN.search(text):  # only then can the non-Latin share exceed 0; skip the per-character scan otherwise
        letters = [c for c in text if c.isalpha()]
        if letters and sum(1 for c in letters if ord(c) > 0x24F) / len(letters) > 0.2:
            return "indic"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "hinglish" if len(words & _HINGLISH) >= 2 else "latin"


def is_temporal(text: str) -> bool:
    t = " " + normalise(text) + " "
    words = set(re.findall(r"[^\W_]+", t, re.UNICODE))
    return bool(words & _TEMPORAL) or any(" " + p + " " in t for p in _TEMPORAL if " " in p)


@dataclass
class Entry:
    key_exact: str
    sig: str
    static_vec: np.ndarray
    mrl_vec: np.ndarray | None
    response: dict
    expires: float
    model: str
    text: str = ""
    raw: str = ""  # original query text (C3V lexical features are case-aware)
    created: float = field(default_factory=time.time)
    hits: int = 0


@dataclass
class Namespace:
    entries: list = field(default_factory=list)  # insertion order (oldest first)
    exact: dict = field(default_factory=dict)
    by_sig: dict = field(default_factory=dict)  # slot signature -> entries, insertion order
    mats: dict = field(default_factory=dict)  # slot signature -> (static matrix, expiry array), built lazily

    def add(self, e: Entry) -> None:
        self.entries.append(e)
        self.exact[e.key_exact] = e
        self.by_sig.setdefault(e.sig, []).append(e)
        self.mats.pop(e.sig, None)

    def evict_oldest(self) -> None:
        old = self.entries.pop(0)
        if self.exact.get(old.key_exact) is old:
            del self.exact[old.key_exact]
        grp = self.by_sig.get(old.sig) or []
        if grp and grp[0] is old:
            grp.pop(0)
        elif old in grp:
            grp.remove(old)
        if not grp:
            self.by_sig.pop(old.sig, None)
        self.mats.pop(old.sig, None)

    def keep(self, live: list) -> None:
        self.entries = live
        self.exact = {e.key_exact: e for e in live}
        self.by_sig = {}
        for e in live:
            self.by_sig.setdefault(e.sig, []).append(e)
        self.mats = {}

    def matrix(self, sig: str):
        """(stacked static vectors, expiry times, entries) for one slot signature; rebuilt only after a write.
        Replaces np.stack over a Python list on every lookup (7 ms at 5,000 entries -> ~0.1 ms)."""
        m = self.mats.get(sig)
        if m is None:
            grp = self.by_sig.get(sig) or []
            m = self.mats[sig] = (np.stack([x.static_vec for x in grp]) if grp else None,
                                  np.array([x.expires for x in grp], dtype=np.float64), grp)
        return m


class Stats:
    def __init__(self):
        self.c = defaultdict(lambda: defaultdict(int))

    def inc(self, team, k, n=1):
        self.c[team][k] += n

    def snapshot(self, team=None):
        teams = [team] if team else list(self.c)
        out = {}
        for t in teams:
            d = dict(self.c[t])
            look = d.get("lookups", 0)
            hits = d.get("hits_l1", 0) + d.get("hits_l2", 0)
            d["hit_rate"] = round(hits / look, 4) if look else 0.0
            out[t] = d
        return out


class SemanticCache:
    def __init__(self):
        self.ns: dict[str, Namespace] = {}
        self.stats = Stats()
        self._swept = time.time()

    def _sweep(self, now: float) -> None:
        """Drop expired entries and empty namespaces (at most once a minute, O(entries))."""
        if now - self._swept < 60:
            return
        self._swept = now
        for k in list(self.ns):
            n = self.ns[k]
            if any(e.expires <= now for e in n.entries):
                n.keep([e for e in n.entries if e.expires > now])
            if not n.entries:
                del self.ns[k]

    @staticmethod
    def eligible(body: dict, pii_found: bool, no_cache: bool) -> tuple[bool, str]:
        if no_cache:
            return False, "no_cache_header"
        if body.get("tools") or body.get("functions"):
            return False, "tools"
        if (body.get("n") or 1) > 1:
            return False, "n>1"
        t = body.get("temperature")
        if t is not None and t > 0.5:
            return False, "temperature"
        if pii_found:
            return False, "pii"
        msgs = body.get("messages") or []
        if not msgs or msgs[-1].get("role") != "user":
            return False, "last_not_user"
        for m in msgs:  # images/audio/files: the text alone doesn't identify the request
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") not in (None, "text") for p in c):
                return False, "non_text_content"
        if is_temporal(message_text(msgs[-1])):
            return False, "time_sensitive"
        return True, ""

    @staticmethod
    def namespace_key(team: str, body: dict, route_key: str, prompt_ref: str) -> str:
        msgs = body.get("messages") or []
        ctx = [(m.get("role"), message_text(m)) for m in msgs[:-1]]
        gen = [body.get(k) for k in ("max_tokens", "max_completion_tokens", "stop", "seed", "tool_choice", "reasoning_effort")]
        blob = json.dumps([team, route_key, prompt_ref, body.get("response_format"), gen, ctx], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _ns(self, key):
        n = self.ns.get(key)
        if n is None:
            n = self.ns[key] = Namespace()
        return n

    async def lookup(self, team: str, ns_key: str, query: str, threshold: float) -> tuple[dict | None, dict]:
        """Returns (cached_response_or_None, info)."""
        self.stats.inc(team, "lookups")
        info = {"layer": None}
        ns = self.ns.get(ns_key)
        now = time.time()
        qn = normalise(query)
        exact = hashlib.sha256(exact_text(query).encode()).hexdigest()
        if ns is None:
            self.stats.inc(team, "miss")
            return None, info
        e = ns.exact.get(exact)
        if e is not None and e.expires > now:
            e.hits += 1
            self.stats.inc(team, "hits_l1")
            info.update(layer="l1_exact", similarity=1.0)
            return e.response, info
        sig = slot_signature(query)
        mat, exp, grp = ns.matrix(sig)
        alive = exp > now
        n_alive = int(alive.sum())
        if not n_alive:
            if any(x.expires > now for x in ns.entries):
                self.stats.inc(team, "slot_guard_blocks")
            self.stats.inc(team, "miss")
            return None, info
        if n_alive == len(grp):  # usual case: nothing expired, use the cached matrix as is
            same_sig = grp
        else:  # same rows, same order as filtering the live entries first
            same_sig = [x for x, a in zip(grp, alive) if a]
            mat = mat[alive]
        qv = embed.static_embed_one(qn)
        if len(same_sig) > 2048:  # Matryoshka funnel: coarse 64-d prefix, rescore top-32 at full dims
            coarse = embed.truncate(mat, COARSE_DIMS) @ embed.truncate(qv, COARSE_DIMS)
            top = np.argsort(-coarse)[:32]
            scores = mat[top] @ qv
            best_i = int(top[int(np.argmax(scores))])
            best = float(np.max(scores))
        else:
            scores = mat @ qv
            best_i = int(np.argmax(scores))
            best = float(scores[best_i])
        cand = same_sig[best_i]
        info["static_sim"] = round(best, 4)
        if best < STATIC_FLOOR:
            self.stats.inc(team, "miss")
            return None, info
        decision = None
        if best < 0.999 and settings.cache_c3v:
            # C3V: learned, conformally calibrated local verifier. Confident cases are decided in ~0.05 ms;
            # only the ambiguous band pays for the network embedding below.
            v3 = verifier.load()
            if v3 is not None:
                decision, s3 = v3.decide(cand.raw or cand.text, query, cand.static_vec, qv, settings.cache_epsilon,
                                         wordvec=embed.static_embed)
                info.update(c3v=round(s3, 4), c3v_decision=decision)
                self.stats.inc(team, f"c3v_{decision}")
        if best >= 0.999:
            ok, sim, layer = True, best, "l2_static_identical"
        elif decision == "accept":
            ok, sim, layer = True, info["c3v"], "l2_c3v"
        elif decision == "reject":
            ok, sim, layer = False, info["c3v"], "l2_c3v_reject"
        elif decision == "escalate" and info.get("c3v", 1.0) < settings.cache_c3v_veto:
            # below the veto the answer is "no" whatever the network embedding says, so don't pay ~250 ms to ask.
            # (Same decision when the embedding works; safer when it fails: the static fallback is never used.)
            ok, sim, layer = False, info["c3v"], "l2_c3v_veto"
            self.stats.inc(team, "verify_skipped")
        else:
            # lazy tier 2: query and candidate are embedded in one batched call, only now that a
            # near-hit exists; the candidate's MRL vector is then memoised on the entry
            if cand.mrl_vec is None:
                vecs = await embed.mrl_embed_batch([qn, cand.text])
                qm = vecs[0] if vecs else None
                if vecs:
                    cand.mrl_vec = vecs[1]
            else:
                qm = await embed.mrl_embed(qn)
            if qm is not None and cand.mrl_vec is not None:
                sim = float(qm @ cand.mrl_vec)
                ok, layer = sim >= threshold, "l2_mrl_verified"
                info["mrl_sim"] = round(sim, 4)
                if ok and decision == "escalate":  # C3V veto: embedding cosine alone misses entity/number swaps
                    v3m = verifier.load()
                    if v3m is not None and info.get("c3v", 1.0) < settings.cache_c3v_veto:
                        ok, layer = False, "l2_c3v_veto"
            else:
                sim = best
                ok, layer = best >= STATIC_ONLY_THRESHOLD, "l2_static_strict"
        if not ok:
            self.stats.inc(team, "verify_rejects")
            self.stats.inc(team, "miss")
            return None, info
        cand.hits += 1
        self.stats.inc(team, "hits_l2")
        info.update(layer=layer, similarity=round(sim, 4))
        return cand.response, info

    async def store(self, team: str, ns_key: str, query: str, response: dict, ttl_s: int, model: str) -> None:
        qn = normalise(query)
        sv = embed.static_embed_one(qn)  # ~0.1 ms; tier-2 vector is computed lazily on first near-hit
        e = Entry(hashlib.sha256(exact_text(query).encode()).hexdigest(), slot_signature(query), sv, None, response,
                  time.time() + ttl_s, model, text=qn, raw=query)
        self._sweep(time.time())
        ns = self._ns(ns_key)
        ns.add(e)
        if len(ns.entries) > MAX_PER_NS:
            ns.evict_oldest()
        self.stats.inc(team, "writes")

    def purge_team(self, team_id: str) -> None:
        # namespaces are hashed, so purge works through a team prefix index if needed; for the demo, a full reset
        self.ns.clear()


cache = SemanticCache()
