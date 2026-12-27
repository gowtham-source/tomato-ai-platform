"""Generate the architecture diagrams from one layout spec.

Outputs:
  docs/architecture-gateway.svg, docs/c3v-model.svg   (GitHub + landing page)
  <canvas_root>/project/{Main,C3V}.dc.html             (editable Design canvas artboards)

usage: python docs/diagrams/gen_diagrams.py [canvas_root]
"""
import html
import json
import sys
from pathlib import Path

BG, BAND, BAND_LINE = "#0f1115", "#14171e", "#262b36"
CARD, TEXT, DETAIL, MUTED, ARROW = "#171a21", "#e6e8ee", "#aab2c0", "#8b93a7", "#8b93a7"
KIND = {  # border colour, dashed
    "client": ("#c9d1d9", False), "hot": ("#e5484d", False), "ext": ("#8b93a7", True),
    "state": ("#58a6ff", False), "offline": ("#d29922", False), "result": ("#3fb950", False),
}
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"


class Diagram:
    def __init__(self, name, w, h, title, subtitle):
        self.name, self.w, self.h, self.title, self.subtitle = name, w, h, title, subtitle
        self.bands, self.cards, self.segs, self.labels, self.notes = [], [], [], [], []

    def band(self, x, y, w, h, label, lx=24):
        self.bands.append((x, y, w, h, label, lx))

    def card(self, x, y, w, h, title, lines, kind="hot", diamond=False):
        c = dict(x=x, y=y, w=w, h=h, title=title, lines=lines, kind=kind, diamond=diamond)
        self.cards.append(c)
        return c

    def arrow(self, pts, aria, dashed=False, head=True):
        """pts: polyline; the last point is the target EDGE, the tip stops 1px short."""
        pts = [list(p) for p in pts]
        if head:
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
            if x1 == x2:
                pts[-1][1] += -1 if y2 > y1 else 1
            else:
                pts[-1][0] += -1 if x2 > x1 else 1
        n = len(pts) - 1
        for i in range(n):
            last = i == n - 1
            self.segs.append(dict(a=pts[i], b=pts[i + 1], head=head and last, dashed=dashed,
                                  aria=aria if last else None))

    def label(self, x, y, w, text):
        self.labels.append((x, y, w, text))

    def note(self, x, y, text, size=13, color=MUTED, weight=400):
        self.notes.append((x, y, text, size, color, weight))


# ----------------------------------------------------------------------------------------- layouts
def gateway():
    d = Diagram("architecture-gateway", 1792, 1012, "Tomato AI Platform · gateway architecture",
                "One OpenAI-compatible endpoint for 40 teams. The hot path runs in-process on CPU: "
                "p95 overhead 4.0 ms at 50 concurrent streams.")
    X = [96, 376, 656, 936, 1216, 1496]
    R1, R2, H = 212, 452, 128
    c1, c2 = R1 + H // 2, R2 + H // 2
    d.band(344, 168, 1384, 444, "Hot path · in-process, CPU only")
    d.band(64, 660, 1664, 204, "Control plane & state", lx=168)
    d.card(X[0], R1, 200, R2 + H - R1, "40 teams' apps",
           ["OpenAI SDK, any language", "Refund agent · graders", "Bearer team API key", "",
            "→ /v1/chat/completions", "← JSON or SSE stream"], "client")
    d.card(X[1], R1, 200, H, "Auth & limits", ["API key → team policy", "RPM limit (Redis)",
                                               "INR budget reserved at", "priciest model in chain"])
    d.card(X[2], R1, 200, H, "Input guardrails", ["PII redaction: PAN,", "Aadhaar, UPI, cards,",
                                                  "phones (incl. Hindi)", "Blocked topics refused"])
    d.card(X[3], R1, 200, H, "Semantic cache", ["L1 exact · slots · L2", "C3V veto (≤ 1.3 ms)",
                                                "gemini-embedding verify", "Single-flight dedup"])
    d.card(X[4], R1, 200, H, "Router", ["Team policy or model", "Breaker + Peak-EWMA",
                                        "Failover + chaos header", "Hedged streams (p95)"])
    d.card(X[5], R1, 200, H, "Provider adapters", ["OpenAI wire format", "Tool calls and thought",
                                                   "signatures mapped", "Reasoning effort: low"])
    d.card(X[5], R2, 200, H, "LLM providers", ["Vertex Gemini 3.x", "Vertex MaaS: gpt-oss,",
                                               "Gemma 4, Grok 4.20", "xAI · AI Studio"], "ext")
    d.card(X[4], R2, 200, H, "Output guardrails", ["Blocked-topic check", "JSON schema repair",
                                                   "Tool-call delta index", "PII redacted in traces"])
    d.card(X[3], R2, 200, H, "Settle", ["Spend charged in INR", "Cache write if schema-",
                                        "valid, not time-bound", "Trace emitted"])
    d.card(X[2], R2, 200, H, "Response", ["OpenAI-shaped JSON", "or SSE stream", "X-Tomato-* headers:",
                                          "cost, cache, trace id"])
    R3 = 704
    d.card(X[0], R3, 200, H, "Control-plane API", ["POST /api/eval/team", "GET /api/eval/providers",
                                                   "Teams, keys, policies", "Admin UI · launch page"], "state")
    d.card(X[1], R3, 200, H, "Prompts & evals", ["Versioned templates", "Aliases (production)",
                                                 "Eval runs: models ×", "prompt versions"], "state")
    d.card(X[2], R3, 200, H, "Refund agent", ["POST /api/agent/run", "4 tools on orders DB",
                                              "Calls /v1 like a team", "Prompt v2 from registry"], "state")
    d.card(X[3], R3, 200, H, "Redis", ["RPM + budget counters", "Vertex spend cap ($70)",
                                       "Control-plane mirror:", "keys survive restarts"], "state")
    d.card(X[4], R3, 200, H, "Traces", ["SQLite + Redis stream", "Cost, latency, TTFT,",
                                        "overhead, cache layer", "Dashboards in /admin"], "state")
    d.card(X[5], R3, 200, H, "MCP server", ["POST /mcp · 5 tools", "top_teams_by_spend",
                                            "provider_reliability", "slowest_routes · …"], "state")
    names = ["40 teams' apps", "Auth & limits", "Input guardrails", "Semantic cache", "Router", "Provider adapters"]
    for i in range(5):
        d.arrow([(X[i] + 200, c1), (X[i + 1], c1)], f"From {names[i]} to {names[i + 1]}")
    d.arrow([(X[5] + 100, R1 + H), (X[5] + 100, R2)], "From Provider adapters to LLM providers")
    d.label(X[5] + 112, (R1 + H + R2) // 2 - 8, 88, "HTTPS · SSE")
    back = ["LLM providers", "Output guardrails", "Settle", "Response"]
    for i, j in ((5, 4), (4, 3), (3, 2)):
        d.arrow([(X[i], c2), (X[j] + 200, c2)], f"From {back[5 - i]} to {back[6 - i]}")
    d.arrow([(X[2], c2), (X[0] + 200, c2)], "From Response back to 40 teams' apps")
    d.arrow([(X[3] + 100, R1 + H), (X[3] + 100, R2)], "From Semantic cache to Settle, on a cache hit", dashed=True)
    d.label(X[3] + 112, (R1 + H + R2) // 2 - 8, 152, "hit: no provider call")
    d.arrow([(X[0] + 100, R2 + H), (X[0] + 100, R3)], "From 40 teams' apps to Control-plane API, to get a team key")
    d.label(X[0] + 112, (R2 + H + R3) // 2 - 8, 136, "team + API key")
    d.arrow([(X[3] + 100, R2 + H), (X[3] + 100, R3)], "From Settle to Redis: spend and counters")
    d.label(X[3] + 112, (R2 + H + R3) // 2 - 8, 120, "spend · counters")
    d.arrow([(X[4] + 100, R2 + H), (X[4] + 100, R3)], "From Output guardrails to Traces: redacted trace")
    d.label(X[4] + 112, (R2 + H + R3) // 2 - 8, 112, "redacted trace")
    d.arrow([(X[5], R3 + H // 2), (X[4] + 200, R3 + H // 2)], "From MCP server to Traces: queries")
    d.note(64, 900, "Red: hot-path stage · dashed: external provider · blue: state and control plane", 13)
    d.note(64, 924, "Overhead excluding provider time: p50 0.84 ms · p95 4.0 ms · p99 11.6 ms on 8 vCPU (uvloop), "
           "500/500 streams at 118 req/s. No GPU anywhere; C3V adds 0.3–1.3 ms per cache candidate.", 13)
    return d


def c3v():
    d = Diagram("c3v-model", 2000, 1012, "C3V · Cascade Conformal Cache Verifier",
                "A 70k-parameter model that decides whether a cached answer is safe to reuse. "
                "Runs on CPU in 0.3–1.3 ms, between the static-embedding lookup and the network verifier.")
    d.band(64, 168, 1872, 460, "Online · every cache candidate, CPU")
    d.band(64, 676, 1872, 212, "Offline · training and calibration on a CPU research box")
    FT, FH = [212, 348, 484], 112
    fc = [t + FH // 2 for t in FT]  # 268, 404, 540
    cy = fc[1]
    d.card(96, cy - 68, 200, 136, "Candidate pair", ["cached query A", "incoming query B",
                                                     "same team and slots,", "static cosine ≥ 0.80"], "client")
    d.card(392, FT[0], 280, FH, "Vector interactions", ["u ⊙ v and |u − v| over",
                                                        "256-d static embeddings (512)"])
    d.card(392, FT[1], 280, FH, "Scalar features (30)", ["Matryoshka cosines 32/64/128/256,",
                                                         "lexical overlap, slot mismatches"])
    d.card(392, FT[2], 280, FH, "Residual token alignment", ["embeds only the words that differ;",
                                                             "word-order agreement"])
    d.card(768, cy - 68, 200, 136, "542-d feature vector", ["standardised with the", "training mean and sd"])
    d.card(1064, cy - 68, 240, 136, "MLP 542 → 128 → 1", ["temperature-scaled score s", "69.6k params · 279 KB",
                                                          "0.3–1.3 ms per pair, CPU", "numpy only, no GPU"])
    d.card(1400, cy - 68, 176, 136, "score s", [], "hot", diamond=True)
    d.card(1656, FT[0], 248, FH, "Accept locally", ["s ≥ τ_hi, LTT-certified", "(not certified yet:",
                                                    "needs real traffic)"], "ext")
    d.card(1656, FT[1], 248, FH, "Escalate: middle band", ["gemini-embedding ≥ 0.92", "AND s ≥ 0.65 (veto);",
                                                           "below 0.65: no network call"], "result")
    d.card(1656, FT[2], 248, FH, "Reject locally", ["s < τ_lo = 0.262 → miss", "skips the network call",
                                                    "(~15% of candidates)"], "result")
    # one to many: pair -> 3 feature groups
    d.arrow([(296, cy), (344, cy)], None, head=False)
    d.segs[-1]["plain"] = True
    d.arrow([(344, fc[0]), (344, fc[2])], None, head=False)
    d.segs[-1]["plain"] = True
    for y, n in zip(fc, ["Vector interactions", "Scalar features", "Residual token alignment"]):
        d.arrow([(344, y), (392, y)], f"From Candidate pair to {n}")
    # many to one: features -> vector
    for y in fc:
        d.arrow([(672, y), (720, y)], None, head=False)
        d.segs[-1]["plain"] = True
    d.arrow([(720, fc[0]), (720, fc[2])], None, head=False)
    d.segs[-1]["plain"] = True
    d.arrow([(720, cy), (768, cy)], "From the three feature groups to the 542-d feature vector")
    d.arrow([(968, cy), (1064, cy)], "From feature vector to MLP")
    d.arrow([(1304, cy), (1400, cy)], "From MLP to score s")
    d.arrow([(1488, cy - 68), (1488, fc[0]), (1656, fc[0])], "From score s to Accept locally, if s ≥ τ_hi")
    d.label(1536, fc[0] - 28, 72, "s ≥ τ_hi")
    d.arrow([(1576, cy), (1656, cy)], "From score s to Escalate, in the middle band")
    d.label(1584, cy - 28, 64, "between")
    d.arrow([(1488, cy + 68), (1488, fc[2]), (1656, fc[2])], "From score s to Reject locally, if s < τ_lo")
    d.label(1536, fc[2] + 12, 72, "s < τ_lo")
    T = 720
    d.card(96, T, 280, 136, "Training data", ["21,900 Gemini-judged pairs,", "11,705 of them edge cases:", "is A's answer right for B?",
                                              "+ 136k public (PAWS, QQP, …)"], "offline")
    d.card(472, T, 200, 136, "Group split", ["70 / 15 / 15 by seed;", "paraphrases of one query",
                                             "never cross splits"], "offline")
    d.card(768, T, 200, 136, "Train", ["AdamW, early stopping", "domain weight × 10", "temperature scaling"], "offline")
    d.card(1064, T, 240, 136, "Calibrate (LTT)", ["Clopper-Pearson tests +", "Bonferroni over a grid",
                                                  "→ τ_hi, τ_lo and veto", "shipped as c3v.npz"], "offline")
    d.card(1400, T, 504, 136, "Held-out results, v2 (3,066 domain pairs)",
           ["Wrong cache answers: 736 → 52 (14× fewer)", "vs v1: 123 → 52 wrong, 1.9× the true hits kept",
            "AUC 0.825 (edge cases 0.851) · static cosine 0.478"], "result")
    for a, b, n1, n2 in ((376, 472, "Training data", "Group split"), (672, 768, "Group split", "Train"),
                         (968, 1064, "Train", "Calibrate"), (1304, 1400, "Calibrate", "Held-out results")):
        d.arrow([(a, T + 68), (b, T + 68)], f"From {n1} to {n2}")
    d.arrow([(1184, T), (1184, cy + 68)], "From Calibrate to MLP: weights and thresholds", dashed=True)
    d.label(1196, 588, 160, "weights + thresholds")
    d.note(64, 924, "Labels are answer-equivalence, not paraphrase: two Gemini judge passes must agree. "
           "Full method and the negative result: research/README.md", 13)
    return d


# --------------------------------------------------------------------------------------- renderers
def esc(s):
    return html.escape(s, quote=True)


def svg_file(d):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{d.w}" height="{d.h}" viewBox="0 0 {d.w} {d.h}" '
         f'font-family="{esc(FONT)}" role="img" aria-label="{esc(d.title)}">',
         f'<title>{esc(d.title)}</title>',
         '<defs><marker id="h" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" overflow="visible">'
         f'<path d="M0 0 L4 2 L0 4 Z" fill="{ARROW}"/></marker></defs>',
         f'<rect width="{d.w}" height="{d.h}" fill="{BG}"/>',
         f'<text x="64" y="94" font-size="30" font-weight="700" fill="{TEXT}">{esc(d.title)}</text>',
         f'<text x="64" y="130" font-size="15" fill="{MUTED}">{esc(d.subtitle)}</text>']
    for x, y, w, h, lab, lx in d.bands:
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{BAND}" stroke="{BAND_LINE}"/>')
        o.append(f'<text x="{x + lx}" y="{y + 28}" font-size="12" font-weight="700" letter-spacing="1" '
                 f'fill="{MUTED}">{esc(lab.upper())}</text>')
    for s in d.segs:
        (x1, y1), (x2, y2) = s["a"], s["b"]
        if s["head"]:  # path stops 4px short of the tip, under the head
            if x1 == x2:
                y2 += -4 if y2 > y1 else 4
            else:
                x2 += -4 if x2 > x1 else 4
        dash = ' stroke-dasharray="6 6"' if s["dashed"] else ""
        mk = ' marker-end="url(#h)"' if s["head"] else ""
        o.append(f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{ARROW}" stroke-width="2" fill="none" '
                 f'stroke-linecap="round"{dash}{mk}/>')
    for c in d.cards:
        col, dashed = KIND[c["kind"]]
        if c["diamond"]:
            x, y, w, h = c["x"], c["y"], c["w"], c["h"]
            o.append(f'<polygon points="{x + w / 2},{y} {x + w},{y + h / 2} {x + w / 2},{y + h} {x},{y + h / 2}" '
                     f'fill="#c9303a"/>')
            o.append(f'<text x="{x + w / 2}" y="{y + h / 2 + 5}" font-size="15" font-weight="700" fill="#ffffff" '
                     f'text-anchor="middle">{esc(c["title"])}</text>')
            continue
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        o.append(f'<rect x="{c["x"]}" y="{c["y"]}" width="{c["w"]}" height="{c["h"]}" rx="10" fill="{CARD}" '
                 f'stroke="{col}" stroke-width="1.5"{dash}/>')
        block = 20 + 18 * len(c["lines"])
        top = c["y"] + (c["h"] - block) / 2
        o.append(f'<text x="{c["x"] + 16}" y="{top + 15:.0f}" font-size="15" font-weight="700" '
                 f'fill="{TEXT}">{esc(c["title"])}</text>')
        for i, ln in enumerate(c["lines"]):
            o.append(f'<text x="{c["x"] + 16}" y="{top + 20 + 18 * i + 13:.0f}" font-size="13" '
                     f'fill="{DETAIL}">{esc(ln)}</text>')
    for x, y, w, t in d.labels:
        o.append(f'<text x="{x + w / 2}" y="{y + 12}" font-size="13" fill="{MUTED}" text-anchor="middle">{esc(t)}</text>')
    for x, y, t, size, color, weight in d.notes:
        o.append(f'<text x="{x}" y="{y + 13}" font-size="{size}" font-weight="{weight}" fill="{color}">{esc(t)}</text>')
    o.append("</svg>")
    return "\n".join(o)


def dc_file(d, page_title):
    mk = [0]
    out = []

    def seg_svg(s):
        (x1, y1), (x2, y2) = s["a"], s["b"]
        hh = 4 if s["head"] else 0
        style_extra = "; stroke-dasharray: 6 6" if s["dashed"] else ""
        if y1 == y2:
            x, n = min(x1, x2), abs(x2 - x1)
            box = f"left: {x}px; top: {y1 - 4}px; width: {n}px; height: 8px"
            wa, ha = n, 8
            path = f"M 0 4 L {n - hh} 4" if x2 > x1 else f"M {n} 4 L {hh} 4"
        else:
            y, n = min(y1, y2), abs(y2 - y1)
            box = f"left: {x1 - 4}px; top: {y}px; width: 8px; height: {n}px"
            wa, ha = 8, n
            path = f"M 4 0 L 4 {n - hh}" if y2 > y1 else f"M 4 {n} L 4 {hh}"
        if s.get("aria"):
            acc = f'role="img" aria-label="{esc(s["aria"])}"'
        else:
            acc = 'aria-hidden="true"'
        defs, me = "", ""
        if s["head"]:
            mk[0] += 1
            mid = f"dc-arrow-head-filled-{mk[0]}"
            defs = (f'<defs><marker id="{mid}" orient="auto" markerWidth="5" markerHeight="5" refX="2" refY="2" '
                    f'overflow="visible"><path d="M0 0 L4 2 L0 4 Z" fill="{ARROW}" stroke="none" '
                    f'style="stroke: none; fill: {ARROW}; fill: context-stroke"/></marker></defs>')
            me = f' marker-end="url(#{mid})"'
        return (f'<svg {acc} width="{wa}" height="{ha}" viewBox="0 0 {wa} {ha}" preserveAspectRatio="none" '
                f'style="position: absolute; {box}; overflow: visible; fill: none; stroke: {ARROW}; stroke-width: 2; '
                f'stroke-linecap: round; stroke-linejoin: round{style_extra}">{defs}<path d="{path}"{me}></path></svg>')

    for x, y, w, h, lab, lx in d.bands:
        out.append(f'<div style="position: absolute; left: {x}px; top: {y}px; width: {w}px; height: {h}px; '
                   f'box-sizing: border-box; background: {BAND}; border: 1px solid {BAND_LINE}; border-radius: 14px"></div>')
    for s in d.segs:
        out.append(seg_svg(s))
    for c in d.cards:
        col, dashed = KIND[c["kind"]]
        if c["diamond"]:
            out.append(f'<div style="position: absolute; left: {c["x"]}px; top: {c["y"]}px; width: {c["w"]}px; '
                       f'height: {c["h"]}px; box-sizing: border-box; display: flex; align-items: center; '
                       f'justify-content: center; text-align: center; background: #c9303a; color: #ffffff; '
                       f'font-size: 15px; font-weight: 700; clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%)">'
                       f'{esc(c["title"])}</div>')
            continue
        body = "<br>".join(esc(l) if l else "&nbsp;" for l in c["lines"])
        out.append(f'<div style="position: absolute; left: {c["x"]}px; top: {c["y"]}px; width: {c["w"]}px; '
                   f'height: {c["h"]}px; box-sizing: border-box; padding: 12px 16px; display: flex; align-items: center; '
                   f'text-align: left; background: {CARD}; border: 1.5px {"dashed" if dashed else "solid"} {col}; '
                   f'border-radius: 10px; font-size: 13px; line-height: 18px; color: {DETAIL}">'
                   f'<span><b style="font-size: 15px; color: {TEXT}">{esc(c["title"])}</b><br>{body}</span></div>')
    out.append(f'<h1 style="position: absolute; left: 64px; top: 64px; margin: 0; font-size: 30px; line-height: 40px; '
               f'font-weight: 700; color: {TEXT}">{esc(d.title)}</h1>')
    out.append(f'<p style="position: absolute; left: 64px; top: 112px; width: {d.w - 128}px; margin: 0; font-size: 15px; '
               f'line-height: 22px; color: {MUTED}">{esc(d.subtitle)}</p>')
    for x, y, w, h, lab, lx in d.bands:
        out.append(f'<div style="position: absolute; left: {x + lx}px; top: {y + 14}px; font-size: 12px; line-height: 16px; '
                   f'font-weight: 700; letter-spacing: 1px; color: {MUTED}">{esc(lab.upper())}</div>')
    for x, y, w, t in d.labels:
        out.append(f'<div style="position: absolute; left: {x}px; top: {y}px; width: {w}px; text-align: center; '
                   f'font-size: 13px; line-height: 16px; color: {MUTED}">{esc(t)}</div>')
    for x, y, t, size, color, weight in d.notes:
        out.append(f'<p style="position: absolute; left: {x}px; top: {y}px; margin: 0; font-size: {size}px; '
                   f'line-height: 18px; font-weight: {weight}; color: {color}">{esc(t)}</p>')
    props = json.dumps({"$preview": {"width": d.w, "height": d.h}})
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(page_title)}</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;700&amp;display=swap" rel="stylesheet">
<style>
body{{margin:0}}
a{{color:#58a6ff}}a:hover{{color:#a5d0ff}}
</style>
</helmet>
<div style="position: relative; width: {d.w}px; height: {d.h}px; background: {BG}; font-family: Inter, 'Segoe UI', system-ui, sans-serif; color: {TEXT}; overflow: hidden">
{chr(10).join(out)}
</div>
</x-dc>
<script type="text/x-dc" data-dc-script data-props='{props}'>
class Component extends DCLogic {{
renderVals() {{
return {{}};
}}
}}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    g, m = gateway(), c3v()
    for d in (g, m):
        s = svg_file(d)
        (repo / "docs" / f"{d.name}.svg").write_text(s, encoding="utf-8")
        (repo / "tomato" / "static" / "assets").mkdir(parents=True, exist_ok=True)
        (repo / "tomato" / "static" / "assets" / f"{d.name}.svg").write_text(s, encoding="utf-8")
    if len(sys.argv) > 1:
        root = Path(sys.argv[1]) / "project"
        root.mkdir(parents=True, exist_ok=True)
        (root / "Main.dc.html").write_text(dc_file(g, "Gateway architecture"), encoding="utf-8")
        (root / "C3V.dc.html").write_text(dc_file(m, "C3V model"), encoding="utf-8")
        canvas = {"v": 3, "createdOnFiles": {"v": 1, "at": "2026-12-23T17:30:00Z"},
                  "title": "Tomato AI Platform architecture diagrams", "launch": {"view": "canvas"}, "pages": [],
                  "boards": {"Main.dc.html": {"x": 0, "y": 0, "w": g.w, "h": g.h, "title": "Gateway architecture"},
                             "C3V.dc.html": {"x": 0, "y": g.h + 120, "w": m.w, "h": m.h, "title": "C3V model"}},
                  "order": ["Main.dc.html", "C3V.dc.html"], "notes": {}, "designSystems": []}
        (root / "canvas.json").write_text(json.dumps(canvas, indent=1), encoding="utf-8")
    print("ok")
