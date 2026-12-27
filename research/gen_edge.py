"""Edge-case pairs for C3V (batch "edge"): targeted minimal pairs for the weak spots found by error analysis.

Error analysis of the shipped C3V on held-out pairs that reach verification (static cosine >= 0.80, same slot
signature) showed two failure modes:
  - lost hits: ~half of true paraphrases scored below the veto (typos, clause reordering, aliases, formats,
    filler words);
  - false hits: close-sibling entity swaps (Pune Station -> Pune Airport, Wednesday -> Monday), an added or
    removed constraint, a changed operation/metric (average -> median, update -> check), a changed output
    format, and flipped direction.
This script asks Gemini for exactly those minimal pairs, in the SAME language and script as the seed (cross-
language pairs are separated by the cache's script partition anyway), then labels them for answer-equivalence
with two different judges (gemini-3.5-flash and gemini-3.1-flash-lite at T=0) and keeps only agreements.

Seeds and their answers are reused from the earlier batches (research/data/domain_labeled*.jsonl), so every new
pair inherits its seed's train/cal/test split: nothing leaks across splits, and no new answers are generated.

Run: python research/gen_edge.py [--seeds=600] [--conc=12]  ->  research/data/domain_labeled_edge.jsonl
"""
import asyncio
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tomato.providers import complete  # noqa: E402  (Vertex service account from .env)

D = Path(__file__).parent / "data"
ARGS = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
N_SEEDS = int(ARGS.get("seeds", "600"))
SEM = asyncio.Semaphore(int(ARGS.get("conc", "12")))
GEN_MODEL, JUDGE_A, JUDGE_B = "google/gemini-3.5-flash", "google/gemini-3.5-flash", "google/gemini-3.1-flash-lite"
# USD per 1M tokens (catalog.py list prices), for the cost log
PRICE = {"google/gemini-3.5-flash": (0.50, 3.00), "google/gemini-3.1-flash-lite": (0.25, 1.50)}
USAGE = defaultdict(lambda: [0, 0])

POS = {
    "typo_noise": "2-3 realistic typos or missing punctuation/capitals; nothing else changes",
    "reorder": "reorder clauses or restructure the sentence; same words and meaning",
    "alias_format": "swap something for an exact equivalent: city alias (Bengaluru/Bangalore, Gurugram/Gurgaon, Mumbai/Bombay), "
                    "state abbreviation (TN/Tamil Nadu), number format (Rs 1,500 / ₹1500 / 1500 rupees), digit vs word "
                    "(2/two), weekday or month abbreviation (Wed/Wednesday); if nothing applies, use a precise synonym",
    "filler_register": "add or drop filler and politeness (pls, kindly, hey, bhai, quick question), or switch casual/formal",
}
NEG = {
    "sibling_entity": "swap ONE entity for a close sibling of the same type: nearby area or landmark, adjacent weekday or "
                      "month, sister brand, similar dish, neighbouring state, a different but similar ID",
    "constraint_delta": "add or remove ONE qualifier/constraint (veg only, near me, under Rs 200, with filter coffee, for 2 people)",
    "operation_change": "keep the subject, change the requested operation or metric (average->median, update->check status, "
                        "list->count, explain->translate, refund->cashback, sum->max)",
    "format_change": "keep the topic, change the requested answer format or length (one word vs detailed steps, JSON vs prose, "
                     "a table, in Hindi, a 3-line summary)",
    "direction_flip": "flip a direction or role (A to B vs B to A, X more than Y vs Y more than X, who pays whom, from vs to); "
                      "if no direction exists, swap the asker's role (customer vs rider vs restaurant)",
}

GEN = """You build test data for a semantic CACHE of LLM answers: a cached answer to query A is reused for query B
only if the correct answer to A is ALSO a fully correct answer to B.

Query A: {q}

Write minimal variants of A. Stay in exactly the same language, script and mix as A (Hinglish stays Hinglish,
English stays English). Keep each variant as close to A as possible: change only what the instruction says.

positives (the correct answer must stay EXACTLY the same):
{pos}

negatives (looks almost identical, but the correct answer must be DIFFERENT):
{neg}

Return JSON: {{"positives": {{{pos_keys}}}, "negatives": {{{neg_keys}}}}}"""

JUDGE = """Query A was asked to an assistant, which gave the answer below.
Query A: {a}
Answer to A: {ans}

A different user now asks query B: {b}
Would returning this EXACT answer to the user who asked B be fully correct and complete?
Be strict: a different amount, ID, date, location, entity, negation, time scope, requested action, metric,
output format or direction means false. Spelling, word order and politeness differences alone do not.
Return JSON: {{"reusable": true or false, "reason": "<10 words"}}"""


def parse_json(text: str):
    m = re.search(r"\{.*\}", text.strip(), re.S)
    return json.loads(m.group(0) if m else text)


async def ask(prompt: str, model: str, temperature: float):
    async with SEM:
        for attempt in range(3):
            try:
                body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature,
                        "max_tokens": 3000, "response_format": {"type": "json_object"}}
                r = await complete("vertex", model, body, set(), timeout=90)
                u = r.get("usage") or {}
                USAGE[model][0] += int(u.get("prompt_tokens") or 0)
                USAGE[model][1] += int(u.get("completion_tokens") or 0)
                return parse_json(r["choices"][0]["message"]["content"])
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print("fail:", str(e)[:100])
                    return None
                await asyncio.sleep(2 * (attempt + 1))


def cost() -> float:
    return sum((i * PRICE[m][0] + o * PRICE[m][1]) / 1e6 for m, (i, o) in USAGE.items())


async def main():
    t0 = time.time()
    rows = []
    for f in sorted(D.glob("domain_labeled*.jsonl")):
        if "edge" not in f.name:
            rows += [json.loads(x) for x in open(f, encoding="utf-8")]
    answers = {}
    for r in rows:
        answers.setdefault(r["a"], (r["answer_a"], r["cat"]))
    # time-sensitive queries are never cached (is_temporal), so they add nothing here
    pool = [(q, a, c) for q, (a, c) in answers.items() if not c.startswith("time-sensitive")]
    random.Random(11).shuffle(pool)
    seeds = pool[:N_SEEDS]
    print(f"seeds {len(seeds)} of {len(pool)}")

    pos_txt = "\n".join(f'- "{k}": {v}' for k, v in POS.items())
    neg_txt = "\n".join(f'- "{k}": {v}' for k, v in NEG.items())
    keys = lambda d: ", ".join(f'"{k}": "..."' for k in d)
    gens = await asyncio.gather(*(ask(GEN.format(q=q, pos=pos_txt, neg=neg_txt, pos_keys=keys(POS), neg_keys=keys(NEG)),
                                      GEN_MODEL, 0.7) for q, _, _ in seeds))
    pairs = []
    for (q, ans, cat), g in zip(seeds, gens):
        if not isinstance(g, dict):
            continue
        for lab, fam in ((1, POS), (0, NEG)):
            block = g.get("positives" if lab else "negatives") or {}
            for k in fam:
                b = block.get(k) if isinstance(block, dict) else None
                if isinstance(b, str) and len(b) > 5 and b.strip() != q.strip():
                    pairs.append({"a": q, "b": b.strip(), "construct_label": lab, "trick": k, "cat": cat,
                                  "group": q, "answer_a": ans, "batch": "edge"})
    print(f"generated {len(pairs)} pairs  (${cost():.2f} so far, {time.time() - t0:.0f}s)")

    ja = await asyncio.gather(*(ask(JUDGE.format(a=p["a"], ans=p["answer_a"], b=p["b"]), JUDGE_A, 0.0) for p in pairs))
    jb = await asyncio.gather(*(ask(JUDGE.format(a=p["a"], ans=p["answer_a"], b=p["b"]), JUDGE_B, 0.0) for p in pairs))
    kept, agree = 0, 0
    per = defaultdict(lambda: [0, 0])
    with open(D / "domain_labeled_edge.jsonl", "w", encoding="utf-8") as f:
        for p, x, y in zip(pairs, ja, jb):
            per[p["trick"]][1] += 1
            if not (isinstance(x, dict) and isinstance(y, dict) and "reusable" in x and "reusable" in y):
                continue
            if bool(x["reusable"]) != bool(y["reusable"]):
                continue  # judges disagree: ambiguous, drop
            lab = int(bool(x["reusable"]))
            agree += lab == p["construct_label"]
            per[p["trick"]][0] += 1
            f.write(json.dumps({**p, "label": lab, "reason": x.get("reason", "")}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"labeled {kept}/{len(pairs)}; judges agree with construction on {agree / max(kept, 1):.1%}")
    print("kept per family:", {k: f"{a}/{n}" for k, (a, n) in per.items()})
    print("usage:", {m: {"in": i, "out": o} for m, (i, o) in USAGE.items()}, f"cost ${cost():.2f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
