"""Generate domain query pairs for the cache-hit verifier (CHV) with Gemini on Vertex.

Stage 1: per category, ask for diverse user queries (Indian food-delivery company, 40 internal teams).
Stage 2: per seed query, ask for paraphrases (same correct answer) and hard negatives (a cached answer
to the seed would be WRONG for them: entity swap, number/ID change, negation, time, comparative, unit...).

Label semantics: label=1 iff the answer to `a` is a correct, complete answer to `b`.
Run: python research/gen_pairs.py  ->  research/data/domain_pairs.jsonl
"""
import asyncio
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tomato.providers import complete  # noqa: E402  (uses the Vertex service account from .env)

OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)
MODEL = "google/gemini-3.5-flash"
SEM = asyncio.Semaphore(int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--conc=")), "8")))
TAG = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tag=")), "")
PER_CAT = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--per-cat=")), "22"))

CATEGORIES = [
    "order status and delivery delays (order IDs like TMT-1234)", "refunds and cancellations with rupee amounts",
    "restaurant and dish search by city/area in India", "menu, ingredients, allergens and veg/non-veg",
    "coupons, offers and promo codes", "payments, UPI, wallets and failed transactions",
    "account, login, address and profile changes", "food safety and hygiene complaints",
    "delivery partner (rider) payouts and shifts", "restaurant partner onboarding and commissions",
    "general knowledge questions asked by employees (geography, science, history)",
    "Indian geography: capitals, states, cities, rivers", "arithmetic and unit conversions",
    "programming and SQL questions from engineers", "analytics questions about metrics and dashboards",
    "HR and leave policy questions", "travel and expense reimbursement policy",
    "time-sensitive questions (today, latest, current, this week)", "comparisons (cheapest, fastest, best, more than)",
    "translation and Hinglish customer messages", "weather, festivals and seasonal demand in Indian cities",
    "nutrition and calories of Indian dishes", "legal/compliance: GST, FSSAI licences",
    "subscription membership (Tomato Gold) benefits and pricing", "customer support macros and tone rewriting",
]

STAGE1 = """You write realistic user queries sent to an internal AI assistant at "Tomato", an Indian food-delivery company.
Category: {cat}
Write {n} diverse queries (variation seed {seed}: avoid the most obvious examples). Mix short and long, formal and casual, some Hinglish (Latin script) where natural,
include concrete Indian entities, numbers, IDs, amounts, dates or places where it fits. No numbering.
Return JSON: {{"queries": ["...", ...]}}"""

STAGE2 = """You build test data for a semantic CACHE of LLM answers. A cached answer to query A is reused for a new query B
only if the correct answer to A is also a fully correct answer to B.

Query A: {q}

Produce:
- "positives": 3 rewrites of A that MUST have exactly the same correct answer (paraphrase, reorder, casual/formal,
  typos, Hinglish, abbreviations). Keep every entity, number, ID, constraint and negation identical in meaning.
- "hard_negatives": 4 queries that look very similar to A (high word overlap) but whose correct answer DIFFERS.
  Use different tricks: swap an entity (city/state/dish/person), change a number/amount/ID/date, add or remove a
  negation, change time scope (today vs yesterday, latest vs first), change comparative/superlative, change unit,
  change who/whose, or add a constraint. Make them subtle.
- "trick": the name of the trick used for each hard negative, same order.
Return JSON: {{"positives": [...], "hard_negatives": [...], "trick": [...]}}"""


JUDGE = """Query A was asked to an assistant, which gave the answer below.
Query A: {a}
Answer to A: {ans}

A different user now asks query B: {b}
Would returning this EXACT answer to the user who asked B be fully correct and complete?
Be strict: a different amount, ID, date, location, entity, negation, time scope, or requested action means false.
Return JSON: {{"reusable": true or false, "reason": "<10 words"}}"""

ANSWER_MODEL = "google/gemini-3.1-flash-lite"


def parse_json(text: str):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


async def ask(prompt: str, temperature: float = 0.9, model: str = MODEL, as_json: bool = True):
    async with SEM:
        for attempt in range(3):
            try:
                body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": 4000}
                if as_json:
                    body["response_format"] = {"type": "json_object"}
                r = await complete("vertex", model, body, set())
                txt = r["choices"][0]["message"]["content"]
                return parse_json(txt) if as_json else txt
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print("fail:", str(e)[:120])
                    return None
                await asyncio.sleep(2 * (attempt + 1))


async def main(per_cat: int = PER_CAT):
    seeds = []
    res = await asyncio.gather(*(ask(STAGE1.format(cat=c, n=per_cat, seed=TAG or "0")) for c in CATEGORIES))
    for c, r in zip(CATEGORIES, res):
        for q in (r or {}).get("queries", [])[:per_cat]:
            if isinstance(q, str) and len(q) > 8:
                seeds.append({"cat": c, "q": q.strip()})
    print("seeds:", len(seeds))
    (OUT / f"seeds{TAG}.json").write_text(json.dumps(seeds, ensure_ascii=False, indent=1), encoding="utf-8")

    res = await asyncio.gather(*(ask(STAGE2.format(q=s["q"]), 0.7) for s in seeds))
    n = 0
    with open(OUT / f"domain_pairs{TAG}.jsonl", "w", encoding="utf-8") as f:
        for s, r in zip(seeds, res):
            if not r:
                continue
            group = s["q"]
            for p in r.get("positives", [])[:3]:
                f.write(json.dumps({"a": s["q"], "b": p, "label": 1, "trick": "paraphrase", "cat": s["cat"], "group": group}, ensure_ascii=False) + "\n")
                n += 1
            tricks = r.get("trick", [])
            for i, h in enumerate(r.get("hard_negatives", [])[:4]):
                f.write(json.dumps({"a": s["q"], "b": h, "label": 0, "trick": tricks[i] if i < len(tricks) else "?",
                                    "cat": s["cat"], "group": group}, ensure_ascii=False) + "\n")
                n += 1
    print("pairs:", n)


async def label():
    """Stage 3: answer-equivalence labels. Answer A once (flash-lite), judge each (A, answer, B) twice at T=0
    with flash; keep pairs where both judgements agree. Writes domain_labeled.jsonl."""
    rows = [json.loads(x) for x in open(OUT / f"domain_pairs{TAG}.jsonl", encoding="utf-8")]
    seeds = sorted({r["a"] for r in rows})
    answers = await asyncio.gather(*(ask(q + "\nAnswer concisely.", 0.0, ANSWER_MODEL, as_json=False) for q in seeds))
    amap = {q: (a or "").strip()[:1200] for q, a in zip(seeds, answers)}
    rows = [r for r in rows if amap.get(r["a"])]
    j1 = await asyncio.gather(*(ask(JUDGE.format(a=r["a"], ans=amap[r["a"]], b=r["b"]), 0.0) for r in rows))
    j2 = await asyncio.gather(*(ask(JUDGE.format(a=r["a"], ans=amap[r["a"]], b=r["b"]), 0.0) for r in rows))
    kept = agree_construct = 0
    with open(OUT / f"domain_labeled{TAG}.jsonl", "w", encoding="utf-8") as f:
        for r, x, y in zip(rows, j1, j2):
            if not x or not y or "reusable" not in x or "reusable" not in y or bool(x["reusable"]) != bool(y["reusable"]):
                continue
            lab = int(bool(x["reusable"]))
            agree_construct += lab == r["label"]
            f.write(json.dumps({**r, "construct_label": r["label"], "label": lab, "answer_a": amap[r["a"]],
                                "reason": x.get("reason", "")}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"labeled {kept}/{len(rows)}; judge agrees with construction on {agree_construct / max(kept, 1):.1%}")


if __name__ == "__main__":
    random.seed(7)
    if "--label" in sys.argv:
        asyncio.run(label())
    else:
        async def both():
            await main()
            await label()
        asyncio.run(both())
