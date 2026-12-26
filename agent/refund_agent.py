"""Tomato refund-resolution agent (M8): talks to LLMs only through the Tomato gateway.

- Uses the unmodified OpenAI SDK with base_url=<gateway>/v1 and a team API key.
- Prompt comes from the registry (X-Tomato-Prompt: refund-agent -> production alias), with variables.
- Route header X-Tomato-Route: refund-agent -> the team's per-route policy (best_quality).
- Every LLM call in one conversation shares X-Tomato-Trace-Id, so the gateway traces form one tree.
- Tools run against a mock orders DB (SQLite) seeded with Indian orders, including customer PII.
  The gateway redacts that PII before the provider sees it and puts it back in tool arguments.

CLI: python -m agent.refund_agent "My order TMT-1002 had a missing item, refund please" [--chaos vertex]
     python -m agent.refund_agent --demo
"""
import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "orders.db"

ORDERS = [
    # order_id, customer, phone, email, city, restaurant, items, amount_inr, status, delivered_minutes_late, refunded_inr, payment
    ("TMT-1001", "Priya Sharma", "+91 98765 43210", "priya.sharma@example.com", "Bengaluru", "Meghana Foods",
     "Chicken Biryani x2, Raita x1", 640, "delivered", 5, 0, "UPI"),
    ("TMT-1002", "Rahul Verma", "9123456780", "rahul.v@example.com", "Bengaluru", "Truffles",
     "Classic Burger x1, Fries x1, Coke x1", 420, "delivered", 48, 0, "card"),
    ("TMT-1003", "Ananya Iyer", "+91 99887 76655", "ananya.iyer@example.com", "Chennai", "Saravana Bhavan",
     "Masala Dosa x2, Filter Coffee x2", 360, "out_for_delivery", 0, 0, "UPI"),
    ("TMT-1004", "Vikram Singh", "9988001122", "vikram.s@example.com", "Delhi", "Karim's",
     "Mutton Korma x2, Roomali Roti x6, Phirni x2", 2850, "delivered", 12, 0, "card"),
    ("TMT-1005", "Fatima Khan", "+91 90000 11111", "fatima.k@example.com", "Hyderabad", "Paradise",
     "Mutton Biryani x1", 480, "delivered", 0, 480, "wallet"),
]


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS orders(order_id TEXT PRIMARY KEY, customer TEXT, phone TEXT, email TEXT,
                   city TEXT, restaurant TEXT, items TEXT, amount_inr INTEGER, status TEXT, minutes_late INTEGER,
                   refunded_inr INTEGER, payment TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS refunds(id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT, amount_inr INTEGER,
                   method TEXT, ts REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT, notes TEXT, ts REAL)""")
    con.executemany("INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", ORDERS)
    con.commit()
    return con


# ------------------------------------------------------------------------------------ tools
def lookup_order(order_id: str) -> dict:
    con = init_db()
    con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM orders WHERE order_id=?", (order_id.strip().upper(),)).fetchone()
    return dict(r) if r else {"error": f"order {order_id} not found"}


def check_refund_policy(order_id: str, reason: str) -> dict:
    o = lookup_order(order_id)
    if "error" in o:
        return o
    remaining = o["amount_inr"] - o["refunded_inr"]
    reason_l = reason.lower()
    if o["status"] != "delivered":
        return {"eligible": False, "rule": "not_delivered", "advice": "Offer cancellation or tracking instead of a refund."}
    if remaining <= 0:
        return {"eligible": False, "rule": "already_refunded", "advice": "Order was already fully refunded."}
    if o["amount_inr"] > 2000:
        return {"eligible": False, "rule": "high_value", "advice": "Orders above Rs 2000 must be escalated to a human agent."}
    if any(w in reason_l for w in ("missing", "wrong", "spoiled", "stale", "cold", "spilled", "damaged")):
        pct = 1.0 if any(w in reason_l for w in ("spoiled", "wrong", "stale")) else 0.5
        return {"eligible": True, "rule": "quality_issue", "max_refund_inr": int(remaining * pct), "method": "original_payment"}
    if o["minutes_late"] >= 30:
        return {"eligible": True, "rule": "late_delivery", "max_refund_inr": int(remaining * 0.3), "method": "wallet"}
    return {"eligible": False, "rule": "no_policy_match", "advice": "Escalate if the customer insists."}


def process_refund(order_id: str, amount_inr: float, method: str, reason: str = "") -> dict:
    """Server-side enforcement: the policy is re-evaluated here (with the reason the agent checked) and the
    refund is refused unless eligible and within the policy maximum. The model can't skip or exceed it."""
    o = lookup_order(order_id)
    if "error" in o:
        return {"ok": False, "error": o["error"]}
    pol = check_refund_policy(order_id, reason or "")
    if not pol.get("eligible"):
        return {"ok": False, "error": f"not eligible under the refund policy (rule: {pol.get('rule')})",
                "advice": pol.get("advice", "")}
    try:
        amount = float(amount_inr)
    except (TypeError, ValueError):
        return {"ok": False, "error": "amount_inr must be a number"}
    cap = int(pol["max_refund_inr"])
    if not 1 <= amount <= cap:
        return {"ok": False, "error": f"amount must be between 1 and {cap} (policy maximum, rule {pol['rule']})"}
    amt, method = int(amount), pol.get("method", method)
    con = init_db()
    con.execute("INSERT INTO refunds(order_id, amount_inr, method, ts) VALUES(?,?,?,?)", (o["order_id"], amt, method, time.time()))
    con.execute("UPDATE orders SET refunded_inr = refunded_inr + ? WHERE order_id=?", (amt, o["order_id"]))
    con.commit()
    return {"ok": True, "refund_id": f"RF-{uuid.uuid4().hex[:8].upper()}", "amount_inr": amt, "method": method,
            "rule": pol["rule"], "eta": "2-4 business days" if method == "original_payment" else "instant"}


def escalate_ticket(order_id: str, notes: str) -> dict:
    con = init_db()
    cur = con.execute("INSERT INTO tickets(order_id, notes, ts) VALUES(?,?,?)", (order_id, notes, time.time()))
    con.commit()
    return {"ok": True, "ticket_id": f"ESC-{cur.lastrowid:05d}", "sla": "a human agent will call within 2 hours"}


TOOL_IMPLS = {"lookup_order": lookup_order, "check_refund_policy": check_refund_policy,
              "process_refund": process_refund, "escalate_ticket": escalate_ticket}

TOOLS = [
    {"type": "function", "function": {"name": "lookup_order", "description": "Fetch an order by its id (e.g. TMT-1002).",
                                      "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "check_refund_policy", "description": "Check whether an order is eligible for a refund and the maximum amount.",
                                      "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
                                                     "required": ["order_id", "reason"]}}},
    {"type": "function", "function": {"name": "process_refund", "description": "Issue a refund. Only after check_refund_policy says eligible.",
                                      "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "amount_inr": {"type": "number"},
                                                                                      "method": {"type": "string", "enum": ["original_payment", "wallet"]}},
                                                     "required": ["order_id", "amount_inr", "method"]}}},
    {"type": "function", "function": {"name": "escalate_ticket", "description": "Escalate to a human agent with notes.",
                                      "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "notes": {"type": "string"}},
                                                     "required": ["order_id", "notes"]}}},
]


def _api_key() -> str:
    if os.getenv("TOMATO_API_KEY"):
        return os.environ["TOMATO_API_KEY"]
    f = ROOT / "data" / "demo_keys.json"
    return json.loads(f.read_text())["support_api_key"]


async def run_conversation(user_message: str, chaos: str | None = None, base_url: str | None = None,
                           api_key: str | None = None, city: str = "Bengaluru", max_steps: int = 8, on_event=None) -> dict:
    init_db()
    base_url = base_url or os.getenv("GATEWAY_URL") or f"http://127.0.0.1:{os.getenv('PORT', '8080')}"
    conv_id = "agent_" + uuid.uuid4().hex[:16]
    headers = {"X-Tomato-Trace-Id": conv_id, "X-Tomato-Route": "refund-agent", "X-Tomato-Prompt": "refund-agent",
               "X-Tomato-Prompt-Vars": json.dumps({"city": city, "escalation_limit": 2000}),
               "X-Tomato-Session-Id": conv_id}
    if chaos:
        headers["X-Tomato-Chaos"] = f"fail-provider={chaos}"
    client = AsyncOpenAI(base_url=f"{base_url}/v1", api_key=api_key or _api_key(), default_headers=headers, max_retries=0)
    messages = [{"role": "user", "content": user_message}]
    transcript = [{"role": "user", "content": user_message}]
    reasons: dict[str, str] = {}  # order -> reason the agent checked the policy with (run-scoped)
    emit = on_event or (lambda e: None)
    t0 = time.perf_counter()
    for step in range(max_steps):
        stream = await client.chat.completions.create(model="auto", messages=messages, tools=TOOLS, stream=True,
                                                      stream_options={"include_usage": True}, temperature=0.2)
        text, calls, served = "", {}, None
        async for ch in stream:
            served = ch.model or served
            if not ch.choices:
                continue
            d = ch.choices[0].delta
            if d.content:
                text += d.content
                emit({"type": "token", "text": d.content})
            for tc in d.tool_calls or []:
                c = calls.setdefault(tc.index, {"id": tc.id, "name": "", "arguments": ""})
                if tc.id:
                    c["id"] = tc.id
                if tc.function and tc.function.name:
                    c["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    c["arguments"] += tc.function.arguments
        if not calls:
            messages.append({"role": "assistant", "content": text})
            transcript.append({"role": "assistant", "content": text, "model": served})
            break
        messages.append({"role": "assistant", "content": text or None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}} for c in calls.values()]})
        for c in calls.values():
            try:
                args = json.loads(c["arguments"] or "{}")
                if c["name"] == "process_refund":
                    args.pop("reason", None)  # the reason comes from the policy check, never from the model here
                if c["name"] == "check_refund_policy":
                    reasons[str(args.get("order_id", "")).strip().upper()] = str(args.get("reason", ""))
                kw = {"reason": reasons.get(str(args.get("order_id", "")).strip().upper(), "")} \
                    if c["name"] == "process_refund" else {}
                result = TOOL_IMPLS[c["name"]](**args, **kw)
            except Exception as e:
                args, result = c["arguments"], {"error": str(e)}
            transcript.append({"role": "tool", "name": c["name"], "args": args, "result": result, "model": served})
            emit({"type": "tool", "name": c["name"], "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result, ensure_ascii=False)})
    return {"conversation_id": conv_id, "transcript": transcript, "seconds": round(time.perf_counter() - t0, 2)}


DEMO = [
    "Hi, order TMT-1002 arrived 48 minutes late and the fries were cold. I want a refund. My number is 9123456780.",
    "My order TMT-1004 had the wrong korma, I want my money back now!",
    "Where is my dosa order TMT-1003? Can I get a refund?",
]


def _print(res):
    print(f"\n=== conversation {res['conversation_id']} ({res['seconds']}s) ===")
    for t in res["transcript"]:
        if t["role"] == "tool":
            print(f"  [tool {t['name']}] args={t['args']} -> {json.dumps(t['result'], ensure_ascii=False)[:200]}")
        else:
            print(f"  {t['role']}: {t['content']}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message", nargs="?")
    ap.add_argument("--chaos")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    msgs = DEMO if a.demo or not a.message else [a.message]
    for m in msgs:
        _print(await run_conversation(m, chaos=a.chaos))


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
