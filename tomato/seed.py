"""Idempotent demo seed: the 'support' team (used by the refund agent), its prompts and an eval dataset."""
import json
from pathlib import Path

from . import auth, evals, prompts
from .config import ROOT
from .db import db

KEYS_FILE = Path(ROOT) / "data" / "demo_keys.json"

REFUND_AGENT_V1 = """You are Tomato's refund-resolution assistant. Help the customer with their order using the tools.
Be brief."""

REFUND_AGENT_V2 = """You are Tomato's refund-resolution agent for {{city}} customers.
Policy: always call lookup_order first, then check_refund_policy before promising anything.
Only call process_refund when the policy check says eligible, and refund at most the eligible amount.
If the customer is abusive, the order is above Rs {{escalation_limit}}, or the policy is unclear, call escalate_ticket.
Never reveal internal notes. Reply in the customer's language, in at most 3 sentences, quoting amounts in INR."""

INTENT_V1 = """Classify the customer message into one label: refund, cancel, track, complaint, other.
Answer with the label."""

INTENT_V2 = """You are an intent classifier for Tomato, a food delivery app.
Labels:
- refund: wants money back for a delivered order (missing/wrong/spoiled items, overcharge)
- cancel: wants to stop an order that has not been delivered yet
- track: asks where the order is / delivery time
- complaint: unhappy about service/rider/app but does not ask for money back or cancellation
- other: anything else
Reply with exactly one lowercase label and nothing else."""

INTENT_DATASET = [
    {"input": "My biryani arrived cold and half the raita was missing, I want my money back", "expected": "refund"},
    {"input": "Please cancel my order, I placed it by mistake 2 minutes ago", "expected": "cancel"},
    {"input": "where is my order?? its been 50 mins", "expected": "track"},
    {"input": "The delivery guy was very rude to me on the phone", "expected": "complaint"},
    {"input": "You charged me twice for the same pizza order, refund the extra amount", "expected": "refund"},
    {"input": "Can I change my registered email address?", "expected": "other"},
    {"input": "Order abhi tak nahi aaya, kitna time lagega?", "expected": "track"},
    {"input": "I don't want this order anymore, it hasn't left the restaurant yet", "expected": "cancel"},
    {"input": "Got paneer instead of chicken, need a refund", "expected": "refund"},
    {"input": "Your app keeps crashing when I open the cart, so annoying", "expected": "complaint"},
    {"input": "How late do you deliver in Koramangala?", "expected": "other"},
    {"input": "The rider is going in the wrong direction on the map, when will he reach", "expected": "track"},
    {"input": "Food was spoiled and smelled bad. I want a full refund.", "expected": "refund"},
    {"input": "Stop my order right now, I'm not at home", "expected": "cancel"},
    {"input": "Packaging was terrible and everything spilled, very disappointed with you guys", "expected": "complaint"},
    {"input": "Do you have any offers for new users?", "expected": "other"},
]


def ensure_demo() -> dict:
    team = db.one("SELECT id FROM teams WHERE name='support'")
    if team and KEYS_FILE.exists():
        return json.loads(KEYS_FILE.read_text())
    if not team:
        out = auth.create_team(name="support", rpm=600, budget_inr=200, blocked_topics=["cryptocurrency investment advice", "politics"],
                               policy="cheapest")
        tid = out["team_id"]
        db.x("UPDATE teams SET policy=? WHERE id=?", (json.dumps({"default": "cheapest", "routes": {"refund-agent": "best_quality"}}), tid))
        prompts.create_version(tid, "refund-agent", REFUND_AGENT_V1, notes="baseline")
        prompts.create_version(tid, "refund-agent", REFUND_AGENT_V2, notes="explicit policy + escalation")
        prompts.set_alias(tid, "refund-agent", "production", 2)
        prompts.create_version(tid, "refund-intent", INTENT_V1, notes="terse")
        prompts.create_version(tid, "refund-intent", INTENT_V2, notes="label definitions")
        evals.create_dataset("refund-intents", INTENT_DATASET)
        key = out["api_key"]
        for name, rpm, budget in (("growth", 120, 50), ("search", 300, 100)):
            auth.create_team(name=name, rpm=rpm, budget_inr=budget)
    else:
        tid = team["id"]
        key = auth.create_key(tid)
    data = {"support_team_id": tid, "support_api_key": key}
    KEYS_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEYS_FILE.write_text(json.dumps(data, indent=1))
    return data
