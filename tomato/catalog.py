"""Provider and model catalog.

A *provider* is a failure domain (endpoint + credentials + quota). A *model* is a
public name that can be served by one or more (provider, upstream_model) deployments,
so the same model can fail over across providers (e.g. Vertex <-> AI Studio).

Prices are USD per 1M tokens (list-price estimates, Dec 2026; verify before billing use).
Everything internal is accounted in integer micro-INR.
"""
from dataclasses import dataclass, field

from .config import settings


@dataclass(frozen=True)
class Deployment:
    provider: str
    upstream_model: str


@dataclass
class Model:
    name: str
    vendor: str
    price_in: float  # USD / 1M input tokens
    price_out: float  # USD / 1M output tokens
    quality: int  # 0-100 prior, refreshed by eval runs
    deployments: list = field(default_factory=list)
    tools: bool = True
    json_schema: bool = True
    prior_ttft_ms: float = 800.0


MODELS: dict[str, Model] = {}


def _m(name, vendor, pin, pout, q, deps, ttft=800.0, tools=True):
    MODELS[name] = Model(name, vendor, pin, pout, q, [Deployment(p, u) for p, u in deps], tools=tools, prior_ttft_ms=ttft)


# Google Gemini: served by Vertex (global) and AI Studio -> cross-provider redundancy for the same model
_m("gemini-3.1-flash-lite", "google", 0.25, 1.50, 70, [("vertex", "google/gemini-3.1-flash-lite"), ("gemini", "gemini-3.1-flash-lite")], 600)
_m("gemini-3.5-flash-lite", "google", 0.30, 2.50, 74, [("vertex", "google/gemini-3.5-flash-lite"), ("gemini", "gemini-3.5-flash-lite")], 650)
_m("gemini-2.5-flash", "google", 0.30, 2.50, 80, [("vertex", "google/gemini-2.5-flash"), ("gemini", "gemini-2.5-flash")], 900)
_m("gemini-3.5-flash", "google", 0.50, 3.00, 85, [("vertex", "google/gemini-3.5-flash"), ("gemini", "gemini-3.5-flash")], 1000)
_m("gemini-3.8-flash", "google", 0.75, 3.75, 90, [("vertex", "google/gemini-3.8-flash"), ("gemini", "gemini-3.8-flash")], 1500)
_m("gemini-3.1-pro-preview", "google", 2.00, 12.00, 95, [("vertex", "google/gemini-3.1-pro-preview")], 2500)
# Open-weight models from other vendors, served through Vertex Model-as-a-Service (separate endpoint pool)
_m("gpt-oss-120b", "openai", 0.15, 0.60, 78, [("vertex-maas", "openai/gpt-oss-120b-maas")], 500)
_m("gemma-4-26b", "google-open", 0.10, 0.40, 65, [("vertex-maas", "google/gemma-4-26b-a4b-it-maas"), ("gemini", "gemma-4-26b-a4b-it")], 500)
# xAI Grok: native xAI API, with Vertex partner-model MaaS as a second failure domain for grok-4.20
_m("grok-4.20", "xai", 2.00, 6.00, 88, [("xai", "grok-4.20-non-reasoning"), ("vertex-maas", "xai/grok-4.20-non-reasoning")], 1000)
_m("grok-4.1-fast", "xai", 0.20, 0.50, 80, [("xai", "grok-4.1-fast-non-reasoning")], 500)
# deterministic local upstream for load tests (zero cost)
_m("mock-fast", "mock", 0.0, 0.0, 10, [("mock", "mock-fast")], 50)

# Route-policy candidate pools (ordered tie-breaks; the router re-ranks them per request)
POLICY_POOLS = {
    "cheapest": ["gemma-4-26b", "gpt-oss-120b", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash"],
    "fastest": ["gpt-oss-120b", "grok-4.1-fast", "gemini-3.1-flash-lite", "gemma-4-26b", "gemini-3.5-flash-lite", "gemini-2.5-flash"],
    "best_quality": ["gemini-3.8-flash", "gemini-3.5-flash", "grok-4.20", "gpt-oss-120b", "gemini-2.5-flash", "gemini-3.1-flash-lite"],
}


def provider_configured(name: str) -> bool:
    if name in ("vertex", "vertex-maas"):
        return bool(settings.google_credentials)
    if name == "gemini":
        return bool(settings.gemini_api_key)
    if name == "xai":
        return bool(settings.xai_api_key)
    if name == "mock":
        return bool(settings.mock_upstream_url) or settings.enable_mock_provider
    return False


ALL_PROVIDERS = ["vertex", "vertex-maas", "xai", "gemini", "mock"]


def micro_inr(model: Model, tokens_in: int, tokens_out: int, cached_in: int = 0) -> int:
    """Exact integer micro-INR cost. Cached input is billed at 25% (provider cache discount)."""
    usd = ((tokens_in - cached_in) * model.price_in + cached_in * model.price_in * 0.25 + tokens_out * model.price_out) / 1e6
    return int(round(usd * settings.usd_inr * 1_000_000))


def usd_cost(model: Model, tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * model.price_in + tokens_out * model.price_out) / 1e6
