"""Runtime settings, read once from the environment (and an optional .env file)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def _materialise_sa_json() -> None:
    """Hosts like Render pass the service-account key as an env var; write it to a private temp file."""
    raw = os.getenv("VERTEX_SA_JSON", "").strip()
    if raw and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        import tempfile
        path = os.path.join(tempfile.gettempdir(), "vertex-sa.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(raw)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = path


_materialise_sa_json()


def _b(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes", "on")


class Settings:
    enable_eval_hooks = _b("ENABLE_EVAL_HOOKS")
    admin_token = os.getenv("ADMIN_TOKEN", "tomato-admin")
    db_path = os.getenv("TOMATO_DB", str(ROOT / "data" / "tomato.db"))
    redis_url = os.getenv("REDIS_URL", "")
    limiter_backend = os.getenv("LIMITER_BACKEND", "memory")  # memory | redis
    trace_queue = os.getenv("TRACE_QUEUE", "memory")  # memory | redis (needs `python -m tomato.trace_worker`)
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    xai_api_key = os.getenv("XAI_API_KEY", "")
    # thinking models default to this effort unless the caller sets reasoning_effort ("" = provider default)
    default_reasoning_effort = os.getenv("DEFAULT_REASONING_EFFORT", "low")
    # admin API / console / MCP auth. Off for the demo deployment; set ADMIN_AUTH=true to require ADMIN_TOKEN.
    admin_auth = os.getenv("ADMIN_AUTH", "false").lower() in ("1", "true", "yes")
    google_credentials = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
    vertex_spend_cap_usd = float(os.getenv("VERTEX_SPEND_CAP_USD", "70"))
    usd_inr = float(os.getenv("USD_INR", "92.35"))
    mock_upstream_url = os.getenv("MOCK_UPSTREAM_URL", "")  # enables the "mock" provider
    enable_mock_provider = _b("ENABLE_MOCK_PROVIDER")
    # resilience
    upstream_ttft_timeout_s = float(os.getenv("UPSTREAM_TTFT_TIMEOUT_S", "20"))
    upstream_total_timeout_s = float(os.getenv("UPSTREAM_TOTAL_TIMEOUT_S", "90"))
    # whole-request budget across retries + failover (non-stream); keeps worst case under client timeouts
    request_deadline_s = float(os.getenv("REQUEST_DEADLINE_S", "55"))
    # one non-stream attempt may not eat the whole deadline while another model could still answer
    attempt_timeout_s = float(os.getenv("ATTEMPT_TIMEOUT_S", "25"))
    # hedged streams: no first token from the primary by ~its p95 TTFT -> race one backup on another provider
    hedge_enabled = _b("HEDGE_ENABLED", "true")
    hedge_min_ms = float(os.getenv("HEDGE_MIN_MS", "800"))
    hedge_max_ms = float(os.getenv("HEDGE_MAX_MS", "4000"))
    hedge_max_pct = float(os.getenv("HEDGE_MAX_PCT", "10"))  # extra upstream calls, % of streams over 60 s
    hedge_min_per_min = float(os.getenv("HEDGE_MIN_PER_MIN", "6"))  # floor, so a quiet gateway can still hedge
    # identical concurrent requests (same cache namespace + same last turn) share one upstream call
    coalesce = _b("COALESCE", "true")
    # output guardrail: a reply that drifts into a blocked topic is cut with finish_reason=content_filter.
    # potion-base-8M sentence scores: on-topic replies 0.49-0.66, ordinary replies <= 0.21
    output_topic_guard = _b("OUTPUT_TOPIC_GUARD", "true")
    output_topic_threshold = float(os.getenv("OUTPUT_TOPIC_THRESHOLD", "0.45"))
    # C3V cache verifier (tomato/models/c3v.npz): target P(wrong hit | local accept) <= epsilon
    cache_c3v = os.getenv("CACHE_C3V", "true").lower() in ("1", "true", "yes")
    cache_epsilon = float(os.getenv("CACHE_EPSILON", "0.01"))
    # veto on embedding-verified hits: measured on held-out domain pairs, 0.65 cuts wrong hits 11x (422 -> 38)
    # while keeping benign paraphrases (which score 0.69-0.75)
    cache_c3v_veto = float(os.getenv("CACHE_C3V_VETO", "0.65"))
    # cache
    cache_threshold = float(os.getenv("CACHE_THRESHOLD", "0.92"))
    cache_ttl_s = int(os.getenv("CACHE_TTL_S", "3600"))
    cache_verify_with_mrl = _b("CACHE_VERIFY_MRL", "true")
    static_model = os.getenv("STATIC_EMBED_MODEL", "minishlab/potion-base-8M")
    # default team limits when the eval hook omits them
    default_rpm = int(os.getenv("DEFAULT_RPM", "600"))
    default_budget_inr = float(os.getenv("DEFAULT_BUDGET_INR", "500"))


settings = Settings()
