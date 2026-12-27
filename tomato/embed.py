"""Embeddings, in two tiers (the N1/N2/N3 proposals in the README).

Tier 1, static, in-process: model2vec `potion-base-8M` (a distilled static embedding table:
tokenise, look up rows, mean-pool). It takes ~0.1 ms on CPU with no GPU, ONNX or network, and
drives blocked-topic detection plus the first-stage cache search on every request.
Its 256 dims come from PCA, so leading dims carry the most variance; this lets a 64-dim
prefix work as a coarse Matryoshka-style filter before rescoring at 256.

Tier 2, Matryoshka, remote and lazy: Vertex `gemini-embedding-001` (MRL-trained) at
outputDimensionality=768. It's called only when tier 1 already found a plausible cache
candidate, so most cache misses never pay a network embedding call.
"""
import asyncio
import threading
import time
from collections import OrderedDict

import numpy as np

from .config import settings

_model = None
_lock = threading.Lock()


def _load():
    global _model
    with _lock:
        if _model is None:
            from model2vec import StaticModel
            _model = StaticModel.from_pretrained(settings.static_model)
    return _model


def static_ready() -> bool:
    return _model is not None


def static_embed(texts: list[str]) -> np.ndarray:
    m = _load()
    v = np.asarray(m.encode(texts), dtype=np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def static_embed_one(text: str) -> np.ndarray:
    return static_embed([text[:4000]])[0]


def truncate(v: np.ndarray, dims: int) -> np.ndarray:
    """Matryoshka truncation: keep the leading dims, then re-normalise."""
    t = v[..., :dims]
    n = np.linalg.norm(t, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return t / n


# ---------------------------------------------------------------- tier 2: Vertex MRL embedding
MRL_DIMS = 768
_mrl_disabled_until = 0.0
# same text -> same vector: a small LRU spares repeat network calls (Hindi topic check then cache verify of the
# same prompt, repeated prompts, team topic lists). 4096 x 768 float32 ~ 12 MB.
_MRL_LRU: OrderedDict = OrderedDict()
MRL_LRU_MAX = 4096


async def mrl_embed(text: str, dims: int = MRL_DIMS) -> np.ndarray | None:
    vs = await mrl_embed_batch([text], dims)
    return vs[0] if vs else None


async def mrl_embed_batch(texts: list[str], dims: int = MRL_DIMS) -> list | None:
    """gemini-embedding-001 via Vertex; returns None on any failure (callers degrade safely)."""
    global _mrl_disabled_until
    if not settings.cache_verify_with_mrl or not settings.google_credentials:
        return None
    if time.monotonic() < _mrl_disabled_until:
        return None
    from .providers import client, vertex_token
    from .router import spend_cap
    if not spend_cap.allowed("vertex"):
        return None
    keys = [(t[:8000], dims) for t in texts]
    have = {k: _MRL_LRU[k] for k in keys if k in _MRL_LRU}
    for k in have:
        _MRL_LRU.move_to_end(k)
    todo = list(dict.fromkeys(k for k in keys if k not in have))
    if not todo:
        return [have[k] for k in keys]
    texts = [k[0] for k in todo]
    try:
        tok = await vertex_token.token()
        url = (f"https://us-central1-aiplatform.googleapis.com/v1/projects/{vertex_token.project}/locations/us-central1"
               f"/publishers/google/models/gemini-embedding-001:predict")
        r = await client().post(url, headers={"Authorization": f"Bearer {tok}"}, timeout=5.0, json={
            "instances": [{"content": t[:8000], "task_type": "SEMANTIC_SIMILARITY"} for t in texts],
            "parameters": {"outputDimensionality": dims}})
        if r.status_code != 200:
            _mrl_disabled_until = time.monotonic() + 30
            return None
        out = []
        for p in r.json()["predictions"]:
            v = np.asarray(p["embeddings"]["values"], dtype=np.float32)
            out.append(v / (np.linalg.norm(v) or 1.0))
        spend_cap.add("vertex", 0.15 * (sum(len(t) for t in texts) / 4) / 1e6)
        for k, v in zip(todo, out):
            have[k] = _MRL_LRU[k] = v
        while len(_MRL_LRU) > MRL_LRU_MAX:
            _MRL_LRU.popitem(last=False)
        return [have[k] for k in keys]
    except Exception:
        _mrl_disabled_until = time.monotonic() + 30
        return None


async def warmup():
    await asyncio.to_thread(static_embed_one, "warmup")
