"""gemini-embedding-001 (MRL 768) vectors for every domain text: the production verifier baseline."""
import asyncio, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tomato import embed  # noqa: E402

D = Path(__file__).parent / "data"

async def main():
    files = sorted(D.glob("domain_pairs*.jsonl")) + sorted(D.glob("domain_labeled_edge*.jsonl"))
    rows = [json.loads(x) for f in files for x in open(f, encoding="utf-8")]
    texts = sorted({t for r in rows for t in (r["a"], r["b"])})
    out = {}
    if (D / "domain_mrl.npz").exists():  # incremental: keep vectors already computed
        z = np.load(D / "domain_mrl.npz", allow_pickle=True)
        out = dict(zip(list(z["texts"]), z["vecs"]))
    todo = [t for t in texts if t not in out]
    print(f"{len(texts)} texts, {len(todo)} to embed")
    sem = asyncio.Semaphore(6)
    async def one(batch):
        async with sem:
            for attempt in range(4):
                embed._mrl_disabled_until = 0
                vs = await embed.mrl_embed_batch(batch)
                if vs:
                    out.update(zip(batch, vs)); return
                await asyncio.sleep(2 + 3 * attempt)
            print("failed batch", len(batch))
    await asyncio.gather(*(one(todo[i:i + 20]) for i in range(0, len(todo), 20)))
    keep = [t for t in texts if t in out]
    np.savez(D / "domain_mrl.npz", texts=np.array(keep, dtype=object), vecs=np.stack([out[t] for t in keep]))
    print(f"embedded {len(keep)}/{len(texts)}")

asyncio.run(main())
