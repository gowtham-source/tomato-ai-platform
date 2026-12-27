"""Train + calibrate + evaluate C3V (Cascade Conformal Cache Verifier).

Run on the research box (CPU is enough):
  python train_c3v.py --data data --out out
Inputs : data/public_pairs.jsonl (PAWS, QQP, MRPC, STS-B), data/domain_labeled.jsonl (Gemini answer-equivalence
         labels, split by seed group), optional data/domain_mrl.npz (gemini-embedding-001 vectors for the
         production-baseline comparison).
Outputs: out/c3v.npz (numpy weights + calibrated thresholds), out/results.json
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from model2vec import StaticModel

import verifier as V  # tomato/verifier.py copied next to this script

torch.set_num_threads(4)
torch.manual_seed(7)
np.random.seed(7)
EPS = np.array([0.005, 0.01, 0.02, 0.05, 0.10])
DELTA = 0.05  # LTT confidence: P(guarantee fails) <= delta
MISS_BUDGET = 0.05  # tau_lo: at most 5% of true hits rejected locally


def bucket(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 100


def split_of(r: dict) -> str:
    src = r.get("src", "domain")
    if src.startswith("paws_"):
        return {"paws_train": "train", "paws_validation": "cal", "paws_test": "test"}[src]
    b = bucket(r.get("group") or r["a"])
    return "train" if b < 70 else ("cal" if b < 85 else "test")


def binom_cdf(k: int, n: int, p: float) -> float:
    # P(X <= k), X ~ Bin(n, p); log-space for stability
    if n == 0:
        return 1.0
    tot, logp, log1p_ = 0.0, math.log(p), math.log1p(-p)
    for i in range(0, k + 1):
        tot += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * logp + (n - i) * log1p_)
    return min(1.0, tot)


GRID = np.round(np.linspace(0.50, 0.995, 34), 4)  # fixed, data-independent threshold grid


def ltt_threshold(scores: np.ndarray, y: np.ndarray, eps: float, delta: float = DELTA) -> float:
    """Learn-Then-Test with a Bonferroni family over a fixed grid: for each tau, H0: P(wrong | s >= tau) > eps
    is rejected iff the binomial p-value P(Bin(n, eps) <= k) <= delta / |grid|. Any rejected tau is valid
    simultaneously; return the laxest (smallest) one, i.e. the most hits with the guarantee intact."""
    ok = []
    for tau in GRID:
        acc = scores >= tau
        n = int(acc.sum())
        if n == 0:
            continue
        k = int((acc & (y == 0)).sum())
        if binom_cdf(k, n, eps) <= delta / len(GRID):
            ok.append(float(tau))
    return min(ok) if ok else 1.0 + 1e-9


def metrics_at(scores, y, tau):
    acc = scores >= tau
    n_acc, n_pos = int(acc.sum()), int((y == 1).sum())
    fh = int((acc & (y == 0)).sum())
    return {"tau": round(float(tau), 4), "accepted": n_acc, "false_hits": fh,
            "false_hit_rate": round(fh / n_acc, 4) if n_acc else 0.0,
            "hit_recall": round(int((acc & (y == 1)).sum()) / n_pos, 4) if n_pos else 0.0}


def auc(scores, y):
    order = np.argsort(scores)
    r = np.empty(len(scores)); r[order] = np.arange(1, len(scores) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--domain-weight", type=float, default=3.0)
    ap.add_argument("--edge-weight", type=float, default=None, help="weight of the targeted edge batch (default: domain weight)")
    ap.add_argument("--public-max", type=int, default=0, help="subsample public pairs (0 = all)")
    args = ap.parse_args()
    D, O = Path(args.data), Path(args.out)
    O.mkdir(exist_ok=True)

    rows = []
    for line in open(D / "public_pairs.jsonl"):
        r = json.loads(line)
        if r["a"] and r["b"]:
            r["w"] = 0.5 if r["src"] == "qqp" else 1.0  # QQP labels are noisy
            rows.append(r)
    if args.public_max and len(rows) > args.public_max:
        rng = np.random.default_rng(7)
        keep = set(rng.choice(len(rows), args.public_max, replace=False).tolist())
        rows = [r for i, r in enumerate(rows) if i in keep or r["src"].startswith("paws_test")]
    dom = []
    for f in sorted(D.glob("domain_labeled*.jsonl")):
        dom += [json.loads(x) for x in open(f, encoding="utf-8")]
    for r in dom:
        r["src"], r["w"] = "domain", args.domain_weight  # small but in-distribution
        if r.get("batch") == "edge" and args.edge_weight is not None:
            r["w"] = args.edge_weight
    rows += dom
    for r in rows:
        r["split"] = split_of(r)
    print({s: sum(1 for r in rows if r["split"] == s) for s in ("train", "cal", "test")}, "domain:", len(dom))

    # ---- embeddings (same static model + normalisation as the gateway hot path)
    sm = StaticModel.from_pretrained("minishlab/potion-base-8M")
    texts = sorted({t for r in rows for t in (r["a"], r["b"])})
    t0 = time.time()
    E = np.asarray(sm.encode(texts, batch_size=2048), dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    idx = {t: i for i, t in enumerate(texts)}
    print(f"embedded {len(texts)} texts in {time.time() - t0:.1f}s")

    # word vectors for residual-token-alignment features (cached: vocabulary repeats a lot)
    wcache = {}
    def wordvec(words):
        miss = [w for w in words if w not in wcache]
        if miss:
            M = np.asarray(sm.encode(miss), dtype=np.float32)
            M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
            wcache.update(zip(miss, M))
        return np.stack([wcache[w] for w in words])
    t0 = time.time()
    X = np.stack([V.pair_features(r["a"], r["b"], E[idx[r["a"]]], E[idx[r["b"]]], wordvec) for r in rows])
    y = np.array([r["label"] for r in rows], dtype=np.float32)
    w = np.array([r["w"] for r in rows], dtype=np.float32)
    sp = np.array([r["split"] for r in rows])
    isdom = np.array([r["src"] == "domain" for r in rows])
    cosv = X[:, 512 + 3]  # static cosine at 256 dims (scalar feature index 3)
    print(f"features {X.shape} in {time.time() - t0:.1f}s")

    tr, ca, te = sp == "train", sp == "cal", sp == "test"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - mu) / sd

    # ---- model: 534 -> 128 -> 1 MLP
    d_in, H = X.shape[1], 128
    net = torch.nn.Sequential(torch.nn.Linear(d_in, H), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(H, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt, wt = map(lambda a: torch.tensor(a), (Xn[tr], y[tr], w[tr]))
    Xc, yc = torch.tensor(Xn[ca]), torch.tensor(y[ca])
    best, best_state, bad = 1e9, None, 0
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(1), yt[b], reduction="none") * wt[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = torch.nn.functional.binary_cross_entropy_with_logits(net(Xc).squeeze(1), yc).item()
        print(f"epoch {ep} cal_loss {vl:.4f}")
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 2:
                break
    net.load_state_dict(best_state); net.eval()

    with torch.no_grad():
        logits = net(torch.tensor(Xn)).squeeze(1).numpy()
    # ---- temperature scaling on the calibration split
    T = 1.0
    best_nll = 1e9
    for t in np.linspace(0.5, 3.0, 51):
        p = 1 / (1 + np.exp(-logits[ca] / t))
        nll = -np.mean(y[ca] * np.log(p + 1e-9) + (1 - y[ca]) * np.log(1 - p + 1e-9))
        if nll < best_nll:
            best_nll, T = nll, float(t)
    s = 1 / (1 + np.exp(-logits / T))

    # ---- LTT calibration on in-distribution (domain) calibration pairs
    dca, dte = ca & isdom, te & isdom
    tau_hi = np.array([ltt_threshold(s[dca], y[dca], e) for e in EPS])
    pos_scores = np.sort(s[dca & (y == 1)])
    tau_lo = float(pos_scores[int(MISS_BUDGET * len(pos_scores))]) if len(pos_scores) else 0.0
    tau_lo = min(tau_lo, float(tau_hi.min()))
    cos_tau = np.array([ltt_threshold(cosv[dca], y[dca], e) for e in EPS])

    res = {"n": {k: int(v.sum()) for k, v in {"train": tr, "cal": ca, "test": te, "domain_cal": dca, "domain_test": dte}.items()},
           "temperature": T, "eps": EPS.tolist(), "delta": DELTA, "tau_hi": tau_hi.tolist(), "tau_lo": tau_lo,
           "auc": {}, "domain_test": {}, "public_test": {}}
    for name, m in (("domain_test", dte), ("paws_test", te & np.array([r["src"] == "paws_test" for r in rows])),
                    ("all_test", te)):
        res["auc"][name] = {"c3v": round(auc(s[m], y[m]), 4), "static_cosine": round(auc(cosv[m], y[m]), 4)}

    # prefiltered population = what actually reaches verification in the gateway (same slot partition is
    # approximated by "no number/ID mismatch"; static cosine >= 0.80 floor)
    slot_ok = (X[:, 512 + 10] == 0) & (X[:, 512 + 12] == 0)
    pre = dte & slot_ok & (cosv >= 0.80)
    res["domain_test_prefiltered_n"] = int(pre.sum())
    for i, e in enumerate(EPS):
        res["domain_test"][f"eps={e}"] = {
            "c3v": metrics_at(s[dte], y[dte], tau_hi[i]),
            "static_cosine_LTT": metrics_at(cosv[dte], y[dte], cos_tau[i]),
        }
    res["domain_test"]["static_cosine_fixed_0.97"] = metrics_at(cosv[dte], y[dte], 0.97)

    def prec_at_recall(sc, yy, rec):
        order = np.argsort(-sc); yy = yy[order]; tp = np.cumsum(yy); P = yy.sum()
        k = int(np.searchsorted(tp, rec * P)) + 1
        return round(float(tp[k - 1] / k), 4) if P else float("nan")
    res["precision_at_recall_domain_test"] = {
        f"recall={rc}": {"c3v": prec_at_recall(s[dte], y[dte], rc), "static_cosine": prec_at_recall(cosv[dte], y[dte], rc)}
        for rc in (0.3, 0.5, 0.7, 0.9)}

    # cascade vs production on the prefiltered population (needs MRL vectors)
    mrl_path = D / "domain_mrl.npz"
    if mrl_path.exists():
        z = np.load(mrl_path, allow_pickle=True)
        mtexts, mvec = list(z["texts"]), z["vecs"]
        midx = {t: i for i, t in enumerate(mtexts)}
        mcos = np.array([float(mvec[midx[r["a"]]] @ mvec[midx[r["b"]]]) if (r["a"] in midx and r["b"] in midx) else np.nan
                         for r in rows])
        ok = pre & ~np.isnan(mcos)
        prod = ok & (mcos >= 0.92)
        yy = y.astype(int)
        def summ(acc, mask):
            n_acc = int((acc & mask).sum()); fh = int((acc & mask & (yy == 0)).sum()); npos = int((mask & (yy == 1)).sum())
            return {"accepted": n_acc, "false_hits": fh, "false_hit_rate": round(fh / n_acc, 4) if n_acc else 0.0,
                    "hit_recall": round(int((acc & mask & (yy == 1)).sum()) / npos, 4) if npos else 0.0}
        okd = dte & ~np.isnan(mcos)
        for rc in (0.3, 0.5, 0.7, 0.9):
            res["precision_at_recall_domain_test"][f"recall={rc}"]["mrl_cosine"] = prec_at_recall(mcos[okd], y[okd], rc)
        res["cascade_prefiltered"] = {"n": int(ok.sum()), "production_static0.80_then_mrl0.92": summ(prod, ok),
                                      "mrl_LTT": {}, "c3v_cascade": {}}
        for i, e in enumerate(EPS):
            mt = ltt_threshold(mcos[dca & ~np.isnan(mcos)], y[dca & ~np.isnan(mcos)], e)
            res["cascade_prefiltered"]["mrl_LTT"][f"eps={e}"] = {**summ(ok & (mcos >= mt), ok), "tau": round(mt, 4)}
            accept = s >= tau_hi[i]
            reject = s < tau_lo
            esc = ~accept & ~reject
            final = ok & (accept | (esc & (mcos >= max(mt, 0.92))))
            r_ = summ(final, ok)
            r_["network_calls_avoided"] = round(1 - int((esc & ok).sum()) / max(int(ok.sum()), 1), 4)
            res["cascade_prefiltered"]["c3v_cascade"][f"eps={e}"] = r_

        # combined rule: MRL >= 0.92 AND c3v >= tau_comb, tau_comb = laxest grid value with empirical precision
        # >= 0.90 on prefiltered domain calibration pairs (no formal guarantee; reported separately)
        okc = dca & slot_ok & (cosv >= 0.80) & ~np.isnan(mcos)
        tau_comb = 1.0 + 1e-9
        for tau in GRID[::-1]:
            acc = okc & (mcos >= 0.92) & (s >= tau)
            if acc.sum() >= 10 and (y[acc] == 1).mean() >= 0.90:
                tau_comb = float(tau)
        res["tau_comb"] = tau_comb
        res["cascade_prefiltered"]["combined_mrl0.92_and_c3v"] = {**summ(ok & (mcos >= 0.92) & (s >= tau_comb), ok),
                                                                 "tau_comb": round(tau_comb, 4)}
        # rejector-only deployment: c3v rejects locally below tau_lo, everything else goes to production rule
        rej = s < tau_lo
        r2 = summ(ok & ~rej & (mcos >= 0.92), ok)
        r2["network_calls_avoided"] = round(int((rej & ok).sum()) / max(int(ok.sum()), 1), 4)
        res["cascade_prefiltered"]["c3v_rejector_then_production"] = r2

    # ---- latency of numpy inference
    W1, b1 = net[0].weight.detach().numpy(), net[0].bias.detach().numpy()
    W2, b2 = net[3].weight.detach().numpy()[0], net[3].bias.detach().numpy()[0]
    np.savez(O / "c3v.npz", mu=mu, sd=sd, W1=W1, b1=b1, W2=W2, b2=np.float32(b2), temp=np.float32(T),
             eps=EPS, tau_hi=tau_hi, tau_lo=np.float32(tau_lo), tau_comb=np.float32(res.get("tau_comb", 1.0)))
    m = V.C3V(O / "c3v.npz")
    r0 = next(r for r in rows if r["split"] == "test")
    u, v = E[idx[r0["a"]]], E[idx[r0["b"]]]
    t0 = time.perf_counter()
    for _ in range(2000):
        m.score(r0["a"], r0["b"], u, v, wordvec)
    res["latency_ms_per_pair_cached_words"] = round((time.perf_counter() - t0) / 2000 * 1000, 4)
    def wv_nocache(words):
        M = np.asarray(sm.encode(words), dtype=np.float32)
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    t0 = time.perf_counter()
    for _ in range(500):
        m.score(r0["a"], r0["b"], u, v, wv_nocache)
    res["latency_ms_per_pair"] = round((time.perf_counter() - t0) / 500 * 1000, 4)
    res["params"] = int(W1.size + b1.size + W2.size + 1)
    res["size_kb"] = round((O / "c3v.npz").stat().st_size / 1024, 1)
    (O / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
