"""C3V: Cascade Conformal Cache Verifier.

A tiny pairwise model that decides whether a cached answer for query A is safe to serve for
query B, using only what the hot path already has (model2vec static vectors) plus cheap lexical
and slot-mismatch features. Numpy-only inference (~0.05 ms); trained offline (research/train_c3v.py).

Decision (calibrated with Learn-Then-Test on held-out pairs):
  s >= tau_hi -> accept locally   (P(wrong hit | accept) <= epsilon, with confidence 1 - delta)
  s <  tau_lo -> reject locally
  otherwise   -> escalate to the expensive verifier (gemini-embedding MRL cosine)

This module is self-contained (numpy + re only) so the training box can import it unchanged.
"""
import math
import re
from pathlib import Path

import numpy as np

_TOK = re.compile(r"[^\W_]+(?:'[a-z]+)?", re.UNICODE)
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ID = re.compile(r"\b(?=[A-Za-z0-9\-]*\d)[A-Za-z0-9][A-Za-z0-9\-]{3,}\b")
STOP = set("""a an the of and or to in on for about with is are was were be been am do does did i me my we our you your
it its this that these those at by from as can could would should will shall may might please tell what which who
whom whose how when where why kya hai ka ki ke ko se me mein aur ya bhi to""".split())
NEG = {"not", "no", "never", "dont", "don't", "doesnt", "doesn't", "isnt", "isn't", "cannot", "can't", "won't", "wont",
       "without", "didnt", "didn't", "havent", "haven't", "hasnt", "hasn't", "wasnt", "wasn't", "arent", "aren't",
       "couldnt", "couldn't", "shouldnt", "shouldn't", "wouldnt", "wouldn't", "except", "excluding", "avoid", "nor",
       "none", "nahi", "nahin", "mat", "bina", "नहीं", "मत", "बिना"}
QWORDS = {"what", "when", "where", "who", "whom", "whose", "why", "how", "which", "much", "many", "long", "kab", "kahan",
          "kaun", "kyun", "kaise", "kitna", "kitne", "kya"}
POLAR = {"cancel", "refund", "return", "replace", "upgrade", "downgrade", "increase", "decrease", "add", "remove",
         "delete", "enable", "disable", "buy", "sell", "before", "after", "min", "max", "minimum", "maximum", "more",
         "less", "cheap", "cheaper", "cheapest", "costly", "expensive", "best", "worst", "better", "worse", "under",
         "over", "above", "below", "first", "last", "higher", "lower", "highest", "lowest", "most", "least",
         "fastest", "slowest", "veg", "non", "vegan", "jain", "halal", "spicy", "mild", "open", "close", "closed",
         "yesterday", "today", "tomorrow", "start", "stop", "accept", "reject", "send", "receive"}
N_SCALAR = 30


def _toks(t: str) -> list[str]:
    return _TOK.findall(t.lower())


def _jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _grams(t: str, n: int = 3) -> set:
    t = re.sub(r"\s+", " ", t.lower().strip())
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _residual_alignment(ca: set, cb: set, wordvec) -> list[float]:
    """Residual token alignment (RTA): embed only the content words that differ between the two queries and
    measure how well each side's leftovers align with the other's. A synonym swap (cost->price) aligns well;
    an entity/number/intent swap (Kerala->Karnataka, refund->cancel) does not. Bag-level cosine hides this."""
    oa, ob = sorted(ca - cb), sorted(cb - ca)
    if not oa and not ob:
        return [1.0, 1.0, 1.0, 1.0, 0.0]
    if wordvec is None or not oa or not ob:
        return [0.0 if oa else 1.0, 0.0 if oa else 1.0, 0.0 if ob else 1.0, 0.0 if ob else 1.0,
                math.log1p(len(oa) + len(ob))]
    W = wordvec(oa + ob)
    A, B = W[:len(oa)], W[len(oa):]
    S = A @ B.T
    ba, bb = S.max(1), S.max(0)
    unaligned = int((ba < 0.6).sum() + (bb < 0.6).sum())
    return [float(ba.min()), float(ba.mean()), float(bb.min()), float(bb.mean()), math.log1p(unaligned)]


def _order_agreement(ta: list, tb: list) -> float:
    """Kendall-style concordance of the positions of shared content tokens (catches 'A to B' vs 'B to A')."""
    pos_b = {}
    for i, w in enumerate(tb):
        pos_b.setdefault(w, i)
    seq = [pos_b[w] for w in dict.fromkeys(ta) if w in pos_b and w not in STOP]
    if len(seq) < 2:
        return 1.0
    conc = tot = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            tot += 1
            conc += seq[i] < seq[j]
    return conc / tot


def scalar_features(a: str, b: str, u: np.ndarray, v: np.ndarray, wordvec=None) -> np.ndarray:
    ta, tb = _toks(a), _toks(b)
    sa, sb = set(ta), set(tb)
    ca, cb = sa - STOP, sb - STOP
    na, nb = set(n.replace(",", "") for n in _NUM.findall(a)), set(n.replace(",", "") for n in _NUM.findall(b))
    ia = {x.lower() for x in _ID.findall(a) if not x.replace(",", "").isdigit()}
    ib = {x.lower() for x in _ID.findall(b) if not x.replace(",", "").isdigit()}
    capa = {w for w in re.findall(r"\b[A-Z][a-z]{2,}", a)} - {a.split()[0] if a.split() else ""}
    capb = {w for w in re.findall(r"\b[A-Z][a-z]{2,}", b)} - {b.split()[0] if b.split() else ""}
    cos = [float(_unit(u[:d]) @ _unit(v[:d])) for d in (32, 64, 128, 256)]
    la, lb = max(len(ta), 1), max(len(tb), 1)
    f = [
        *cos,
        cos[3] - cos[1],  # Matryoshka gap: fine dims disagreeing with coarse dims
        _jacc(sa, sb), _jacc(ca, cb), _jacc(_grams(a), _grams(b)),
        min(la, lb) / max(la, lb), math.log1p(abs(la - lb)),
        float(na != nb), _jacc(na, nb) if (na or nb) else 1.0,
        float(ia != ib),
        float(bool(sa & NEG) != bool(sb & NEG)),
        float((sa & POLAR) != (sb & POLAR)), len((sa & POLAR) ^ (sb & POLAR)) / 3.0,
        float((sa & QWORDS) != (sb & QWORDS)),
        math.log1p(len(ca ^ cb)),  # content words present on one side only (entity swaps)
        float(capa != capb),
        float(any(ord(c) > 0x24F for c in a) != any(ord(c) > 0x24F for c in b)),
        float(a.strip().lower() == b.strip().lower()),
        float(len(ca ^ cb) == 0),
        *_residual_alignment(ca, cb, wordvec),
        _order_agreement(ta, tb),
        len(ca & cb) / max(len(ca), 1), len(ca & cb) / max(len(cb), 1),
    ]
    return np.asarray(f, dtype=np.float32)


def pair_features(a: str, b: str, u: np.ndarray, v: np.ndarray, wordvec=None) -> np.ndarray:
    """[u*v (256), |u-v| (256), scalars (30)] -> 542-d. `wordvec(list[str]) -> unit vectors` (static model)."""
    return np.concatenate([u * v, np.abs(u - v), scalar_features(a, b, u, v, wordvec)]).astype(np.float32)


class C3V:
    def __init__(self, path: str | Path):
        z = np.load(path, allow_pickle=False)
        self.mu, self.sd = z["mu"], z["sd"]
        self.W1, self.b1, self.W2, self.b2 = z["W1"], z["b1"], z["W2"], z["b2"]
        self.temp = float(z["temp"])
        self.eps = z["eps"]  # candidate epsilons
        self.tau_hi = z["tau_hi"]  # per-epsilon accept thresholds (LTT)
        self.tau_lo = float(z["tau_lo"])  # reject threshold (missed-hit budget)
        # escalated pairs: accept only if the expensive verifier agrees AND s >= tau_comb (precision-tuned)
        self.tau_comb = float(z["tau_comb"]) if "tau_comb" in z.files else 0.0

    def score(self, a: str, b: str, u: np.ndarray, v: np.ndarray, wordvec=None) -> float:
        x = (pair_features(a, b, u, v, wordvec) - self.mu) / self.sd
        h = np.maximum(self.W1 @ x + self.b1, 0.0)
        logit = float(self.W2 @ h + self.b2) / self.temp
        return 1.0 / (1.0 + math.exp(-max(min(logit, 40.0), -40.0)))

    def threshold(self, epsilon: float) -> float:
        i = int(np.argmin(np.abs(self.eps - epsilon)))
        return float(self.tau_hi[i])

    def decide(self, a: str, b: str, u: np.ndarray, v: np.ndarray, epsilon: float = 0.01, wordvec=None) -> tuple[str, float]:
        s = self.score(a, b, u, v, wordvec)
        if s >= self.threshold(epsilon):
            return "accept", s
        if s < self.tau_lo:
            return "reject", s
        return "escalate", s


_model: C3V | None = None
_tried = False


def load(path: str | Path | None = None) -> C3V | None:
    global _model, _tried
    if _model is None and not _tried:
        _tried = True
        p = Path(path) if path else Path(__file__).parent / "models" / "c3v.npz"
        if p.exists():
            try:
                _model = C3V(p)
            except Exception as e:  # noqa: BLE001
                print(f"c3v load failed: {e}")
    return _model
