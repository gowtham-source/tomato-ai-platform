---
language:
- en
- hi
library_name: numpy
pipeline_tag: text-classification
tags:
- semantic-cache
- llm-gateway
- answer-equivalence
- conformal-prediction
- learn-then-test
- verifier
- cpu
datasets:
- Gowtham25/tomato-cache-equivalence
---

# C3V: Cascade Conformal Cache Verifier

A 70k-parameter model that decides whether an LLM answer cached for query A is safe to serve for query B. It runs
in about 0.3 ms on a CPU, with numpy only. It is the cache verifier of the
[Tomato AI Platform](https://github.com/gowtham-source/tomato-ai-platform) LLM gateway.

## Why it exists

A semantic cache serves a stored answer when a new query "looks close enough", usually measured by embedding
cosine. On the cases that matter, cosine points the wrong way: a paraphrase changes many words, while a harmful
swap changes one.
- *Kerala → Karnataka*, *refund → cancel*, *Monday → Friday*, *Delhi → Mumbai vs Mumbai → Delhi* all keep cosine high.
- On hard near-duplicates, gemini-embedding cosine ≥ 0.92 served a **wrong answer 63%** of the time.

C3V is trained on *answer-equivalence* labels ("is the answer to A correct for B?"), not paraphrase labels.

## Model

- **Input.** Two queries and their static embeddings from
  [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) (256-d, L2-normalised; the same
  vectors the gateway's cache already computes).
- **Features (542-d).**
  - u⊙v and |u−v|.
  - Matryoshka-prefix cosines (32/64/128/256 dims) and the coarse-vs-fine gap.
  - Lexical overlap (word and character trigram Jaccard).
  - Slot-mismatch flags: numbers, IDs, negation, polarity words (cancel/refund/…), question word, script.
  - **Residual token alignment:** embed only the content words that differ between A and B, and measure how well
    each side's leftovers align with the other's. A synonym swap aligns; an entity swap doesn't.
  - **Order agreement** of shared tokens, which catches "A to B" vs "B to A".
- **Network.** MLP 542 → 128 → 1 (ReLU, dropout 0.1), temperature-scaled on the calibration split.
- **Decision (cascade).**
  - score ≥ τ_hi(ε): accept locally. τ_hi is set by **Learn-Then-Test** (binomial tests, Bonferroni over a fixed
    grid), so P(wrong hit | accept) ≤ ε with probability ≥ 1 − δ, *when certifiable* (see limitations).
  - score < τ_lo: reject locally (at most 5% of true hits lost).
  - otherwise: escalate. The gateway then also needs gemini-embedding cosine ≥ 0.92 **and** score ≥ the veto (0.65).
    Under the veto it rejects without the network call.

## Training data

- [`Gowtham25/tomato-cache-equivalence`](https://huggingface.co/datasets/Gowtham25/tomato-cache-equivalence):
  Gemini-generated query pairs, each labelled by two judge passes at temperature 0, agreed pairs only. It includes
  an `edge` batch of targeted minimal pairs from an error analysis of v1.
- Public paraphrase pairs, not re-hosted:
  [PAWS](https://huggingface.co/datasets/google-research-datasets/paws) and GLUE
  [QQP / MRPC / STS-B](https://huggingface.co/datasets/nyu-mll/glue), about 136k pairs. QQP is down-weighted to 0.5
  because its labels are noisy.
- Splits are by seed query (md5 % 100: under 70 train, under 85 calibration, else test), so paraphrases of one
  query never cross splits.

## Results (v2, held-out test split, seed-disjoint)

| AUC | v1 | **v2 (this model)** |
|---|---|---|
| all domain test pairs (3,066) | 0.667 | **0.825** |
| original pairs (1,410) | **0.834** | 0.794 |
| edge-case pairs (1,656) | 0.504 | **0.851** |
| public PAWS test | **0.741** | 0.674 |
| static cosine, for reference (all domain pairs) | 0.478 | 0.478 |

**Under the gateway's cache rule** (same slot signature, gemini-embedding cosine ≥ 0.92, C3V ≥ 0.65), on the 2,383
test pairs that reach verification. The embedding check alone would accept 1,475, of which 736 are wrong.

| | v1: accepted / wrong / true hits kept | **v2** |
|---|---|---|
| all | 324 / 123 (38.0%) / 18.7% | **430 / 52 (12.1%) / 35.2%** |
| original pairs | 124 / 27 (21.8%) / 25.4% | 112 / 24 (21.4%) / 23.0% |
| edge-case pairs | 200 / 96 (48.0%) / 15.0% | **318 / 28 (8.8%) / 41.9%** |

- Wrong answers by edit type (v1 → v2): format change 40 → 0, operation change 22 → 5, direction flip 25 → 11.
- True hits kept: reordered 8 → 83, typos 15 → 53, filler/register 68 → 133, aliases 7 → 19.
- Paid for: about 2 points fewer true hits on the original pairs, and a lower PAWS AUC, because domain data is
  weighted 10× over public pairs. A weight-3 variant kept PAWS at 0.773 but served more wrong answers in-domain.
- Size and speed: 69,633 parameters, 279 KB, about 0.4 ms per pair on one CPU core including the word vectors.
- Calibration: temperature 1.5, τ_lo 0.262. Learn-Then-Test certifies τ_hi = 0.875 at ε = 10% (δ = 0.05). At
  ε ≤ 5% nothing is certifiable, so local accept is off (τ_hi > 1).

## Use

`verifier.py` is self-contained (numpy and `re`). The gateway calls it like this:

```python
import numpy as np
from model2vec import StaticModel
from verifier import C3V

sm = StaticModel.from_pretrained("minishlab/potion-base-8M")

def embed(texts):
    v = np.asarray(sm.encode(texts), dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

c3v = C3V("c3v.npz")
a, b = "What is the capital of Kerala?", "What is the capital of Karnataka?"
u, v = embed([a.lower(), b.lower()])
decision, score = c3v.decide(a, b, u, v, epsilon=0.10, wordvec=embed)  # "accept" | "reject" | "escalate"
serve = decision == "accept" or (decision == "escalate" and score >= 0.65 and your_embedding_cosine >= 0.92)
```

In the gateway, a candidate first has to pass an exact **slot signature** (same numbers, IDs, negation, units,
weekday/month, aggregate words, quoted literals) and static cosine ≥ 0.80 before C3V is asked.

## Limitations

- **Not a stand-alone accept rule at strict error rates.** On this adversarial calibration set, Learn-Then-Test
  certifies a local-accept threshold only at ε = 10%, not at 1–5%. The gateway runs at ε = 1%, so in production
  C3V is a **veto** on top of the embedding check, plus a local reject.
- **Synthetic, LLM-judged labels.** The judges overturned 7–12% of the generator's intended labels (depending on
  the batch). Agreed labels can still be wrong, and both judges are Gemini models.
- **Trade-offs of v2.** Compared with v1 it keeps about 2 points fewer true hits on the original pairs, and its
  public PAWS AUC is lower (0.674 vs 0.741), because domain data is weighted 10× over public pairs.
- **Domain.** Trained on a food-delivery company's apps (orders, refunds, payments, HR, analytics, coding). Other
  domains need their own calibration.
- **Language.** Mostly English and Hinglish; very little Devanagari.
- **Static embeddings only.** It sees words, not deep context. Multi-turn context is handled by the gateway's
  cache namespace, not by C3V.

## Links

- Gateway and training code: [github.com/gowtham-source/tomato-ai-platform](https://github.com/gowtham-source/tomato-ai-platform)
  (`tomato/verifier.py`, `research/train_c3v.py`, `research/gen_edge.py`)
- Write-up: [research/README.md](https://github.com/gowtham-source/tomato-ai-platform/blob/main/research/README.md)
- Findings log: [docs/FINDINGS.md](https://github.com/gowtham-source/tomato-ai-platform/blob/main/docs/FINDINGS.md)
