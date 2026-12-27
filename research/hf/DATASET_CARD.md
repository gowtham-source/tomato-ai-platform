---
language:
- en
- hi
pretty_name: Tomato cache answer-equivalence pairs
task_categories:
- text-classification
- sentence-similarity
tags:
- semantic-cache
- llm-gateway
- answer-equivalence
- hard-negatives
- synthetic
- hinglish
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
  - split: test
    path: data/test.jsonl
---

# Tomato cache answer-equivalence pairs

Each row is a pair of user queries for an LLM app, plus one label:
**"would the answer cached for query `a` be correct for query `b`?"** (`label` 1 = yes, 0 = no).

This is a different question from paraphrase detection.
- "How do I *cancel* order 4471?" vs "How do I *return* order 4471?" share almost every word but need different answers: label 0.
- "wats the refund window for food orders" vs "How many days do I have to ask for a refund on a food order?" share few words but have the same answer: label 1.

A semantic cache in front of an LLM serves the stored answer when a new query looks close enough. Embedding
similarity gets this wrong in exactly the dangerous direction: one-word swaps (Kerala → Karnataka, refund →
cancel, Monday → Friday) keep cosine high. This dataset is built from those cases.

It was used to train [C3V](https://huggingface.co/Gowtham25/tomato-c3v), the cache verifier in the
[Tomato AI Platform](https://github.com/gowtham-source/tomato-ai-platform) LLM gateway.

## Fields

| field | type | meaning |
|---|---|---|
| `a` | string | the query whose answer is cached |
| `b` | string | the new query |
| `label` | int | 1 if the answer to `a` is also correct for `b`, else 0 (both judges agreed) |
| `family` | string | how `b` was made from `a` (see below) |
| `category` | string | domain of the seed query (food delivery, refunds, travel, banking, coding, …) |
| `batch` | string | `b1`, `b2`, `b3` (general pairs) or `edge` (targeted edge cases) |
| `construct_label` | int | the label the generator intended (−1 if unknown). It disagrees with `label` on about 11% of rows |
| `judge_reason` | string | the judge's one-line reason |
| `answer_a` | string | Gemini's answer to `a`, which the judges compared against `b` |

## Splits

Splits are by **seed query**: `md5(a) % 100`, under 70 → train, under 85 → validation, else test. All variants
of one seed stay in one split, so a model can't pass the test by memorising a paraphrase of a training query.
These are exactly the splits C3V was trained, calibrated and tested on.

| split | rows |
|---|---|
| train | 15,296 |
| validation | 3,538 |
| test | 3,066 |
| **total** | **21,900** (10,529 label 1, 11,371 label 0) |

By batch: `b1` 3,338 · `b2` 3,425 · `b3` 3,432 · `edge` 11,705.

## How it was made

1. **Seeds.** About 1,480 realistic queries in 25 categories, for the apps of a food-delivery company that run on
   the gateway: order status (IDs like TMT-1234), refunds with rupee amounts, UPI payments, restaurant and dish
   search by Indian city, menus and allergens, rider payouts, HR and travel policy, GST/FSSAI, analytics and SQL
   questions, Indian geography, arithmetic and unit conversions. Mostly English, with Hinglish (romanised
   Hindi) customer messages and a few Devanagari queries.
2. **Variants.** Gemini (via Vertex AI) wrote variants of each seed. Positives keep the answer the same;
   negatives change it with as few words as possible.
3. **Answer.** Gemini answered `a`. That answer is stored as `answer_a`.
4. **Labels.** Two judge passes at temperature 0 each decided whether `answer_a` correctly answers `b`. Only
   pairs where both judges agreed are kept.

Batches `b1`–`b3` are about 43% paraphrases (`family` = `paraphrase`) and 57% hard negatives. For those
negatives, `family` is the generator's own short description of the edit ("swap an entity", "change time scope",
"add or remove a negation", …), so it is free text. These batches include a time-sensitive category ("latest",
"this week"); the gateway never caches such queries, but the pairs are still useful negatives.

Batch `edge` came from an error analysis of
C3V v1 on held-out data. It targets the two ways the model failed, with families named after the edit:

| family | label | example edit |
|---|---|---|
| `typo_noise` | 1 | misspellings, missing punctuation, chat-style abbreviations |
| `reorder` | 1 | same request, clauses in a different order |
| `alias_format` | 1 | "Bengaluru" ↔ "Bangalore", "₹500" ↔ "500 rupees", "2 pm" ↔ "14:00" |
| `filler_register` | 1 | politeness, filler, formal ↔ casual |
| `sibling_entity` | 0 | Pune Station → Pune Airport, Paytm → PhonePe |
| `constraint_delta` | 0 | adds or removes one condition ("vegetarian", "under ₹300", "for two") |
| `operation_change` | 0 | average → median, cancel → modify |
| `format_change` | 0 | "explain" → "give a table", "in Python" → "in Go" |
| `direction_flip` | 0 | Delhi → Mumbai vs Mumbai → Delhi, convert USD to INR vs INR to USD |

Variants keep the seed's language and script. The edge batch leaves out time-sensitive seeds.

`family` names the edit the generator was asked to make; `label` is what both judges decided. They can disagree:
for example, 320 of 1,151 kept `constraint_delta` pairs were judged answerable by the same answer.

Edge batch, kept pairs per family (label 1 / label 0): `typo_noise` 1,336 / 34 · `reorder` 1,332 / 34 ·
`alias_format` 1,300 / 45 · `filler_register` 1,299 / 54 · `sibling_entity` 109 / 1,086 · `constraint_delta`
320 / 831 · `operation_change` 54 / 1,272 · `format_change` 97 / 1,255 · `direction_flip` 84 / 1,163.

## Known limitations

- **Synthetic.** Queries were written by an LLM, not taken from real traffic. Real users write messier text.
- **Little Devanagari.** Hindi appears mostly as Hinglish; Devanagari pairs are too few to evaluate on.
- **Label noise.** Labels are LLM judgements. The judges agreed with the generator's intended label on
  88–89% of pairs in `b1`–`b3` and 92.9% in `edge`. Only pairs where both judges agree are kept, but agreed
  labels can still be wrong.
- **One judge family.** Both judges are Gemini models, so their shared blind spots are not caught.
- **Answers age.** `answer_a` reflects the model's knowledge at generation time (December 2026).
- **No personal data.** Names, phone numbers and order IDs are invented.

## Public data used alongside it (not included here)

C3V was also trained on public paraphrase pairs, which are **not** re-hosted here. Get them from their sources:
[PAWS](https://huggingface.co/datasets/google-research-datasets/paws),
[QQP](https://huggingface.co/datasets/nyu-mll/glue) (GLUE `qqp`),
[MRPC](https://huggingface.co/datasets/nyu-mll/glue) (GLUE `mrpc`),
[STS-B](https://huggingface.co/datasets/nyu-mll/glue) (GLUE `stsb`).

## Use

```python
from datasets import load_dataset
ds = load_dataset("Gowtham25/tomato-cache-equivalence")
print(ds["test"][0])
```
