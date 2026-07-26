---
pretty_name: SETU Hinglish Support 6000
language:
- en
- hi
license: mit
task_categories:
- text-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: data/setu_6000.jsonl
---

# SETU Synthetic Hinglish Support Dataset

## Summary

SETU contains 6,000 synthetic Hinglish and English e-commerce support
messages with ten structured labels. It is designed for supervised
fine-tuning and evaluation of small local language models.

## Composition

- 6,000 total records.
- 4,800 train, 600 validation, 600 test.
- 50 scenario types.
- 1,348 template-family groups.
- Seven intents: 2,600 complaint, 850 order inquiry, 800 refund request, 600
  praise, 450 negotiating, 350 spam, and 350 out of domain.
- Style variation includes balanced Hinglish, Hindi-dominant Hinglish,
  English-dominant text, casing, spacing, emojis, and limited typographical
  noise.

Every rich record contains an ID, message, ten output fields, and generation
metadata. MLX files contain only system, user, and assistant messages.

## Creation

The dataset is produced deterministically from a scenario taxonomy. Each
scenario supplies semantic clauses, allowed resolutions, and probabilities
for grounded order, product, and payment entities. A seeded generator combines
these with language styles, openers, closers, urgency phrases, and controlled
noise.

Automated validation rejects schema errors, ungrounded entities, and exact
normalized duplicates. Splits keep template families isolated.

## Intended uses

- Learning structured-output fine-tuning.
- Comparing a small rule baseline, base model, and LoRA adapters.
- Testing local MLX workflows on Apple silicon.
- Portfolio demonstration and educational error analysis.

## Out-of-scope uses

- Training a production support system.
- Making decisions about real customers.
- Representing all Indian languages, dialects, demographics, or commerce
  domains.
- Security or fraud classification.
- Claiming real-world performance from synthetic test results.

## Limitations

The generator may create unnatural phrasing and repeated structural cues.
Labels are correct by construction but have not all been judged by humans.
Train and test data share the same generator even though template families are
isolated. Synthetic spam links and phone numbers are fictional patterns.
Product and issue distributions are designed for learning, not estimated from
real traffic.

The dataset should remain private until the review queue is completed and
license, safety, and release decisions are made.

## Review status

All rows have `review_status: synthetic_validated`. A stratified 240-row CSV is
provided for manual review. This card must be updated with acceptance,
correction, rejection, and inter-annotator agreement statistics before any
claim of human curation.

## Reproducibility

Generator version: `2.1.0`.

Generator seed: `20260724`.

Split seed: `42`.

Dataset SHA-256:
`e050d800d3e385015a41c12bc967af73c7325dae4818f09cc6842e6e794f63cb`.

The same value is recorded in `reports/data/dataset_summary.json`.
