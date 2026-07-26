# Top-down study guide

The goal is not to memorize every line. The goal is to explain why each
boundary exists, trace one message through the system, and make one controlled
change without breaking the contract.

## First pass: use the product

Run the data pipeline, rule baseline, one partial model prediction, evaluation,
and demo. Keep one sample message and trace it everywhere.

You should be able to answer:

- What enters SETU and what leaves it?
- Which outputs are classifications and which are extractions?
- What happens when the model emits valid JSON with an invalid enum?
- Why is a schema-invalid output counted as wrong?
- Which files are reproducible and which are experiment artifacts?

Do not start with transformer mathematics. First establish the system map.

## Second pass: learn the contract

Read `schema.py`, `taxonomy.py`, and the annotation guide together.

For each field, write down:

- Its type and allowed values.
- Whether it can be null.
- Whether it is inferred or copied.
- A valid example and a confusing boundary example.
- Which validator can reject it.

Then manually label twenty messages from the review queue. Compare your labels
with the generated labels and write down every disagreement. This is how you
learn that data quality is a task-definition problem, not merely a file-cleaning
problem.

Concepts to learn:

- Pydantic models and validators.
- Enum-constrained classification.
- Entity grounding.
- Schema evolution and backward compatibility.
- Annotation ambiguity and adjudication.

Interview explanation:

“I defined an executable ten-field contract first. Every generated record and
every model output passes through the same Pydantic schema. Optional entities
are also checked against the source message, preventing labels that cannot be
learned from the input.”

## Third pass: learn how the dataset is made

Read `taxonomy.py`, then `generate.py`, then `validate.py`.

Trace the random choices for one scenario: clause, structure, language style,
urgency, sentiment, entities, resolution phrase, and noise. Change the seed and
observe what changes; restore it afterward.

Understand the difference between:

- Randomness and reproducibility.
- Surface diversity and semantic diversity.
- A valid row and a natural row.
- Balanced labels and representative labels.
- Synthetic validation and human review.

The generator is intentionally compositional. It makes exact labels cheap and
reproducible, but the model may learn generator fingerprints. The honest next
data experiment is not “generate more”; it is to collect or author a smaller,
independently phrased challenge set.

Interview explanation:

“I used a deterministic scenario-based generator so every label came from the
data-generating process. I then checked uniqueness, label distributions,
grounded entities, and text lengths. I kept a stratified human-review queue
because automated validity cannot establish linguistic naturalness.”

## Fourth pass: learn leakage and splits

Read `split.py` and its tests.

Explain why messages sharing a clause and surface structure are related. Draw
three template families and assign each family wholly to one split. Compare
that with a naive random row split.

Learn:

- Training, validation, and test responsibilities.
- Data leakage versus distribution shift.
- Group-aware and stratified splitting.
- Why test-set tuning invalidates a final estimate.
- Reproducible hashing and seeds.

Interview explanation:

“A random split would leak near-duplicate template families. I created a group
identifier from scenario, clause, structure, and language style, then assigned
whole groups to one split while guaranteeing scenario coverage in validation
and test.”

## Fifth pass: learn prompting and tokenization

Read `prompting.py`, `format_sft.py`, and `token_audit.py`. Open one record from
the rich dataset and its matching MLX record.

Understand:

- Chat templates and role tokens.
- Why the same model family must use its own tokenizer.
- Prompt masking: loss should focus on the assistant answer.
- Sequence truncation and why a token audit comes before training.
- The difference between characters, words, and tokens.
- Why inference prompt behavior must match training behavior.

Change the system prompt only as a named experiment. Prompt changes alter both
training and inference and therefore require new predictions and a new report.

Interview explanation:

“I audited the fully templated training sequences against the configured
maximum length, instead of estimating from word count. This ensured no example
was silently truncated.”

## Sixth pass: learn the baseline

Read `rule_baseline.py`, then its report.

A baseline is not expected to win. It proves the evaluation path, estimates
task difficulty, and shows which fields are easy from keywords. Inspect twenty
baseline errors and classify the cause: missing rule, ambiguous message,
incorrect task label, or genuinely contextual decision.

Learn:

- Why a simple baseline is scientifically useful.
- Precision, recall, F1, accuracy, and macro averaging.
- Why accuracy can hide minority-class failure.
- Why entity extraction requires separate normalization.

## Seventh pass: learn model inference

Read `modeling.py`, `parser.py`, `predictions.py`, and `predict.py`.

Follow one prediction:

1. Load base weights and optional adapter.
2. Format the system and user messages.
3. Generate raw tokens.
4. Decode raw text.
5. Parse JSON.
6. Validate schema.
7. Preserve raw output, typed error, timing, and token counts.
8. Append the record to a resumable prediction file.

Delete nothing from invalid outputs. They are evidence for debugging.

Learn:

- Autoregressive decoding.
- Temperature and deterministic evaluation.
- Tokenization and detokenization.
- Base model versus adapter.
- Structured-output failure modes.
- Reproducibility limits when a model revision is not pinned.

## Eighth pass: learn QLoRA

Read all three YAML files and `training.py`. Run the smoke config and inspect
its adapter directory.

Know these ideas well:

- Quantization reduces storage and inference/training memory for frozen base
  weights.
- LoRA represents an update as two low-rank matrices instead of modifying the
  full weight matrix.
- Rank controls adapter capacity.
- Alpha and scale control update magnitude.
- Target keys decide which projections receive adapters.
- More trainable layers increase capacity and memory.
- Batch size affects instantaneous memory.
- Gradient accumulation increases effective batch size without holding every
  example simultaneously.
- Gradient checkpointing trades compute for memory.
- Learning rate, iterations, validation loss, and overfitting interact.

The smoke adapter is proof of plumbing, not a final model. Its purpose is to
catch wrong module names, incompatible data, memory failure, and broken saving
within a short run.

Interview explanation:

“I used a 4-bit MLX base and trained LoRA adapters, so only a small fraction of
parameters received gradients. My smoke run trained 0.365M parameters—about
0.019% of the 2B model—and peaked around 2.9 GB. I separated that systems check
from the longer reference experiment.”

## Ninth pass: learn evaluation deeply

Read `metrics.py` and one metrics report. Recalculate field accuracy by hand on
five predictions.

Know:

- Exact object match is correct only when all ten fields match.
- Mean correct fields is diagnostic, not a replacement for exact match.
- Schema validity measures format compliance, not semantic correctness.
- Macro F1 gives each label equal weight.
- Bootstrap intervals communicate sampling uncertainty.
- Slice metrics expose concentrated failures.
- Latency percentiles describe a distribution better than the mean alone.
- A 30-row partial report is a smoke result, not a final score.

Run `setu error-report` to create a table with the message, gold object, model
object, parser failure, and differing fields. Add your own hypothesis column.
Choose the next experiment from the largest coherent error cluster rather than
from intuition.

## Tenth pass: learn experiment discipline

Read `EXPERIMENTS.md`. For each run, preserve the config, dataset hash, prompt
version, predictions, and report. Change one major variable.

Good single-variable experiments:

- 2B base versus 2B LoRA.
- LoRA rank four versus eight.
- Eight versus twelve trainable layers.
- With versus without noise augmentation.
- 2B versus 4B using the same data and evaluation.

Bad comparisons change model size, data, split, prompt, rank, learning rate,
and training duration simultaneously. They may improve a score but teach
nothing about the cause.

## What to know for internship interviews

Be ready to explain:

1. Why this is a structured prediction task rather than a general chatbot.
2. The meaning and boundary of every label.
3. How synthetic data can help and how it can mislead.
4. The precise leakage prevented by template-family groups.
5. Why the base model’s JSON-shaped answer can still be schema-invalid.
6. Quantization versus LoRA; they solve different resource problems.
7. How effective batch size relates to batch size and accumulation.
8. Why exact match and macro F1 tell different stories.
9. The biggest threat to validity in the current project.
10. What you would build next with real consented data and better hardware.

Do not claim to know a component until you can predict what will break when it
is removed.

## Suggested source order

1. `README.md`
2. `src/setu/schema.py`
3. `src/setu/taxonomy.py`
4. `src/setu/data/generate.py`
5. `src/setu/data/validate.py`
6. `src/setu/data/split.py`
7. `src/setu/data/format_sft.py`
8. `src/setu/prompting.py`
9. `src/setu/evaluation/rule_baseline.py`
10. `src/setu/modeling.py`
11. `src/setu/evaluation/parser.py`
12. `src/setu/predict.py`
13. `src/setu/evaluation/metrics.py`
14. `src/setu/training.py`
15. `src/setu/demo.py`
16. `src/setu/cli.py`
17. Tests corresponding to each module.

At the end, recreate the architecture diagram from memory and explain one
prediction end to end without opening the repository.
