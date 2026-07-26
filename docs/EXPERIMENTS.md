# Experiment protocol

## Fixed assets

All comparable experiments use:

- Dataset generator seed `20260724`.
- Split seed `42`.
- The same 4,800/600/600 group-aware split.
- Prompt version `setu-json-v2`.
- Dataset SHA-256
  `e050d800d3e385015a41c12bc967af73c7325dae4818f09cc6842e6e794f63cb`.
- Recorded 2B model revision
  `93760be4f1f69842a46bc13dbdc0f19e291392a3`.
- Maximum sequence length `384`.
- Strict parsing with no post-hoc label repair.
- The same ten-field evaluation.

Changing one of these creates a new experiment series.

## Run registry

| Run | Purpose | Model | Adapter | Status |
|---|---|---|---|---|
| `rule-baseline` | Evaluator and heuristic floor | none | none | completed |
| `2b-base-smoke` | Untuned structured-output behavior | Qwen3.5 2B 4-bit | none | completed on 3 rows |
| `2b-lora-smoke` | End-to-end training and loading | Qwen3.5 2B 4-bit | rank 4, 8 layers, 20 iterations | completed |
| `2b-reference` | Primary experiment | Qwen3.5 2B 4-bit | rank 8, 12 layers, 800 iterations | completed; checkpoint 700 selected |
| `2b-gguf-q4` | Portability canary | Qwen3.5 2B Q4_K_M | converted F16 LoRA | completed on 50 scenarios |
| `2b-gguf-q8` | Release canary | Qwen3.5 2B Q8_0 | converted F16 LoRA | completed on 50 scenarios; selected |
| `4b-final` | Capacity comparison | Qwen3.5 4B 4-bit | rank 8, 16 layers, 700 iterations | gated on 2B analysis |

## Recorded smoke observations

The rule baseline produced schema-valid objects for all 600 test records. Its
exact object match was about 5.17%, mean correct fields was 6.895 out of 10,
intent accuracy was about 69.17%, and intent macro F1 was about 0.655. This is a
useful floor, not a competitive system.

On a 100-row untuned 2B control, the model produced JSON-shaped responses but
zero schema-valid responses and zero exact matches. This is a partial report
with 16.67% test coverage, not a full test estimate. The base model repeatedly
invented plausible near-synonyms outside the contract; the selected adapter
reached 96.33% validity on the full test set.

The 20-iteration LoRA smoke run:

- Trained 0.365M of 1,881.825M parameters, about 0.019%.
- Peaked at approximately 2.936 GB.
- Reduced sampled validation loss from 1.074 at iteration 1 to 0.495 at
  iteration 20.
- Wrote loadable adapter checkpoints.
- Improved output compactness and exact key ordering, but was not long enough
  to learn the full enum contract reliably.

These numbers are engineering verification, not final model quality.

## Reference 2B result

The reference run completed 800 iterations in about 74.45 minutes and peaked
at 5.731 GB. Sampled validation loss moved from 1.131 at iteration 1 to 0.025
at iteration 700, then rose to 0.027 at 800. Checkpoint 700 was therefore
packaged as `artifacts/adapters/2b-selected`.

On all 600 held-out test rows, the selected adapter achieved 96.33% schema
validity, 46.67% exact object match, 8.99 mean correct fields, 94.33% intent
accuracy, and 95.50% issue-type accuracy. Median inference latency was about
1.51 seconds on the local Mac.

Language-mix accuracy was 68.5%, sentiment accuracy 79.67%, and urgency
accuracy 87.33%. Hindi-dominant rows had zero exact-object matches even though
their intent and issue-type accuracy remained high. The next controlled
experiment should address language-label balance and annotation boundaries;
these predictions must not be silently relabeled.

## Before every long run

1. Ensure the working tree records the config.
2. Run all tests and data validation.
3. Run the token audit.
4. Confirm the adapter directory does not contain a different experiment.
5. Record free disk and memory.
6. Run the smoke config after any library or model change.
7. Start W&B only if login is configured; local artifacts remain authoritative.

## After every run

1. Predict validation records first.
2. Evaluate and inspect schema validity.
3. Review at least twenty errors across several classes.
4. Decide whether the run merits a full test evaluation.
5. Preserve the YAML, adapter config, prediction JSONL, metrics JSON, dataset
   hash, prompt version, and a short conclusion.
6. Record failed runs too. Failure is experimental evidence.

## Selection rule

Choose checkpoints on validation exact match, with schema validity and
minority intent macro F1 as guardrails. Use the test split once for the chosen
2B reference and once for the controlled 4B comparison.

Do not choose a model only because validation loss is lower. Token loss can
improve while one categorical field remains systematically wrong.

## Serving-format selection

The deployment canary uses one held-out record from every scenario and compares
the GGUF result with both the selected MLX prediction and the gold object. Q8_0
improved over Q4_K_M from 90% to 92% schema validity, 56% to 62% exact MLX
agreement, and 8.66 to 8.88 mean matching MLX fields. It was selected for
VAHAAN even though it is larger and slower.

The direct fused MLX-to-GGUF route was rejected after producing invalid
generations. The accepted route converts only the LoRA tensors to PEFT layout,
uses llama.cpp's LoRA converter, and applies the adapter to an independently
converted base GGUF. Failed conversion paths are evidence and must not be
silently shipped.

## W&B usage

W&B is optional. The free tier is useful for loss curves, configuration
comparison, and notes, but the repository must remain reproducible without it.
Set `report_to: wandb` and a project name in a copied config only after running
`wandb login`. Never commit an API key.

Log at minimum:

- Model ID and revision.
- Dataset hash and split seed.
- Prompt version.
- LoRA rank, alpha, keys, and trainable layers.
- Batch size and accumulation.
- Learning rate and iterations.
- Train and validation loss.
- Peak memory and runtime.
- Validation and test metrics artifact paths.

## Decision after 2B

Run 4B only if the 2B error analysis points to a capacity limitation rather
than bad labels, task ambiguity, truncation, or prompt mismatch. If the 4B
model does not materially improve the same fixed test metrics, keep 2B because
it is cheaper and easier to demonstrate.
