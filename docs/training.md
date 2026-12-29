# Training and evaluation

Use the environment in the [README](../README.md). Run the commands from the repository root with separate output paths for new experiments.

## Prepare synthetic examples

```sh
setu generate
setu validate
setu prepare
setu data-report
setu review-queue
setu token-audit
```

## Rule baseline

```sh
setu rule-baseline
setu evaluate \
  --predictions artifacts/predictions/rule_baseline.jsonl \
  --output reports/rule_baseline_metrics.json
```

## Smoke test

```sh
setu train --config configs/train_2b_smoke.yaml
```

## Reference training run

```sh
setu train --config configs/train_2b_reference.yaml
```

## Prediction

```sh
setu predict \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --adapter artifacts/adapters/2b-reference \
  --output artifacts/predictions/qwen35_2b_reference.jsonl

setu evaluate \
  --predictions artifacts/predictions/qwen35_2b_reference.jsonl \
  --output reports/qwen35_2b_reference_metrics.json

setu error-report \
  --predictions artifacts/predictions/qwen35_2b_reference.jsonl \
  --output reports/qwen35_2b_reference_errors.csv
```

## Local demo

```sh
setu demo \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --adapter artifacts/adapters/2b-selected
```
