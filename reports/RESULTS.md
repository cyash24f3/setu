# SETU results

Dataset version: 2.1.0  
Dataset SHA-256:
`e050d800d3e385015a41c12bc967af73c7325dae4818f09cc6842e6e794f63cb`  
Model: `mlx-community/Qwen3.5-2B-MLX-4bit`  
Selected adapter: checkpoint 700

## Comparisons

| System | Rows | Coverage | Schema valid | Exact object | Mean correct fields |
|---|---:|---:|---:|---:|---:|
| Rule baseline | 600 | 100% | 100% | 5.17% | 6.895 |
| Untuned 2B | 100 | 16.67% | 0% | 0% | 0 |
| Selected 2B LoRA | 600 | 100% | 96.33% | 46.67% | 8.992 |

The untuned control is partial and cannot be compared as a full test estimate.
It is included only to demonstrate the schema-adaptation gap.

## Selected adapter by field

| Field | Accuracy | Macro F1 |
|---|---:|---:|
| intent | 94.33% | 84.54% |
| category | 88.83% | 81.18% |
| issue_type | 95.50% | 95.75% |
| urgency | 87.33% | 67.75% |
| sentiment | 79.67% | 63.06% |
| language_mix | 68.50% | 41.05% |
| order_id | 96.33% | 97.41% |
| product_name | 96.17% | 90.98% |
| payment_method | 96.33% | 85.60% |
| resolution_requested | 96.17% | 84.19% |

## Latency

Local selected-adapter inference on the test run:

- p50: 1.514 seconds.
- p90: 1.733 seconds.
- p95: 1.801 seconds.
- maximum: 2.078 seconds.

## Error analysis

There were 22 schema-invalid outputs and 298 schema-valid records with at
least one wrong field. Across error rows, differing-field counts were:

- `language_mix`: 189.
- `sentiment`: 122.
- `urgency`: 76.
- `category`: 67.
- `intent`: 34.
- `issue_type`: 27.
- `resolution_requested`: 23.
- `product_name`: 23.
- `payment_method`: 22.
- `order_id`: 22.

The Hindi-dominant slice had high intent and issue accuracy but zero exact
object matches because language-mix and other secondary fields failed. The
next experiment should clarify language annotation boundaries and rebalance
that field without changing the model, prompt, and several training settings
at the same time.

Full metrics:
`reports/qwen35_2b_selected_test_metrics.json`.

Row-level errors:
`reports/qwen35_2b_selected_test_errors.csv`.

## GGUF release canary

The deployment-format check sampled exactly one held-out row from each of the
50 scenario IDs. It is designed to detect conversion or quantization damage,
not to replace the 600-row model evaluation.

| Serving format | Schema valid | Exact MLX agreement | Mean MLX fields | Exact gold | Mean gold fields | p50 |
|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M + F16 LoRA | 90% | 56% | 8.66 | 28% | 8.10 | 1.864 s |
| Q8_0 + F16 LoRA | 92% | 62% | 8.88 | 34% | 8.40 | 2.452 s |

Q8_0 was selected for VAHAAN because all quality guardrails improved. Complete
row-level outputs are in `qwen35_2b_q4km_equivalence_50.json` and
`qwen35_2b_q8_equivalence_50.json`.
