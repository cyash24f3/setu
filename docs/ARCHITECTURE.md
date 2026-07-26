# Architecture

## System boundary

SETU accepts one customer message and returns a validated structure. It does
not answer the customer, execute refunds, modify orders, or retrieve account
data. Those actions belong to a separate service with authentication and human
approval.

```mermaid
flowchart LR
    A["Hinglish support message"] --> B["Prompt + Qwen3.5"]
    B --> C["Raw model text"]
    C --> D["Strict JSON parser"]
    D --> E{"Schema valid?"}
    E -->|Yes| F["Ten-field SETU object"]
    E -->|No| G["Typed failure record"]
    F --> H["Metrics or demo"]
    G --> H
```

Every failure remains visible. The evaluator never converts an invalid label
into a plausible label, because such repair would hide model behavior.

## Data flow

```mermaid
flowchart TD
    T["Taxonomy and target counts"] --> G["Deterministic generator"]
    G --> V["Pydantic + grounding validation"]
    V --> S["Group-aware split"]
    S --> R["Rich record files"]
    S --> M["MLX message files"]
    R --> B["Rule baseline"]
    M --> L["MLX QLoRA"]
    B --> E["Shared evaluator"]
    L --> P["Resumable predictions"]
    P --> E
    E --> Q["Reports and error slices"]
```

`taxonomy.py` defines the task. `generate.py` creates controlled variation.
`schema.py` is the executable contract. `split.py` owns leakage prevention.
`format_sft.py` removes metadata and creates the training messages.

## Why group-aware splitting matters

A random row split can put near-identical messages made from the same clause,
structure, and language style into both training and test sets. The model may
then look better because it has seen the template, not because it generalizes.

SETU assigns every record a `template_family` such as a combination of
scenario, clause, structure, and language. All records from one family go to
exactly one split. Every scenario receives validation and test coverage before
remaining groups are balanced toward 80/10/10.

This reduces one important leakage source. It does not prove generalization to
real customers, because all current rows still come from one generator.

## Training path

The downloaded weights are already 4-bit quantized. QLoRA keeps the base
weights frozen and learns small low-rank matrices on selected attention
projections. The smoke config touches eight layers with rank four. The
reference config touches twelve layers with rank eight. Gradient checkpointing
and accumulation reduce peak memory at the cost of speed.

The model family mixes full attention and linear attention. The adapter key
list therefore covers `q_proj`/`v_proj` on full-attention blocks and
`in_proj_qkv`/`out_proj` on linear-attention blocks.

## Inference path

`MlxSetuModel` loads a base model and optional adapter, applies the same system
contract, disables free-form thinking in the generation prompt, records
latency and token counts, and sends raw text to the strict parser.

`predict_dataset` is resumable. It appends one JSONL row at a time and skips
IDs already present, so a long evaluation can continue after interruption.
Never append predictions from a different model or adapter to the same file.

## Evaluation

The primary metric is exact ten-field object match. It is intentionally hard.
Supporting metrics explain the failure:

- Parse and schema validity.
- Per-field accuracy and macro F1.
- Mean number of correct fields out of ten.
- Bootstrap 95% intervals.
- Intent, language, urgency, entity-presence, and noise slices.
- Median, p90, p95, and maximum latency.

The test split is a final report. During development, compare checkpoints on
validation data. A partial report is allowed for smoke checks but records its
coverage and must never be presented as a full test result.

## Component ownership

| Concern | File |
|---|---|
| Output and record contracts | `src/setu/schema.py` |
| Scenarios and class targets | `src/setu/taxonomy.py` |
| Synthetic composition | `src/setu/data/generate.py` |
| Automated data checks | `src/setu/data/validate.py` |
| Leakage-resistant split | `src/setu/data/split.py` |
| MLX formatting | `src/setu/data/format_sft.py` |
| Prompt contract | `src/setu/prompting.py` |
| Model loading and generation | `src/setu/modeling.py` |
| Resumable batch inference | `src/setu/predict.py` |
| Strict parsing | `src/setu/evaluation/parser.py` |
| Metrics and slices | `src/setu/evaluation/metrics.py` |
| Non-neural baseline | `src/setu/evaluation/rule_baseline.py` |
| Training launcher | `src/setu/training.py` |
| Interactive application | `src/setu/demo.py` |
| User commands | `src/setu/cli.py` |

## Production extensions deliberately excluded

A real service would add a versioned HTTP API, authentication, rate limiting,
PII redaction, request tracing, a model registry, canary deployment, drift
monitoring, human review, safe fallbacks, and a separate response-generation
or action layer. Adding these now would make the internship codebase harder to
understand without improving the core learning signal.
