# BoliDesk · Hinglish support lab

**[Try the browser app](https://bolidesk.onrender.com)** · [Model results](reports/RESULTS.md) · [Run the model service](https://github.com/cyash24f3/vaahan)

Type a fictional message such as “refund ka current status kya hai” to get a routing suggestion and inspect the nearest training example. Open **Compare Qwen runs** to examine every field of the Q4 and Q8 outputs beside the reference label, including rejected outputs.

| Mode | Computation | Data |
| --- | --- | --- |
| Browser classifier | Live TF-IDF retrieval and nine-neighbor voting, in this tab | 4,800 synthetic training messages |
| Release comparison | Recorded Qwen3.5-2B outputs from two quantizations | 50 held-out cases |
| Full model | MLX locally or llama.cpp through the companion service | Ten-field model output |

The Render static site needs no keys or backend. Run `python -m http.server 8000 --directory demo` for a local preview. After installing this package, `python tools/export_demo.py` rebuilds the browser data from the fixed split and reports. Run `node --test tools/demo.test.mjs` to check isolation and classification. The full training and serving components keep their SETU and VAHAAN identifiers for reproducibility.

### Browser evaluation

The browser baseline matched all three routing fields on **557 of 600** synthetic test messages, including 579 correct intents, 570 correct categories and 566 correct issue types. All 600 received predictions. This narrower task does not test ten-field generation. The synthetic phrasing is repetitive and likely easier than real traffic. [Raw counts](reports/browser.json) can be reproduced without sending messages to a server.

```bash
python tools/export_demo.py --test-rows | node tools/evaluate_browser.mjs
```

## Model pipeline

SETU turns a Hinglish or English e-commerce support message into one validated
JSON object. It is a compact, local-first portfolio project for learning the
complete applied-LLM workflow on Apple silicon: data contracts, synthetic data
generation, leakage-resistant splitting, QLoRA with MLX, strict evaluation,
experiment comparison, and a portable Linux/CPU release path.

The repository deliberately uses one model family and two sizes:

- `mlx-community/Qwen3.5-2B-MLX-4bit` for daily experiments.
- `mlx-community/Qwen3.5-4B-MLX-4bit` for the final controlled comparison.

The model is not a chatbot. Its output has exactly ten fields:

`intent`, `category`, `issue_type`, `urgency`, `sentiment`, `language_mix`,
`order_id`, `product_name`, `payment_method`, and `resolution_requested`.

## What is already built

- A deterministic 6,000-row compositional Hinglish dataset generator.
- 50 support scenarios and explicit class targets.
- Pydantic validation, grounded-entity checks, duplicate detection, and reports.
- Group-aware 80/10/10 splitting by template family.
- MLX chat-format conversion and token-length auditing.
- A deliberately simple rule baseline.
- Qwen3.5 base and LoRA inference.
- MLX-adapter conversion to PEFT and llama.cpp LoRA formats.
- A 50-scenario equivalence canary for quantized GGUF serving.
- Strict JSON parsing, schema validity, per-field metrics, macro F1, bootstrap
  intervals, latency percentiles, and behavioral slices.
- Resumable prediction files.
- Local Gradio demo.
- Unit tests, linting, typing configuration, model card and dataset card.

The generated dataset is synthetic. Its automated checks have passed, but it
must not be described as human-validated until the review queue has actually
been reviewed.

## Quick start

Requirements: Apple-silicon Mac, Python 3.12, and enough free disk space for
the selected model. The 2B path is the default.

```bash
git clone https://github.com/cyash24f3/setu.git
cd setu
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mlx,tracking,demo,dev]'
```

Build and check the data:

```bash
setu generate
setu validate
setu prepare
setu data-report
setu review-queue
setu token-audit
```

Establish the non-neural baseline:

```bash
setu rule-baseline
setu evaluate \
  --predictions artifacts/predictions/rule_baseline.jsonl \
  --output reports/rule_baseline_metrics.json
```

Verify training end to end:

```bash
setu train --config configs/train_2b_smoke.yaml
```

Run the reference 2B experiment only after the smoke run succeeds:

```bash
setu train --config configs/train_2b_reference.yaml
```

Generate predictions and evaluate the trained adapter:

```bash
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

Launch the demo:

```bash
setu demo \
  --model mlx-community/Qwen3.5-2B-MLX-4bit \
  --adapter artifacts/adapters/2b-selected
```

The first model command downloads weights from Hugging Face. `--share` creates
a temporary public Gradio link; leave it off for local use.

## Repository map

```text
configs/                  fixed training experiments
data/generated/           reproducible 6,000-row source dataset
data/processed/records/   train, validation, test records with metadata
data/processed/mlx/       chat-formatted MLX training files
data/review/              stratified human-review queue
artifacts/adapters/       LoRA weights and checkpoints
artifacts/predictions/    immutable model outputs for evaluation
cards/                    dataset and model documentation
docs/                     architecture, annotation, experiments, study guide
reports/                  validation, token, distribution, and metric reports
src/setu/                 application and ML pipeline
tests/                    behavioral tests
tools/                    release conversion and equivalence canary utilities
```

## The experiment ladder

Do not tune several variables at once.

1. Rule baseline: proves the evaluator and exposes easy keyword behavior.
2. Untuned 2B: measures what prompting alone can do.
3. Twenty-step 2B smoke adapter: verifies memory, layer targets, data format,
   checkpoint writing, and inference loading.
4. Reference 2B adapter: the main learning experiment.
5. One 4B adapter: a single capacity comparison using the same data, prompt,
   split, and metrics.

An experiment is valid only when its model ID, adapter path, config, prompt
version, prediction file, report, and dataset hash are recoverable.

## Quality gates

Run these before a commit:

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest
setu validate
setu token-audit
```

The important data rules are:

- No exact normalized text duplicates.
- Entities in labels must appear in the input text.
- Template families cannot cross split boundaries.
- Test data is never used for model selection.
- Schema-invalid model outputs score as incorrect instead of being silently
  repaired.
- Partial experiment reports must explicitly show less than 100% coverage.

## Recorded 2B result

The selected 700-step adapter was evaluated on all 600 held-out test rows:

- 96.33% parse and schema validity.
- 46.67% exact ten-field object match.
- 8.99 mean correct fields out of ten.
- 94.33% intent accuracy.
- 95.50% issue-type accuracy.
- 1.51 s median local inference latency.

Language-mix classification is the main weakness at 68.5% accuracy, especially
for the Hindi-dominant slice. Treat that as the next focused data experiment,
not as a reason to hide or manually repair predictions.

See [the full results summary](reports/RESULTS.md) and the machine-readable
metrics in `reports/qwen35_2b_selected_test_metrics.json`.

Public artifacts:

- Showcase: https://setu-vaahan.witty-loon-6439.chatgpt.site
- Static Hugging Face Space: https://huggingface.co/spaces/cyash1204/setu-vaahan
- Model and adapters: https://huggingface.co/cyash1204/setu-qwen35-2b-lora
- Dataset: https://huggingface.co/datasets/cyash1204/setu-hinglish-support-6000

## Portable release

SETU is trained on Apple silicon with MLX, but its public serving layer runs
with llama.cpp on Linux CPU hardware. The selected MLX LoRA tensors are
transposed into PEFT layout and then converted to a llama.cpp F16 LoRA. The
adapter is applied at runtime to an independently published Qwen3.5-2B GGUF
base; a directly fused MLX-to-GGUF conversion was tested and rejected because
the resulting generations were invalid.

Q4_K_M and Q8_0 were compared on a fixed canary containing one held-out row
from each of the 50 scenarios. Q8_0 was selected because it improved every
quality guardrail despite the larger artifact:

| Serving base | Schema valid | Exact MLX agreement | Mean MLX fields | Exact gold | Mean gold fields |
|---|---:|---:|---:|---:|---:|
| Q4_K_M + LoRA | 90% | 56% | 8.66/10 | 28% | 8.10/10 |
| Q8_0 + LoRA | 92% | 62% | 8.88/10 | 34% | 8.40/10 |

This is a portability canary, not a replacement for the complete 600-row MLX
evaluation. The release manifest and public service live in the companion
VAHAAN repository.

## Honest scope

SETU is a learning and portfolio system, not a production customer-support
service. Synthetic messages do not represent real traffic, demographic
coverage has not been established, and the labels are generated from known
scenarios. Before deployment it would require consented real data, native
speaker review, privacy controls, monitoring, security testing, failure
handling, and human escalation.

Start with [the architecture](docs/ARCHITECTURE.md), then read
[the annotation guide](docs/ANNOTATION_GUIDE.md), and use
[the study guide](docs/STUDY_GUIDE.md) to learn the codebase top down.
