# BoliDesk (`setu`)

![BoliDesk message desk](docs/desk.png)

[Open the message desk](https://cyash24f3.github.io/setu/) · [Interactive benchmarks](https://cyash24f3.github.io/setu/#benchmarks) · [Serving service (`vaahan`)](https://github.com/cyash24f3/vaahan) · [Benchmark protocol](docs/benchmark.md)

Turn English and Hinglish e-commerce support messages into a strict ten-field JSON record. The static site runs sub-millisecond browser classifiers with confidence-based review gating; [`vaahan`](https://github.com/cyash24f3/vaahan) serves the fine-tuned **Qwen3.5-2B QLoRA** adapter via FastAPI and `llama.cpp` with **hierarchical GBNF constrained decoding** and **4-slot continuous batching**.

## Constrained decoding & messy Hinglish evaluation

Every system predicts `intent`, `category`, `issue_type`, `urgency`, `sentiment`, `language_mix`, `order_id`, `product_name`, `payment_method`, and `resolution_requested`. A schema rejection or abstention scores zero on every field.

**Why constrained decoding changes the LLM trade-off:** Without grammar constraints, fine-tuned Qwen3.5-2B on MLX rejects **109 of 800** messages across the three splits (25/600 test, 20/50 unfamiliar phrasing, 64/150 messy Hinglish; the Q8_0 GGUF runtime in `vaahan` rejects 22/50 and 66/150 unconstrained) due to near-miss enum hallucinations such as `"payment_method":"none"` or `"issue_type":"product_warranty"`. Enabling hierarchical GBNF constrained decoding in `vaahan` (`llama-server`) eliminates **100% of schema rejections without retraining**, lifting Qwen past every classical baseline on messy Hinglish intent, route, and unseen product extraction.

| System | Test exact / 600 | Test valid / 600 | Shift intent / 50 | Shift products / 12 | Messy Hinglish valid / 150 | Messy Hinglish intent / 150 | Messy Hinglish route / 150 | Messy Hinglish products / 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF 9-neighbor + extraction | 273 (45.5%) | 600 (100%) | 37 (74.0%) | 0 | 138 (92.0%) | 101 (67.3%) | 75 (50.0%) | 0 |
| Linear SVM + extraction | **501 (83.5%)** | 600 (100%) | 38 (76.0%) | 0 | 150 (100%) | 103 (68.7%) | 74 (49.3%) | 0 |
| Frozen MiniLM + SVM | 423 (70.5%) | 600 (100%) | 36 (72.0%) | 0 | 150 (100%) | 87 (58.0%) | 62 (41.3%) | 0 |
| Qwen3.5-2B LoRA (MLX unconstrained) | 280 (46.7%) | 575 (95.8%) | 29 (58.0%) | 4 | 86 (57.3%) | 71 (47.3%) | 53 (35.3%) | 7 |
| **Qwen3.5-2B LoRA (GGUF + GBNF)** | 245 (40.8%) | **600 (100%)** | **40 (80.0%)** | **11 (91.7%)** | **150 (100%)** | **123 (82.0%)** | **86 (57.3%)** | **22 (88.0%)** |
| Qwen GBNF + SVM context hybrid | 427 (71.2%) | **600 (100%)** | **40 (80.0%)** | **11 (91.7%)** | **150 (100%)** | **123 (82.0%)** | **86 (57.3%)** | **22 (88.0%)** |

- **Where classical ML wins:** On template-matched in-distribution test data (`n=600`), Linear SVM runs in `0.30 ms` and reaches `83.5%` 10-field exact match (`100%` route).
- **Where fine-tuned Qwen + GBNF wins:** On [150 messy Hinglish tickets](data/routing/field.jsonl) (typos, SMS shorthand like `"oven ki wrnty kitne din tk h"`, Devanagari/Latin mix, negation, multi-clause) and [50 unfamiliar phrasing cases](data/challenge/shift.jsonl), GBNF-constrained Qwen beats every classical model on intent (`82.0%` vs `68.7%` SVM), route (`57.3%` vs `49.3%` SVM), and unseen product recovery (**22/25 = 88.0%** on `field` and **11/12 = 91.7%** on `shift`, matching Gemini 3.5 Flash Lite locally on a 2B model while catalog-based classifiers get **0**).
- **Honest limitations:** All training and current evaluation datasets are synthetic with provisional labels (independent two-reviewer human evaluation via [`tools/collect.py`](tools/collect.py) and [Contribute](https://cyash24f3.github.io/setu/#collect) is ready and pending). On constrained decoding, greedy prefix lock-in can still map a near-miss token prefix onto the wrong valid enum (e.g., `"product_warranty"` locking into `"product_defective"` after `"product_"`).

![BoliDesk interactive benchmarks](docs/benchmarks.png)

## Concurrent serving (`vaahan`)

The separate [`vaahan`](https://github.com/cyash24f3/vaahan) service runs the pinned Q8_0 GGUF + LoRA F16 adapter with `llama-server --parallel 4 --ctx-size 2048 --cont-batching` and GBNF grammar enforcement. Benchmarked end-to-end on Apple M5 Air (24 GB):

- **0 / 80 HTTP 502s** with GBNF vs **44 / 80 (55%) HTTP 502s** unconstrained on mixed Hinglish traffic.
- **1.86× throughput** (`0.37 → 0.69` req/s at `c=8`) and **46% lower p50/p95 latency** (`21.4 s → 11.5 s` p50, `22.8 s → 12.8 s` p95) vs single-slot serving for +356 MiB RSS.

[Full serving benchmark report](https://github.com/cyash24f3/vaahan#serving-throughput--latency-under-concurrency)

## Confidence-based browser routing

Try **Double debit** in the desk: *“Paise do baar kat gaye UPI se, please check karo. Order cancel mat karna.”* The updated word + character-n-gram SVM normalizes spelling variants, checks negation and payment conflicts, identifies a duplicate UPI debit, and holds low-margin or conflicting messages in a local review queue instead of silently accepting them.

On [150 messy Hinglish cases](data/routing/field.jsonl), the updated browser router lifted correct routes from `74 → 92` and ten-field exact matches from `4 → 40`, accepting 99 messages automatically (`75.8%` route accuracy) and holding 51 uncertain cases for review (`0.82 ms` median latency, `$0` API cost). [Routing report](docs/routing.md) · [Start a blind review](https://cyash24f3.github.io/setu/#collect)

## Run locally

Browser classifiers and recorded benchmarks need only a static server:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory demo
```

For live local Qwen inference (either MLX on Apple silicon or GBNF-constrained `vaahan`):

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mlx,benchmark,dev]'
python tools/serve_desk.py --vaahan http://127.0.0.1:7860   # GBNF-constrained llama.cpp via vaahan
# or:
python tools/serve_desk.py --qwen                           # direct MLX inference on Apple silicon
```

For optional Google AI Studio comparison, export `GEMINI_API_KEY` and pass `--gemini`. Keys never enter the browser or Git.

[Benchmark protocol](docs/benchmark.md) · [Routing measurements](docs/routing.md) · [Training commands](docs/training.md) · [Dataset card](cards/DATASET_CARD.md) · [Annotation guide](docs/ANNOTATION_GUIDE.md)
