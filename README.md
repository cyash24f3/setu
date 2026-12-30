# BoliDesk

[Open the message desk](https://bolidesk.onrender.com/) · [Benchmarks](https://bolidesk.onrender.com/#benchmarks) · [Run Qwen on Linux](https://github.com/cyash24f3/vaahan)

Turn English and Hinglish shopping messages into a ten-field support record. Try a delayed delivery, switch between two browser classifiers and copy the JSON. The static site runs inference locally. A separate Mac launcher enables live Qwen and optional Google AI Studio inference.

![BoliDesk message desk](docs/desk.png)

## When the desk asks for review

Try **Double debit**. “Paise do baar kat gaye UPI se, please check karo. Order cancel mat karna.” now produces a payments complaint for a possible duplicate UPI charge. The draft stays in the review queue. The desk never cancels orders or issues refunds.

The updated SVM uses word and character features, normalizes common spelling variants and checks negation and conflicting requests. A small gap between the leading routes sends the message to the same local queue. Review in the tab or export the messages before leaving. No reviewer is contacted automatically.

On [150 synthetic cases](data/routing/field.jsonl) with provisional labels, correct routes rose from 74 to 92 and ten-field matches from 4 to 40, counting missing drafts as misses. The router accepted 99 messages automatically and held 51 for review. Of the accepted messages, 75 had the right intent, category and issue. The accepted set still includes 24 routing errors. The original 600-case exact score fell from 501 to 494.

[Routing measurements and limitations](docs/routing.md) · [Start a blind review](https://bolidesk.onrender.com/#collect) · [Routing report](demo/routing.json)

## Historical model experiments

The following table describes the original classifiers before the routing update.

Every system predicts intent, category, issue, urgency, sentiment, language mix, order ID, product, payment method and requested action. Exact match requires all ten. A rejection gets zero credit on every field.

| System | Intent / 600 | Valid / 600 | Exact / 600 | Exact on unfamiliar phrasing / 50 |
|---|---:|---:|---:|---:|
| TF-IDF 9-neighbor vote + extraction | 579 | 600 | 273 | 3 |
| Linear SVM + extraction | 600 | 600 | **501** | 0 |
| Frozen MiniLM + SVM + extraction | 599 | 600 | 423 | **5** |
| Qwen3.5-2B LoRA, MLX rerun | 563 | 575 | 280 | 4 |
| Qwen with SVM context fields | 563 | 575 | 436 | 0 |

**The synthetic test rewards matching familiar wording.** Linear SVM reaches 83.50% exact on the original split, yet fails to match a complete record on the 50-message stress test. Its intent score there is 38/50. MiniLM leads the local systems on complete records in that small sample.

**Qwen can recover unseen product names.** It recovered 4 of 12 on the challenge, while all catalog-based systems recovered zero. It also rejected 20 of 50 records. Its cost and error rate make it hard to justify for routing alone. Replacing only urgency, sentiment and language mix with SVM predictions lifts Qwen from 46.67% to 72.67% exact on the original test. This is a separate hybrid, using the same adapter.

**Google AI Studio** was evaluated separately on unfamiliar phrasing. [Gemini 3.5 Flash Lite](reports/gemini-shift.jsonl) matched 47/50 intents, 20/50 complete records and 11/12 named products. It saw the annotation guide and ten messages per call. Treat this as an exploratory result because a related Gemini model was used to prepare the challenge.

Both sets are synthetic. The challenge uses provisional labels. These results do not establish accuracy on customer traffic. The [original single-message experiment](reports/RESULTS.md) remains available. It measured 94.33% intent, 96.33% valid and 46.67% exact. The batched rerun above differs slightly. [Protocol, memory, latency and error counts](docs/benchmark.md) · [Machine-readable results](demo/benchmark.json)

## Run locally

Browser classifiers and recorded reports need only a static server.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory demo
```

Open <http://127.0.0.1:8000>. For live Qwen on Apple silicon, use Python 3.12 from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[mlx,benchmark,dev]'
mkdir -p artifacts/adapters/2b-selected
for file in adapters.safetensors adapter_config.json; do
  curl -fLsS "https://huggingface.co/cyash1204/setu-qwen35-2b-lora/resolve/c6cd03ed8e9206958dca317d3aa80dd07b52a682/mlx/$file" -o "artifacts/adapters/2b-selected/$file"
done
python tools/serve_desk.py --qwen
```

Open <http://127.0.0.1:8766>. The first Qwen run downloads the pinned base model. For Google AI Studio, supply `GEMINI_API_KEY` through the process environment and start with `--gemini` or `--qwen --gemini`. Selecting Gemini requires an explicit Analyze click. The browser holds uncertain messages locally before calling either optional model. A disagreement on route or requested action goes to review. API usage can incur charges. Keep keys out of the browser and Git.

[Training commands](docs/training.md) · [Experiment protocol](docs/EXPERIMENTS.md) · [Dataset](cards/DATASET_CARD.md) · [Annotation rules](docs/ANNOTATION_GUIDE.md) · [Contribute](https://bolidesk.onrender.com/#collect)
