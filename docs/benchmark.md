# Ten-field benchmark

## Inputs and coverage

The original generator and fixed family split yield 4,800 training, 600 validation and 600 test messages. Only training text and labels are used to fit classifiers, vocabulary weights, and the product catalog. The programs match each prediction by both ID and message before scoring. All systems use the same ten-field contract. Missing or reordered rows abort evaluation. A rejected prediction counts as a miss on every field, including null entities.

The additional [50 synthetic cases](../data/challenge/shift.jsonl) use one scenario per row, with 13 mixed-script, 13 shorthand, 12 indirect and 12 correction briefs. Gemini 3.1 Flash Lite supplied draft material via Google AI Studio. The text and provisional labels were revised for script coverage, grounding and consistency with the task before prediction. The immutable input for reproduction is the checked-in file. To make a new draft, set the environment variable described in the README and run `python tools/generate_challenge.py private/draft.jsonl` in an existing private directory. Generation is stochastic.

These labels involve judgment. In particular, a polite request for an update can be low or medium urgency. Brand words do not determine language dominance. The original generator sometimes samples sentiment without adding a distinguishing cue. Repeated clauses across template families make the original test easier than open-ended messages. Writing style and scenario change together in the small challenge. Use it to diagnose failures, with a fresh independently reviewed set for subsequent model selection.

## Systems

- TF-IDF uses the original browser implementation and nine weighted neighbors. Additional votes supply context and resolution. The classifier abstains on weak lexical evidence.
- Linear SVM learns one joint route and four independent heads on word unigrams and bigrams. The browser uses serialized weights. The parity test compares every prediction with Python.
- MiniLM uses the frozen all-MiniLM-L6-v2 encoder at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, attention-masked mean pooling and L2 normalization followed by the same SVM heads. All three classifiers use explicit payment aliases, order patterns and products from training.
- Qwen (MLX unconstrained) uses the published MLX LoRA adapter, the original prompt, a 180-token cap, greedy decoding and batches of up to 16. Compare [test outputs](../reports/qwen-rerun.json), [challenge outputs](../reports/qwen-shift.json) and [messy Hinglish outputs](../reports/qwen-field.json). The hybrid overlays SVM context predictions only on schema-valid generations. No weights were changed. The [historical result](../reports/RESULTS.md) used a different inference run.
- Qwen (GGUF + GBNF constrained) serves the pinned Q8_0 GGUF + LoRA F16 adapter through `llama-server` with the hierarchical GBNF grammar from [`vaahan/src/vaahan/grammar.py`](https://github.com/cyash24f3/vaahan/blob/main/src/vaahan/grammar.py). Compare [constrained test](../reports/qwen-gguf-constrained-test.json), [constrained shift](../reports/qwen-gguf-constrained-shift.json) and [constrained field](../reports/qwen-gguf-constrained-field.json). GBNF eliminates all 109 schema rejections across the 800 evaluation messages (0/600 test, 0/50 shift, 0/150 field), lifts messy Hinglish intent accuracy from 47.3% to 82.0% and route accuracy from 35.3% to 57.3%, and recovers 11/12 unseen products on `shift` and 22/25 on `field`. One observed failure mode of greedy grammar-constrained decoding is token-prefix lock-in: when the unconstrained model starts emitting a near-miss label such as `"product_warranty"` or `"order_not_received"`, the first token (`"product"` / `"order"`) restricts the continuation to valid enums sharing that prefix (`"product_defective"` / `"order_cancelled"`).
- The separate Gemini 3.5 Flash Lite diagnostic uses the guide and allowed routes. Each call receives ten messages in order. It has access to other messages in the batch and shares a model family with the draft generator. Treat it as exploratory. Cloud timing and remote memory are excluded from the local comparison.

## Measurements

Apple M5 Air, 24 GB unified memory. Each local predictor gets one validation warm-up followed by the same 30 validation messages one at a time. These are small, warm timing samples. Peak RSS measures a process lifetime, including loading, fitting where applicable, and evaluation. It does not isolate GPU memory. Node measures the browser algorithm without DOM rendering. The SVM times are from Python. The hybrid combines recorded outputs and has no independent resource measurement.

| System | Median ms | p95 ms | Peak RSS MiB |
|---|---:|---:|---:|
| TF-IDF in Node | 0.949 | 1.271 | 136.2 |
| Linear SVM | 0.295 | 0.318 | 166.1 |
| MiniLM on CPU | 2.839 | 3.259 | 877.0 |
| Qwen on MLX | 605.723 | 714.543 | 1804.4 |

The [report](../demo/benchmark.json) includes per-field hits, exact wins over SVM, product hits conditional on a non-null reference, and counts per style. Route, context, entity and resolution errors overlap. Rejections are separate. SVM misses 90 sentiments and nine language labels on the original test. Qwen gets 15 complete records right that SVM misses, despite its lower aggregate score.

## Reproduce

Use the README environment and Node 22 or later. The recorded run used Python 3.12, scikit-learn 1.10.0, PyTorch 2.16.0, Transformers 5.27.1, MLX 0.32.5 and mlx-lm 0.32.2. The adapter SHA-256 is `a390b0e2fa79c81327ca372ea741ace6f7fee141bb23810ec4c4f62daf6bc204`.

```sh
python tools/export_demo.py
python tools/export_linear.py
python tools/parity.py
python tools/benchmark.py --output /tmp/bolidesk-results.json
python -m pytest
node --test tools/demo.test.mjs
```

The benchmark refits local classifiers and replays the recorded generations. Resource measurements vary. To generate new local outputs, use `python tools/record_qwen.py /tmp/test.json` and `python tools/record_qwen.py /tmp/shift.json --input data/challenge/shift.jsonl`. Keep original reports intact when comparing runs. The optional `python tools/gemini.py` resumes the checked-in JSONL file and skips completed batches. It only reads the fictional challenge.

## Independent evaluation

1. Use Contribute to export fictional, independently written messages. Give each message file to two fluent reviewers separately. Each labels all fields before discussing judgments. Use different aliases. Keep all private files under the ignored `private/` directory.
2. Place the two label exports per message in the same directory. Run `python tools/collect.py private`. This checks consent, aliases, exact entity spans, payment grounding, route combinations and normalized duplicates against all 6,000 generator rows, the challenge and other submissions.
3. Preserve the first agreement report. Resolve disagreements using the guide, record the decision privately and rerun with corrected copies. The importer refuses to freeze a set with unresolved differences or overwrite a frozen set. Aliases alone cannot establish authorship or reviewer independence.
4. Run the local commands below. They check the reviewed data again and exclude cloud inference. Keep the predictions and report private.

```sh
python tools/record_qwen.py private/human.predictions.json --input private/human.jsonl
python tools/benchmark.py --human private/human.jsonl --output private/report.json
```
