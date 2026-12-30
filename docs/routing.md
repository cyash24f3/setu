# Routing reliability

The browser proposes an issue and decides whether it has enough evidence to release the record for copying. A correct route requires the same intent, category and issue as the reference. All ten fields must agree for exact match. No support action is executed.

## Results

Each row compares desk versions on the same inputs. Draft scores include messages held for review and count missing drafts as incorrect. Accepted scores only cover automatic decisions.

| Synthetic set | Previous routes | New routes | Previous exact | New exact | Accepted routes correct | Accepted exact | Held |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original test | 600/600 | 599/600 | 501/600 | 494/600 | 588/588 | 491/588 | 12 |
| Earlier stress test | 30/50 | 33/50 | 0/50 | 5/50 | 26/33 | 5/33 | 17 |
| New provisional cases | 74/150 | 92/150 | 4/150 | 40/150 | 75/99 | 32/99 | 51 |

On the new set, the router withheld 34 incorrect or missing routes and 17 correct routes. Of the 99 messages it released, 24 had the wrong route. Automatic coverage was 66%. Shorthand improved most, from 13 to 22 correct routes out of 30. Contrast cases stayed at 17/30. The [report](../demo/routing.json) includes each group, abstentions and reasons for escalation.

These are development diagnostics. The [150 cases](../data/routing/field.jsonl) cover 30 topics with five variants each. They include conversation, contrast, abbreviated texting, mixed scripts and multiple clauses. The messages and provisional labels were prepared separately from training. The same cases were used during development to check changes, including language-mix estimation. No independent review is complete. The earlier test sets have also been inspected. They cannot establish real-traffic accuracy. Performance after human intervention is unknown.

## Latency and cost

On an M5 Air with 24 GB RAM, Node 24 measured the previous browser pipeline at 0.767 ms median and 0.882 ms p95 per message on the 150 cases. Including the new decision policy gave 0.815 ms median and 1.000 ms p95. The profiler warms both paths on ten messages, alternates execution order and takes the median of three runs per message before computing percentiles. Model download, rendering and reviewer time are excluded.

Default inference stays in the browser and makes zero paid API calls. Both versions have zero provider fees per message. At an assumed 30 seconds per review, 51 escalations take 25.5 minutes per 150 messages, equivalent to 0.425 times the hourly review rate. Actual review times, labor cost and device energy were not measured. Optional manually selected cloud inference and one-time paraphrase generation are outside these timings and may incur charges.

## Training and decision rule

The original 4,800 training messages and 408 [additional paraphrases](../data/routing/paraphrases.jsonl) train the SVM route head. Google AI Studio generated paraphrases from scenario names and style instructions. Their requested topic is a weak label and may be ambiguous. The last two style slots per topic provide 102 validation cases. CI checks normalized duplicates across all 6,660 messages. Related wording can still occur.

Training and inference share the same [normalizer](../demo/normalize.mjs). Word features and character trigrams and four-grams model common spelling variants. The exported SVM uses binary TF-IDF, C=3, triple sample weight on extra paraphrases and sparse coefficient storage. The desk keeps the existing remaining heads and grounded extraction, with rules for explicit requests, language cues and payment conflicts. The desk adds a method-neutral duplicate charge label without altering the original generator or Qwen weights. The separate VAHAAN release retains its frozen contract.

The confidence signal is the difference between the top two route scores. It is not a probability. Calibration tries margins 0 through 1 in steps of 0.01 after mandatory holds. The first threshold achieving at least 80% route accuracy with at least 40 accepted rows in each validation set was 0.21. This gave 61/76 on the paraphrase validation set and 588/588 on the original validation set. Automatic accuracy on the new 150 cases was lower at 75.8%.

Mandatory holds include suspected duplicate debits, unresolved conflicts, missing evidence and unconfirmed cancellations. A negated action cannot by itself establish that action. The parser is heuristic, so unfamiliar phrasing can still be missed. Queued cases remain in memory until removed, reviewed or reloaded. Export before closing the tab. A queue is not a staffed help desk.

## Reproduce

From the repository root with the README Python environment and Node installed, run the following commands. No key is required to use the frozen data.

```sh
python tools/train_router.py
python tools/routing.py --calibrate
python tools/routing.py --check
python -m pytest
node --test tools/demo.test.mjs
```

Run `python tools/routing.py` without `--check` to replace the local report with new timings. For new training drafts, use `python tools/augment_routes.py 0 private/batch-0.jsonl` with a Google AI Studio key in the environment. Batch indices range from 0 to 8. Use a fresh evaluation set for future tuning.

## Independent review

Open [Contribute](https://bolidesk.onrender.com/#collect) and choose **Review 150 synthetic cases**. Two fluent reviewers should label independently using the [guide](ANNOTATION_GUIDE.md). The [blind packet](../demo/review.json) contains IDs and messages only. Save progress downloads a resumable file. Reopen it using the file selector. No labels are uploaded.

```sh
python tools/field_review.py --pair private/field-first.json private/field-second.json
python tools/routing.py --reviewed private/field/reviewed.jsonl
```

The importer checks distinct reviewer aliases, every message and label, exact entity spans and permitted routes. It writes an agreement report and refuses to freeze unresolved differences. Keep both original exports. Record adjudications, correct the copies and rerun with a new output directory via `--output`. Reviewer aliases cannot verify independence. Reviewed synthetic messages remain separate from independently written submissions. The latter follow the [writer workflow](benchmark.md#independent-evaluation).
