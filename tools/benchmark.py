"""Matched ten-field evaluation. Inputs to each predictor are checked before scoring."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.evaluation.parser import parse_strict
from setu.schema import DatasetRecord, SetuOutput

FIELDS = tuple(SetuOutput.model_fields)


def challenge(path):
    result = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        result.append(
            DatasetRecord(
                **{k: d[k] for k in (*FIELDS, "id", "text")},
                metadata=dict(
                    source=d["source"],
                    generator_version="1",
                    scenario_id=d["topic"],
                    style=d["style"],
                    template_family=d["id"],
                    split_group=d["id"],
                    review_status="provisional" if d["source"] != "human" else "reviewed",
                ),
            )
        )
    if not result or len({r.id for r in result}) != len(result):
        raise ValueError("Expected nonempty data with unique IDs")
    return result


def aligned(rows, result):
    if [(r.id, r.text) for r in rows] != [(r["id"], r["text"]) for r in result["rows"]]:
        raise ValueError("Prediction IDs, order or messages differ from the evaluation data")
    outputs = []
    for row in result["rows"]:
        if "raw" in row:
            obj = parse_strict(row["raw"]).value
        else:
            obj = SetuOutput.model_validate(row["parsed"]) if row["parsed"] is not None else None
        outputs.append(obj.model_dump(mode="json") if obj else None)
    return outputs


def score(gold, outputs):
    errors = Counter()
    breakdown = Counter()
    exact = 0
    for expected, pred in zip(gold, outputs, strict=True):
        if pred is None:
            breakdown["rejected"] += 1
            continue
        missed = [k for k in FIELDS if expected[k] != pred[k]]
        errors.update(missed)
        if not missed:
            exact += 1
        else:
            for name, keys in [
                ("route", FIELDS[:3]),
                ("context", FIELDS[3:6]),
                ("entities", FIELDS[6:9]),
                ("resolution", FIELDS[9:]),
            ]:
                if set(missed).intersection(keys):
                    breakdown[name] += 1
    valid = len(gold) - breakdown["rejected"]
    route_hits = sum(
        bool(p)
        and (p["intent"], p["category"], p["issue_type"])
        == (g["intent"], g["category"], g["issue_type"])
        for g, p in zip(gold, outputs, strict=True)
    )
    return dict(
        valid=valid,
        exact=exact,
        route=route_hits,
        correct={k: valid - errors[k] for k in FIELDS},
        errors=dict(breakdown),
    )


def compare(rows, systems):
    gold = [r.training_output().model_dump(mode="json") for r in rows]
    predictions = {k: aligned(rows, v) for k, v in systems.items()}
    # Preserve invalid generations. Replace only context, leaving Qwen's route and entities intact.
    predictions["hybrid"] = [
        {**q, **{k: s[k] for k in FIELDS[3:6]}} if q else None
        for q, s in zip(predictions["qwen"], predictions["svm"], strict=True)
    ]
    if "qwen_constrained" in predictions:
        predictions["hybrid_constrained"] = [
            {**q, **{k: s[k] for k in FIELDS[3:6]}} if q else None
            for q, s in zip(predictions["qwen_constrained"], predictions["svm"], strict=True)
        ]
    report = {}
    for name, outputs in predictions.items():
        stats = score(gold, outputs)
        if name in systems and "latency_ms" in systems[name]:
            data = systems[name]
            if data["latency_ms"]:
                stats.update(
                    p50_ms=round(float(np.median(data["latency_ms"])), 3),
                    p95_ms=round(float(np.percentile(data["latency_ms"], 95)), 3),
                )
            if "peak_mib" in data:
                stats["peak_mib"] = round(data["peak_mib"], 1)
        stats["slices"] = {}
        for style in sorted({r.metadata.style for r in rows}):
            ix = [i for i, r in enumerate(rows) if r.metadata.style == style]
            stats["slices"][style] = dict(
                n=len(ix),
                exact=sum(gold[i] == outputs[i] for i in ix),
                intent=sum(
                    bool(outputs[i]) and outputs[i]["intent"] == gold[i]["intent"] for i in ix
                ),
            )
        report[name] = stats
    wins = {
        k: sum(
            p == g and predictions["svm"][i] != g
            for i, (p, g) in enumerate(zip(v, gold, strict=True))
        )
        for k, v in predictions.items()
    }
    products = [i for i, g in enumerate(gold) if g["product_name"]]
    for name, preds in predictions.items():
        report[name]["product_hits"] = sum(
            bool(preds[i]) and preds[i]["product_name"] == gold[i]["product_name"] for i in products
        )
    return dict(
        n=len(rows),
        products=len(products),
        systems=report,
        exact_wins_over_svm=wins,
        sha256=hashlib.sha256(
            "".join(
                r.text + g.canonical_json() for r, g in ((r, r.training_output()) for r in rows)
            ).encode()
        ).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", type=Path)
    parser.add_argument("--output", type=Path, default=Path("demo/benchmark.json"))
    args = parser.parse_args()
    splits = group_aware_split(generate_dataset())
    datasets = {
        "test": (splits["test"], None, Path("reports/qwen-rerun.json")),
        "shift": (
            challenge(Path("data/challenge/shift.jsonl")),
            Path("data/challenge/shift.jsonl"),
            Path("reports/qwen-shift.json"),
        ),
        "field": (
            challenge(Path("data/routing/field.jsonl")),
            Path("data/routing/field.jsonl"),
            Path("reports/qwen-field.json"),
        ),
    }
    if args.human:
        from collect import Review, combine, synthetic_texts

        folder = args.human.parent
        blocked = synthetic_texts()
        reviews = [
            Review.model_validate_json(p.read_text()) for p in sorted(folder.glob("labels-*.json"))
        ]
        frozen, summary = combine(reviews, blocked)
        if summary["disagreements"] or frozen != [
            json.loads(line) for line in args.human.read_text().splitlines()
        ]:
            parser.error("Human records must match the two independent reviews")
        if args.output.resolve().is_relative_to(Path("demo").resolve()):
            parser.error("Write private results outside demo with --output")
        datasets = {
            "human": (
                challenge(args.human),
                args.human,
                args.human.with_suffix(".predictions.json"),
            )
        }
    reports = {}
    with TemporaryDirectory() as temp:
        for name, (rows, path, qwen) in datasets.items():
            payload = dict(
                rows=[dict(id=r.id, text=r.text) for r in rows],
                warmup=[r.text for r in splits["valid"][:31]],
            )
            systems = {
                "knn": json.loads(
                    subprocess.check_output(
                        ["node", "tools/run_browser.mjs"], input=json.dumps(payload).encode()
                    )
                )
            }
            for method in ("svm", "minilm"):
                out = Path(temp) / method
                subprocess.run(
                    [
                        sys.executable,
                        "tools/classifiers.py",
                        method,
                        str(out),
                        *([str(path)] if path else []),
                    ],
                    check=True,
                )
                systems[method] = json.loads(out.read_text())
            systems["qwen"] = json.loads(qwen.read_text())
            constrained_path = Path(f"reports/qwen-gguf-constrained-{name}.json")
            if constrained_path.exists():
                systems["qwen_constrained"] = json.loads(constrained_path.read_text())
            if name == "shift":
                systems["gemini"] = {
                    "rows": [
                        json.loads(line)
                        for line in Path("reports/gemini-shift.jsonl").read_text().splitlines()
                    ]
                }
            reports[name] = compare(rows, systems)
            print(name, {k: v["exact"] for k, v in reports[name]["systems"].items()}, flush=True)
    args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
