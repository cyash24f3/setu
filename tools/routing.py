"""Choose a route margin on validation rows, then evaluate the frozen browser policy."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
from train_router import samples

from setu.schema import SetuOutput
from setu.taxonomy import DESK_ROUTES

KEYS = ("intent", "category", "issue_type")
POLICY = Path("demo/policy.json")


def profile(texts, threshold=0):
    req = {"warmup": texts[:10], "texts": texts, "threshold": threshold}
    return json.loads(
        subprocess.check_output(
            ["node", "tools/profile_router.mjs"], input=json.dumps(req).encode()
        )
    )


def route(r):
    return tuple(r[k] for k in KEYS) if r else None


def tune():
    _, validation, fixed = samples()
    groups = [validation, [(r.text, r.metadata.scenario_id) for r in fixed["valid"]]]
    bins = []
    for rows in groups:
        output = profile([text for text, _ in rows])
        bins.append(
            [
                (p["margin"], route(p["record"]) == DESK_ROUTES[key])
                for p, (_, key) in zip(output, rows, strict=True)
                if not p["review"]
            ]
        )
    for step in range(101):
        threshold = step / 100
        scores = [[ok for margin, ok in group if margin >= threshold] for group in bins]
        if all(len(s) >= 40 and sum(s) / len(s) >= 0.80 for s in scores):
            break
    else:
        raise ValueError("Cannot reach validation target with at least 40 accepted per set")
    result = dict(
        threshold=threshold,
        validation=[
            dict(total=len(rows), accepted=len(s), correct=sum(s))
            for rows, s in zip(groups, scores, strict=True)
        ],
    )
    POLICY.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def stats(rows, output, threshold):
    n = len(rows)
    keep = [not p["review"] and p["margin"] >= threshold for p in output]
    summary = dict(total=n, review=n - sum(keep), accepted=sum(keep))
    for name, key in [("original", "baseline"), ("proposed", "record"), ("automatic", "record")]:
        tally = Counter(dict.fromkeys(["intent", "route", "exact", "valid"], 0))
        for d, p, accept in zip(rows, output, keep, strict=True):
            if name == "automatic" and not accept:
                continue
            r = p[key]
            if r:
                SetuOutput.model_validate(r)
                tally["valid"] += 1
                tally["intent"] += r["intent"] == d["intent"]
                tally["route"] += route(r) == route(d)
                tally["exact"] += all(d[k] == r[k] for k in SetuOutput.model_fields)
        summary[name] = dict(tally)
    return summary


def benchmark(check=False, reviewed=None):
    _, _, fixed = samples()
    threshold = json.loads(POLICY.read_text())["threshold"]
    report = {}
    datasets = [
        ("test", None),
        ("shift", "data/challenge/shift.jsonl"),
        ("field", "data/routing/field.jsonl"),
    ]
    if reviewed:
        datasets = [("reviewed", reviewed)]
    for name, path in datasets:
        rows = (
            [json.loads(line) for line in Path(path).read_text().splitlines()]
            if path
            else [dict(text=r.text, **r.training_output().model_dump()) for r in fixed["test"]]
        )
        if reviewed:
            from field_review import messages

            if [{"id": r["id"], "text": r["text"]} for r in rows] != messages() or any(
                r.get("review_status") != "two_agree" for r in rows
            ):
                raise ValueError("Use the reconciled field-review export")
        output = profile([r["text"] for r in rows], threshold)
        for pred in output:
            if not pred["review"] and pred["margin"] < threshold:
                raise ValueError("Browser and evaluation policy disagree")
        result = stats(rows, output, threshold)
        print(name, result)
        for k in ("oldMs", "ms"):
            values = [p[k] for p in output]
            result[k] = [round(float(np.percentile(values, q)), 3) for q in (50, 95)]
        result["reasons"] = dict(
            Counter(
                p.get("reason", "Low margin")
                for p in output
                if p["review"] or p["margin"] < threshold
            )
        )
        if name == "field":
            result["styles"] = {}
            for style in sorted({d["style"] for d in rows}):
                pairs = [(r, p) for r, p in zip(rows, output, strict=True) if r["style"] == style]
                result["styles"][style] = stats(*zip(*pairs, strict=True), threshold)
        report[name] = result
    target = Path("demo/routing.json")
    if reviewed:
        target = Path(reviewed).with_suffix(".metrics.json")
        if target.resolve().is_relative_to(Path("demo").resolve()):
            raise ValueError("Use private storage for reviews")
    if check:
        snapshot = json.loads(target.read_text())
        for collection in [snapshot, report]:
            for group in collection.values():
                for key in ("ms", "oldMs"):
                    group.pop(key)
        if report != snapshot:
            raise ValueError("Recomputed routing counts differ from the report")
    else:
        target.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reviewed", type=Path)
    args = parser.parse_args()
    if args.calibrate:
        tune()
    else:
        benchmark(args.check, args.reviewed)
