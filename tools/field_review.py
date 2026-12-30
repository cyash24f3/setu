"""Validate two blind desk exports against the fixed synthetic message packet."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from setu.schema import DatasetRecord, SetuOutput
from setu.taxonomy import DESK_ROUTES

CASES = Path("data/routing/field.jsonl")


def messages():
    return [
        {"id": d["id"], "text": d["text"]} for d in map(json.loads, CASES.read_text().splitlines())
    ]


def verify(packet, source):
    alias = packet["reviewer"]
    if packet["kind"] != "field" or not re.fullmatch("[a-zA-Z0-9_-]{2,32}", alias):
        raise ValueError("Expected a field review with a reviewer alias")
    if source != packet["messages"]:
        raise ValueError("Messages differ from the blind packet")
    for item, answer in zip(source, packet["completed"], strict=True):
        if answer["id"] != item["id"]:
            raise ValueError("Labels reordered")
        obj = SetuOutput.model_validate(answer["labels"])
        if (obj.intent, obj.category, obj.issue_type) not in DESK_ROUTES.values():
            raise ValueError("Invalid route")
        if any(v and v not in item["text"] for v in (obj.product_name, obj.order_id)):
            raise ValueError("Entities must be exact spans")
        DatasetRecord(
            **item,
            **obj.model_dump(),
            metadata=dict(
                source="synthetic_field_v1",
                generator_version="1",
                style="blind",
                scenario_id=item["id"],
                template_family=item["id"],
                split_group=item["id"],
            ),
        )
        yield obj.model_dump(mode="json")


def reconcile(first, second):
    source = messages()
    if first["reviewer"].casefold() == second["reviewer"].casefold():
        raise ValueError("Two distinct reviewers are required")
    valid = []
    mismatches = {}
    counts = Counter(dict.fromkeys(SetuOutput.model_fields, 0))
    for row, a, b in zip(source, verify(first, source), verify(second, source), strict=True):
        differences = [k for k in a if a[k] != b[k]]
        counts.update(k for k in a if a[k] == b[k])
        if differences:
            mismatches[row["id"]] = differences
        else:
            valid.append({**row, **a, "source": "synthetic_field_v1", "review_status": "two_agree"})
    return valid, dict(total=len(source), matching_fields=counts, disagreements=mismatches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=Path, nargs=2)
    parser.add_argument("--output", type=Path, default=Path("private/field"))
    args = parser.parse_args()
    if not args.pair:
        Path("demo/review.json").write_text(
            json.dumps(messages(), ensure_ascii=False, indent=2) + "\n"
        )
    else:
        if args.output.resolve().is_relative_to(Path("demo").resolve()):
            parser.error("Choose a private output directory")
        rows, report = reconcile(*(json.loads(p.read_text()) for p in args.pair))
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
        if report["disagreements"]:
            parser.error("Review differences in agreement.json. No dataset was frozen.")
        (args.output / "reviewed.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
