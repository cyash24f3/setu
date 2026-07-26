from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from setu.data.io import read_jsonl
from setu.schema import DatasetRecord


def create_review_queue(
    dataset_path: Path,
    output_path: Path,
    size: int = 240,
    seed: int = 73,
) -> int:
    records = read_jsonl(dataset_path, DatasetRecord)
    by_scenario: dict[str, list[DatasetRecord]] = defaultdict(list)
    for record in records:
        by_scenario[record.metadata.scenario_id].append(record)

    rng = random.Random(seed)
    selected: list[DatasetRecord] = []
    scenario_names = sorted(by_scenario)
    for values in by_scenario.values():
        rng.shuffle(values)
    offsets: defaultdict[str, int] = defaultdict(int)

    while len(selected) < size:
        added = False
        for scenario in scenario_names:
            if offsets[scenario] >= len(by_scenario[scenario]):
                continue
            selected.append(by_scenario[scenario][offsets[scenario]])
            offsets[scenario] += 1
            added = True
            if len(selected) == size:
                break
        if not added:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "text",
        "intent",
        "category",
        "issue_type",
        "urgency",
        "sentiment",
        "language_mix",
        "order_id",
        "product_name",
        "payment_method",
        "resolution_requested",
        "reviewer_decision",
        "reviewer_notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for record in selected:
            row = record.training_output().model_dump(mode="json")
            writer.writerow(
                {
                    "id": record.id,
                    "text": record.text,
                    **row,
                    "reviewer_decision": "",
                    "reviewer_notes": "",
                }
            )
    return len(selected)
