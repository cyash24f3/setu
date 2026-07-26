from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from setu.data.io import read_jsonl, write_jsonl
from setu.schema import DatasetRecord


def _stable_score(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()
    return int(digest[:12], 16)


def group_aware_split(
    records: list[DatasetRecord],
    seed: int = 42,
) -> dict[str, list[DatasetRecord]]:
    groups: dict[str, list[DatasetRecord]] = defaultdict(list)
    for record in records:
        groups[record.metadata.split_group].append(record)

    scenario_groups: dict[str, list[str]] = defaultdict(list)
    for group_id, group_records in groups.items():
        scenario_groups[group_records[0].metadata.scenario_id].append(group_id)

    assignment: dict[str, str] = {}
    assigned_rows = {"train": 0, "valid": 0, "test": 0}
    remaining: list[str] = []

    for _scenario_id, group_ids in sorted(scenario_groups.items()):
        ordered = sorted(
            group_ids, key=lambda group: (len(groups[group]), _stable_score(group, seed))
        )
        for split_name, group_id in zip(("test", "valid"), ordered[:2], strict=True):
            assignment[group_id] = split_name
            assigned_rows[split_name] += len(groups[group_id])
        remaining.extend(ordered[2:])

    targets = {
        "train": len(records) * 0.80,
        "valid": len(records) * 0.10,
        "test": len(records) * 0.10,
    }
    remaining.sort(key=lambda group: (-len(groups[group]), _stable_score(group, seed)))
    for group_id in remaining:
        split_name = max(
            assigned_rows,
            key=lambda name: (targets[name] - assigned_rows[name]) / max(targets[name], 1),
        )
        assignment[group_id] = split_name
        assigned_rows[split_name] += len(groups[group_id])

    splits: dict[str, list[DatasetRecord]] = {"train": [], "valid": [], "test": []}
    for group_id, group_records in groups.items():
        splits[assignment[group_id]].extend(group_records)

    for name in splits:
        splits[name].sort(key=lambda record: _stable_score(record.id, seed))

    return splits


def validate_split_groups(splits: dict[str, list[DatasetRecord]]) -> None:
    ownership: dict[str, str] = {}
    for split_name, records in splits.items():
        for record in records:
            group = record.metadata.split_group
            previous = ownership.setdefault(group, split_name)
            if previous != split_name:
                raise ValueError(f"split group {group} appears in {previous} and {split_name}")


def split_file(dataset_path: Path, output_dir: Path, seed: int = 42) -> dict[str, int]:
    records = read_jsonl(dataset_path, DatasetRecord)
    splits = group_aware_split(records, seed=seed)
    validate_split_groups(splits)
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        name: write_jsonl(output_dir / f"{name}.jsonl", split_records)
        for name, split_records in splits.items()
    }


def split_summary(splits: dict[str, list[DatasetRecord]]) -> dict[str, object]:
    return {
        split: {
            "rows": len(records),
            "intents": dict(Counter(record.intent.value for record in records)),
            "scenarios": len({record.metadata.scenario_id for record in records}),
            "groups": len({record.metadata.split_group for record in records}),
        }
        for split, records in splits.items()
    }
