from __future__ import annotations

from pathlib import Path

from setu.data.io import read_jsonl, write_jsonl
from setu.prompting import SYSTEM_PROMPT
from setu.schema import DatasetRecord


def to_sft_record(record: DatasetRecord) -> dict[str, object]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": record.text},
            {"role": "assistant", "content": record.training_output().canonical_json()},
        ]
    }


def format_splits(input_dir: Path, output_dir: Path) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for name in ("train", "valid", "test"):
        records = read_jsonl(input_dir / f"{name}.jsonl", DatasetRecord)
        counts[name] = write_jsonl(
            output_dir / f"{name}.jsonl",
            (to_sft_record(record) for record in records),
        )
    return counts
