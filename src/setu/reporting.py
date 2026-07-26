from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from setu.data.io import read_jsonl, sha256
from setu.schema import DatasetRecord


def build_data_report(dataset_path: Path, output_dir: Path) -> Path:
    records = read_jsonl(dataset_path, DatasetRecord)
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ("intent", "category", "urgency", "sentiment", "language_mix")

    for field in fields:
        counts = Counter(str(getattr(record, field)) for record in records)
        labels, values = zip(*counts.most_common(), strict=True)
        figure, axis = plt.subplots(figsize=(10, 5))
        axis.bar(labels, values, color="#2563eb")
        axis.set_title(f"SETU {field.replace('_', ' ').title()} Distribution")
        axis.set_ylabel("Examples")
        axis.tick_params(axis="x", rotation=30)
        figure.tight_layout()
        figure.savefig(output_dir / f"{field}_distribution.png", dpi=150)
        plt.close(figure)

    summary = {
        "rows": len(records),
        "sha256": sha256(dataset_path),
        "unique_scenarios": len({record.metadata.scenario_id for record in records}),
        "unique_template_families": len({record.metadata.template_family for record in records}),
        "distributions": {
            field: dict(Counter(str(getattr(record, field)) for record in records))
            for field in fields
        },
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path
