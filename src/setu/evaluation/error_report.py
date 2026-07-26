from __future__ import annotations

import csv
import json
from pathlib import Path

from setu.data.io import read_jsonl
from setu.evaluation.metrics import ALL_FIELDS
from setu.evaluation.predictions import PredictionRecord
from setu.schema import DatasetRecord


def write_error_report(
    gold_path: Path,
    prediction_path: Path,
    output_path: Path,
) -> int:
    gold = read_jsonl(gold_path, DatasetRecord)
    predictions = read_jsonl(prediction_path, PredictionRecord)
    prediction_by_id = {prediction.id: prediction for prediction in predictions}
    rows: list[dict[str, str]] = []

    for record in gold:
        prediction = prediction_by_id.get(record.id)
        if prediction is None:
            continue
        gold_output = record.training_output()
        if prediction.parsed is None:
            differing_fields = list(ALL_FIELDS)
        else:
            differing_fields = [
                field
                for field in ALL_FIELDS
                if getattr(gold_output, field) != getattr(prediction.parsed, field)
            ]
        if not differing_fields:
            continue
        rows.append(
            {
                "id": record.id,
                "text": record.text,
                "scenario": record.metadata.scenario_id,
                "differing_fields": ",".join(differing_fields),
                "error_type": prediction.error_type or "",
                "gold_json": gold_output.canonical_json(),
                "predicted_json": (
                    prediction.parsed.canonical_json() if prediction.parsed is not None else ""
                ),
                "raw_output": prediction.raw_output,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            lineterminator="\n",
            fieldnames=[
                "id",
                "text",
                "scenario",
                "differing_fields",
                "error_type",
                "gold_json",
                "predicted_json",
                "raw_output",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "gold_rows": len(gold),
                "prediction_rows": len(predictions),
                "error_rows": len(rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(rows)
