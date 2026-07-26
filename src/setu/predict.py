from __future__ import annotations

import json
from pathlib import Path

from setu.data.io import read_jsonl
from setu.evaluation.predictions import PredictionRecord
from setu.modeling import MlxSetuModel
from setu.schema import DatasetRecord


def predict_dataset(
    dataset_path: Path,
    output_path: Path,
    model_id: str,
    adapter_path: Path | None = None,
    limit: int | None = None,
    model_revision: str | None = None,
) -> int:
    records = read_jsonl(dataset_path, DatasetRecord)
    if limit is not None:
        records = records[:limit]

    completed: set[str] = set()
    if output_path.exists():
        with output_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    completed.add(PredictionRecord.model_validate_json(line).id)

    runner = MlxSetuModel(model_id, adapter_path, model_revision)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if output_path.exists() else "w"
    written = 0
    with output_path.open(mode, encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            if record.id in completed:
                continue
            prediction = runner.predict(record.id, record.text)
            handle.write(json.dumps(prediction.model_dump(mode="json"), ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            print(
                f"[{index}/{len(records)}] {record.id} "
                f"valid={prediction.parsed is not None} latency_ms={prediction.latency_ms:.0f}"
            )
    return written
