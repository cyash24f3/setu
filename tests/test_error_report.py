from __future__ import annotations

import csv
from pathlib import Path

from setu.data.generate import generate_dataset
from setu.data.io import write_jsonl
from setu.evaluation.error_report import write_error_report
from setu.evaluation.predictions import PredictionRecord
from setu.prompting import PROMPT_VERSION


def test_error_report_writes_only_failures(tmp_path: Path) -> None:
    gold = generate_dataset()[:2]
    predictions = [
        PredictionRecord(
            id=gold[0].id,
            model_id="test",
            prompt_version=PROMPT_VERSION,
            raw_output=gold[0].training_output().canonical_json(),
            parsed=gold[0].training_output(),
            latency_ms=1.0,
        ),
        PredictionRecord(
            id=gold[1].id,
            model_id="test",
            prompt_version=PROMPT_VERSION,
            raw_output="not-json",
            parsed=None,
            error_type="invalid_json",
            latency_ms=1.0,
        ),
    ]
    gold_path = tmp_path / "gold.jsonl"
    prediction_path = tmp_path / "predictions.jsonl"
    output_path = tmp_path / "errors.csv"
    write_jsonl(gold_path, gold)
    write_jsonl(prediction_path, predictions)

    assert write_error_report(gold_path, prediction_path, output_path) == 1
    with output_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["id"] == gold[1].id
    assert rows[0]["error_type"] == "invalid_json"
