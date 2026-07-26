from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score

from setu.data.io import read_jsonl
from setu.evaluation.predictions import PredictionRecord
from setu.schema import DatasetRecord, SetuOutput

CATEGORICAL_FIELDS = (
    "intent",
    "category",
    "issue_type",
    "urgency",
    "sentiment",
    "language_mix",
    "payment_method",
    "resolution_requested",
)
EXTRACTION_FIELDS = ("order_id", "product_name")
ALL_FIELDS = CATEGORICAL_FIELDS + EXTRACTION_FIELDS


def _value(output: SetuOutput | None, field: str) -> str:
    if output is None:
        return "__invalid__"
    value = getattr(output, field)
    return "__null__" if value is None else str(value)


def _normalize_entity(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.casefold().strip()
    value = re.sub(r"[^\w]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _field_correct(gold: DatasetRecord, prediction: SetuOutput | None, field: str) -> bool:
    if prediction is None:
        return False
    gold_value = getattr(gold, field)
    pred_value = getattr(prediction, field)
    if field in EXTRACTION_FIELDS:
        return _normalize_entity(gold_value) == _normalize_entity(pred_value)
    return bool(gold_value == pred_value)


def _bootstrap_accuracy(
    correctness: list[bool],
    seed: int = 42,
    samples: int = 1000,
) -> dict[str, float]:
    if not correctness:
        return {"low": math.nan, "high": math.nan}
    rng = random.Random(seed)
    n = len(correctness)
    estimates = []
    for _ in range(samples):
        estimates.append(sum(correctness[rng.randrange(n)] for _ in range(n)) / n)
    estimates.sort()
    return {
        "low": estimates[int(samples * 0.025)],
        "high": estimates[min(int(samples * 0.975), samples - 1)],
    }


def evaluate(
    gold_records: list[DatasetRecord],
    predictions: list[PredictionRecord],
    allow_partial: bool = False,
) -> dict[str, Any]:
    prediction_by_id = {record.id: record for record in predictions}
    missing = [record.id for record in gold_records if record.id not in prediction_by_id]
    if missing and not allow_partial:
        raise ValueError(f"missing predictions for {len(missing)} records; first={missing[0]}")

    aligned = [
        (gold, prediction_by_id[gold.id]) for gold in gold_records if gold.id in prediction_by_id
    ]
    if not aligned:
        raise ValueError("no predictions align with the gold dataset")
    valid_count = sum(prediction.parsed is not None for _, prediction in aligned)
    field_metrics: dict[str, Any] = {}
    field_correctness: dict[str, list[bool]] = {}

    for field in ALL_FIELDS:
        gold_values = [_value(gold.training_output(), field) for gold, _ in aligned]
        predicted_values = [_value(prediction.parsed, field) for _, prediction in aligned]
        correctness = [
            _field_correct(gold, prediction.parsed, field) for gold, prediction in aligned
        ]
        field_correctness[field] = correctness
        field_metrics[field] = {
            "accuracy": float(accuracy_score(gold_values, predicted_values)),
            "macro_f1": float(
                f1_score(gold_values, predicted_values, average="macro", zero_division=0)
            ),
            "confidence_interval_95": _bootstrap_accuracy(correctness),
            "classification_report": classification_report(
                gold_values,
                predicted_values,
                output_dict=True,
                zero_division=0,
            ),
        }

    exact_correctness = [
        all(field_correctness[field][index] for field in ALL_FIELDS)
        for index in range(len(aligned))
    ]
    correct_field_counts = [
        sum(field_correctness[field][index] for field in ALL_FIELDS)
        for index in range(len(aligned))
    ]

    errors = Counter(prediction.error_type or "none" for _, prediction in aligned)
    latencies = sorted(prediction.latency_ms for _, prediction in aligned)
    slices = _slice_metrics(aligned, field_correctness)

    return {
        "rows": len(aligned),
        "gold_rows": len(gold_records),
        "coverage": len(aligned) / len(gold_records),
        "parse_and_schema_validity": valid_count / len(aligned),
        "error_types": dict(errors),
        "exact_object_match": sum(exact_correctness) / len(exact_correctness),
        "exact_object_confidence_interval_95": _bootstrap_accuracy(exact_correctness),
        "mean_correct_fields": float(np.mean(correct_field_counts)),
        "field_metrics": field_metrics,
        "latency_ms": {
            "p50": _percentile(latencies, 0.50),
            "p90": _percentile(latencies, 0.90),
            "p95": _percentile(latencies, 0.95),
            "max": latencies[-1],
        },
        "slices": slices,
    }


def _percentile(values: list[float], fraction: float) -> float:
    return values[min(int(len(values) * fraction), len(values) - 1)]


def _slice_metrics(
    aligned: list[tuple[DatasetRecord, PredictionRecord]],
    correctness: dict[str, list[bool]],
) -> dict[str, Any]:
    slice_members: dict[str, list[int]] = defaultdict(list)
    for index, (gold, _) in enumerate(aligned):
        slice_members[f"intent:{gold.intent.value}"].append(index)
        slice_members[f"language:{gold.language_mix.value}"].append(index)
        slice_members[f"urgency:{gold.urgency.value}"].append(index)
        slice_members[f"order_present:{gold.order_id is not None}"].append(index)
        slice_members[f"product_present:{gold.product_name is not None}"].append(index)
        slice_members[f"payment_present:{gold.payment_method is not None}"].append(index)
        for tag in gold.metadata.noise_tags:
            slice_members[f"noise:{tag}"].append(index)

    results: dict[str, Any] = {}
    for name, members in sorted(slice_members.items()):
        if not members:
            continue
        results[name] = {
            "rows": len(members),
            "exact_object_match": sum(
                all(correctness[field][index] for field in ALL_FIELDS) for index in members
            )
            / len(members),
            "intent_accuracy": sum(correctness["intent"][index] for index in members)
            / len(members),
            "issue_type_accuracy": sum(correctness["issue_type"][index] for index in members)
            / len(members),
        }
    return results


def evaluate_files(
    gold_path: Path,
    prediction_path: Path,
    output_path: Path,
    allow_partial: bool = False,
) -> dict[str, Any]:
    gold = read_jsonl(gold_path, DatasetRecord)
    predictions = read_jsonl(prediction_path, PredictionRecord)
    report = evaluate(gold, predictions, allow_partial=allow_partial)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
