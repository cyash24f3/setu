from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from setu.data.io import read_jsonl
from setu.schema import DatasetRecord, Intent, Resolution, Sentiment, Urgency
from setu.taxonomy import INTENT_TARGETS, SCENARIOS


def normalized_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def validate_dataset(path: Path) -> dict[str, Any]:
    records = read_jsonl(path, DatasetRecord)
    errors: list[str] = []
    normalized: dict[str, list[str]] = defaultdict(list)
    split_groups: Counter[str] = Counter()
    ids: Counter[str] = Counter()
    scenario_by_id = {scenario.id: scenario for scenario in SCENARIOS}
    scenario_mismatches: list[str] = []
    semantic_mismatches: list[str] = []

    for record in records:
        ids[record.id] += 1
        normalized[normalized_text(record.text)].append(record.id)
        split_groups[record.metadata.split_group] += 1
        scenario = scenario_by_id.get(record.metadata.scenario_id)
        if scenario is None:
            scenario_mismatches.append(f"{record.id}:unknown_scenario")
        elif (
            record.intent != scenario.intent
            or record.category != scenario.category
            or record.issue_type != scenario.issue_type
        ):
            scenario_mismatches.append(f"{record.id}:scenario_label_mismatch")
        if record.metadata.split_group != record.metadata.template_family:
            scenario_mismatches.append(f"{record.id}:split_group_mismatch")
        if record.intent in {Intent.PRAISE, Intent.SPAM, Intent.OUT_OF_DOMAIN} and (
            record.urgency != Urgency.LOW or record.resolution_requested != Resolution.NONE
        ):
            semantic_mismatches.append(f"{record.id}:special_intent_action_mismatch")
        if record.intent == Intent.PRAISE and record.sentiment != Sentiment.POSITIVE:
            semantic_mismatches.append(f"{record.id}:praise_sentiment_mismatch")
        if record.intent == Intent.NEGOTIATING and (
            record.urgency != Urgency.LOW or record.resolution_requested != Resolution.DISCOUNT
        ):
            semantic_mismatches.append(f"{record.id}:negotiation_action_mismatch")
        if record.intent == Intent.SPAM and "emoji" in record.metadata.noise_tags:
            semantic_mismatches.append(f"{record.id}:spam_emoji_noise")

    duplicates = {text: ids for text, ids in normalized.items() if len(ids) > 1}
    if duplicates:
        errors.append(f"{len(duplicates)} normalized duplicate groups")
    duplicate_ids = [record_id for record_id, count in ids.items() if count > 1]
    if duplicate_ids:
        errors.append(f"{len(duplicate_ids)} duplicate record IDs")
    if scenario_mismatches:
        errors.append(f"{len(scenario_mismatches)} taxonomy or metadata mismatches")
    if semantic_mismatches:
        errors.append(f"{len(semantic_mismatches)} semantic invariant mismatches")

    intent_counts = Counter(record.intent for record in records)
    if len(records) == sum(INTENT_TARGETS.values()) and intent_counts != Counter(INTENT_TARGETS):
        errors.append("intent distribution does not match declared targets")

    field_distributions: dict[str, dict[str, int]] = {}
    for field in (
        "intent",
        "category",
        "issue_type",
        "urgency",
        "sentiment",
        "language_mix",
        "payment_method",
        "resolution_requested",
    ):
        counts = Counter(str(getattr(record, field)) for record in records)
        field_distributions[field] = dict(sorted(counts.items()))

    return {
        "path": str(path),
        "rows": len(records),
        "valid": not errors,
        "errors": errors,
        "normalized_duplicate_groups": len(duplicates),
        "duplicate_record_ids": len(duplicate_ids),
        "taxonomy_or_metadata_mismatches": len(scenario_mismatches),
        "mismatch_examples": scenario_mismatches[:20],
        "semantic_invariant_mismatches": len(semantic_mismatches),
        "semantic_mismatch_examples": semantic_mismatches[:20],
        "split_groups": len(split_groups),
        "field_distributions": field_distributions,
        "null_rates": {
            field: sum(getattr(record, field) is None for record in records) / len(records)
            for field in ("category", "issue_type", "order_id", "product_name", "payment_method")
        },
        "text_length_words": _percentiles([len(record.text.split()) for record in records]),
        "text_length_chars": _percentiles([len(record.text) for record in records]),
    }


def _percentiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p50": ordered[len(ordered) // 2],
        "p90": ordered[int(len(ordered) * 0.90)],
        "p95": ordered[int(len(ordered) * 0.95)],
        "p99": ordered[min(int(len(ordered) * 0.99), len(ordered) - 1)],
        "max": ordered[-1],
    }


def write_validation_report(dataset_path: Path, report_path: Path) -> dict[str, Any]:
    report = validate_dataset(dataset_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
