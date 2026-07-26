from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

from setu.evaluation.metrics import ALL_FIELDS
from setu.evaluation.parser import parse_strict
from setu.prompting import SYSTEM_PROMPT


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_prompt(text: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def complete(endpoint: str, text: str) -> tuple[str, float]:
    body = json.dumps(
        {
            "prompt": build_prompt(text),
            "temperature": 0,
            "n_predict": 180,
            "seed": 42,
            "cache_prompt": True,
            "stream": False,
        }
    ).encode()
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    return str(payload["content"]), (time.perf_counter() - started) * 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mlx-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8081/completion")
    args = parser.parse_args()

    records = read_jsonl(args.dataset)
    mlx_by_id = {row["id"]: row for row in read_jsonl(args.mlx_predictions)}
    selected: list[dict[str, Any]] = []
    seen_scenarios: set[str] = set()
    for record in records:
        scenario = str(record["metadata"]["scenario_id"])
        if scenario not in seen_scenarios:
            selected.append(record)
            seen_scenarios.add(scenario)

    rows: list[dict[str, Any]] = []
    for record in selected:
        raw, latency_ms = complete(args.endpoint, str(record["text"]))
        parsed_result = parse_strict(raw)
        parsed = parsed_result.value.model_dump(mode="json") if parsed_result.value else None
        mlx = mlx_by_id[record["id"]]["parsed"]
        gold = {field: record[field] for field in ALL_FIELDS}
        mlx_fields = sum(parsed[field] == mlx[field] for field in ALL_FIELDS) if parsed else 0
        gold_fields = sum(parsed[field] == gold[field] for field in ALL_FIELDS) if parsed else 0
        rows.append(
            {
                "id": record["id"],
                "scenario_id": record["metadata"]["scenario_id"],
                "raw_output": raw,
                "parsed": parsed,
                "parse_error": parsed_result.error_type,
                "mlx_exact": parsed == mlx,
                "mlx_fields": mlx_fields,
                "gold_exact": parsed == gold,
                "gold_fields": gold_fields,
                "latency_ms": latency_ms,
            }
        )

    total = len(rows)
    valid = [row for row in rows if row["parsed"] is not None]
    latencies = [float(row["latency_ms"]) for row in rows]
    report = {
        "canary_design": "one held-out row per scenario_id",
        "rows": total,
        "schema_valid_rate": len(valid) / total,
        "exact_mlx_agreement": sum(row["mlx_exact"] for row in rows) / total,
        "mean_mlx_fields": sum(row["mlx_fields"] for row in rows) / total,
        "exact_gold_rate": sum(row["gold_exact"] for row in rows) / total,
        "mean_gold_fields": sum(row["gold_fields"] for row in rows) / total,
        "latency_ms": {
            "p50": statistics.median(latencies),
            "p95": sorted(latencies)[max(0, int(total * 0.95) - 1)],
            "max": max(latencies),
        },
        "details": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))


if __name__ == "__main__":
    main()
