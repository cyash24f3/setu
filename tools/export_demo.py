"""Build the browser-only BoliDesk release using the exact recorded split."""

import argparse
import json
from pathlib import Path

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.schema import PAYMENT_ALIASES, SetuOutput

ROOT = Path(__file__).resolve().parents[1]


def export(evaluate: bool = False) -> None:
    splits = group_aware_split(generate_dataset())
    train = splits["train"]
    test = {item.id: item for item in splits["test"]}
    assert len(train) == 4800 and len(test) == 600
    if evaluate:
        print(json.dumps([[r.text, r.intent, r.category, r.issue_type] for r in test.values()]))
        return
    cases = {}
    for release in ("q8", "q4km"):
        report = ROOT / f"reports/qwen35_2b_{release}_equivalence_50.json"
        for item in json.loads(report.read_text())["details"]:
            row = test[item["id"]]
            assert row.metadata.scenario_id == item["scenario_id"]
            case = cases.setdefault(
                row.id,
                {
                    "text": row.text,
                    "topic": row.metadata.scenario_id,
                    "gold": row.training_output().model_dump(mode="json"),
                },
            )
            assert release not in case
            case[release] = item["parsed"]
            if item["parsed"]:
                assert (
                    sum(value == item["parsed"].get(key) for key, value in case["gold"].items())
                    == item["gold_fields"]
                )
    assert len(cases) == 50 and all("q8" in c and "q4km" in c for c in cases.values())
    payload = {
        "examples": [[r.text, r.intent, r.category, r.issue_type] for r in train],
        "cases": list(cases.values()),
        "attributes": [
            [r.urgency, r.sentiment, r.language_mix, r.resolution_requested] for r in train
        ],
        "products": sorted({r.product_name for r in train if r.product_name}),
        "payments": {key: sorted(values) for key, values in PAYMENT_ALIASES.items()},
        "schema": SetuOutput.model_json_schema(),
    }
    (ROOT / "demo/data.json").write_text(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-rows", action="store_true")
    export(parser.parse_args().test_rows)
