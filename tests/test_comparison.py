import json
from pathlib import Path
from uuid import uuid4

import pytest

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.schema import SetuOutput, Urgency
from tools.benchmark import aligned, challenge, score
from tools.collect import Review, combine, normalize


def test_fixed_sets_and_qwen_scores() -> None:
    synthetic = generate_dataset()
    shift = challenge(Path("data/challenge/shift.jsonl"))
    known = {normalize(r.text) for r in synthetic}
    shifted = {normalize(r.text) for r in shift}
    assert len(shifted) == len(shift) == 50 and known.isdisjoint(shifted)
    results = json.loads(Path("demo/benchmark.json").read_text())
    for key, rows, filename in [
        ("test", group_aware_split(synthetic)["test"], "rerun"),
        ("shift", shift, "shift"),
    ]:
        qwen = json.loads(Path(f"reports/qwen-{filename}.json").read_text())
        gold = [r.training_output().model_dump(mode="json") for r in rows]
        predictions = aligned(rows, qwen)
        for name, value in score(gold, predictions).items():
            assert results[key]["systems"]["qwen"][name] == value
        if key == "shift":
            cloud = Path("reports/gemini-shift.jsonl").read_text().splitlines()
            output = aligned(rows, {"rows": [json.loads(line) for line in cloud]})
            for name, value in score(gold, output).items():
                assert results[key]["systems"]["gemini"][name] == value
        with pytest.raises(ValueError, match="IDs"):
            aligned(rows[::-1], qwen)


def test_rejections_are_never_correct_even_on_null_fields() -> None:
    expected = dict.fromkeys(SetuOutput.model_fields)
    assert score([expected], [None])["correct"] == dict.fromkeys(expected, 0)
    assert score([expected], [None])["errors"] == {"rejected": 1}


def test_double_review() -> None:
    item = Review(
        id=uuid4(),
        author="writer",
        reviewer="second",
        consent=True,
        text="refund ka update milega kya ji",
        labels=SetuOutput(
            intent="refund_request",
            category="refunds",
            issue_type="refund_status",
            urgency="low",
            sentiment="neutral",
            language_mix="hindi_dominant",
            order_id=None,
            product_name=None,
            payment_method=None,
            resolution_requested="status_update",
        ),
    )
    other = item.model_copy(update={"reviewer": "third"})
    rows, report = combine([item, other], [])
    assert len(rows) == 1 and len(report["agreement"]) == 10
    for pair in ([item], [item, item], [item, other.model_copy(update={"reviewer": "WRITER"})]):
        with pytest.raises(ValueError):
            combine(pair, [])
    with pytest.raises(ValueError, match="duplicate"):
        combine([item, other], [item.text.upper() + "!!"])
    other.labels = other.labels.model_copy(update={"urgency": Urgency.MEDIUM})
    rows, report = combine([item, other], [])
    assert not rows and report["disagreements"][0]["fields"] == ["urgency"]
