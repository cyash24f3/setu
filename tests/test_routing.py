import json
from pathlib import Path

import pytest

from setu.taxonomy import DESK_ROUTES
from tools.benchmark import challenge
from tools.collect import normalize, synthetic_texts
from tools.field_review import CASES, messages, reconcile


def test_no_duplicate_training_or_evaluation_messages() -> None:
    texts = list(map(normalize, synthetic_texts()))
    assert len(texts) == 6000 + 50 + 510 + 150
    assert len(set(texts)) == len(texts)
    rows = challenge(CASES)
    assert len(rows) == 150
    assert len({r.metadata.scenario_id for r in rows}) == 30
    for r in rows:
        assert (r.intent, r.category, r.issue_type) == DESK_ROUTES[r.metadata.scenario_id]
        assert r.metadata.review_status == "provisional"
    train = [
        json.loads(line) for line in Path("data/routing/paraphrases.jsonl").read_text().splitlines()
    ]
    assert sum(r["style"] < 8 for r in train) == 408


def test_blind_review_needs_two_complete_matching_packets() -> None:
    blind = messages()
    assert blind == json.loads(Path("demo/review.json").read_text())
    assert all(set(r) == {"id", "text"} for r in blind)
    labels = [
        dict(id=row.id, labels=row.training_output().model_dump(mode="json"))
        for row in challenge(CASES)
    ]
    packet = dict(kind="field", messages=blind, completed=labels, reviewer="fixture1")
    other = {**packet, "reviewer": "fixture2"}
    with pytest.raises(ValueError, match="distinct"):
        reconcile(packet, packet)
    with pytest.raises(ValueError):
        reconcile(packet, {**other, "completed": labels[:-1]})
    with pytest.raises(ValueError, match="differ"):
        reconcile(packet, {**other, "messages": list(reversed(blind))})
    rows, report = reconcile(packet, other)
    assert len(rows) == 150 and not report["disagreements"]
    diff = json.loads(json.dumps(other))
    first = diff["completed"][0]["labels"]
    first["urgency"] = "low" if first["urgency"] != "low" else "medium"
    rows, report = reconcile(packet, diff)
    assert len(rows) == 149 and report["disagreements"] == {blind[0]["id"]: ["urgency"]}
