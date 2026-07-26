from setu.data.generate import generate_dataset
from setu.evaluation.metrics import evaluate
from setu.evaluation.predictions import PredictionRecord
from setu.prompting import PROMPT_VERSION


def test_perfect_predictions_score_one() -> None:
    gold = generate_dataset()[:12]
    predictions = [
        PredictionRecord(
            id=record.id,
            model_id="perfect",
            prompt_version=PROMPT_VERSION,
            raw_output=record.training_output().canonical_json(),
            parsed=record.training_output(),
            latency_ms=1.0,
        )
        for record in gold
    ]
    report = evaluate(gold, predictions)
    assert report["parse_and_schema_validity"] == 1.0
    assert report["exact_object_match"] == 1.0
    assert report["mean_correct_fields"] == 10.0


def test_missing_prediction_raises() -> None:
    gold = generate_dataset()[:2]
    predictions = [
        PredictionRecord(
            id=gold[0].id,
            model_id="partial",
            prompt_version=PROMPT_VERSION,
            raw_output="",
            parsed=None,
            error_type="empty_output",
            latency_ms=1.0,
        )
    ]
    try:
        evaluate(gold, predictions)
    except ValueError as exc:
        assert "missing predictions" in str(exc)
    else:
        raise AssertionError("expected missing prediction error")


def test_partial_evaluation_reports_coverage() -> None:
    gold = generate_dataset()[:2]
    prediction = PredictionRecord(
        id=gold[0].id,
        model_id="partial",
        prompt_version=PROMPT_VERSION,
        raw_output=gold[0].training_output().canonical_json(),
        parsed=gold[0].training_output(),
        latency_ms=1.0,
    )

    report = evaluate(gold, [prediction], allow_partial=True)

    assert report["rows"] == 1
    assert report["gold_rows"] == 2
    assert report["coverage"] == 0.5
