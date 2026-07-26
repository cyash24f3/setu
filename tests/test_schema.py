import pytest
from pydantic import ValidationError

from setu.schema import DatasetRecord


def valid_payload() -> dict[str, object]:
    return {
        "id": "setu-test",
        "text": "UPI se payment fail ho rahi hai order ORD12345 ka",
        "intent": "complaint",
        "category": "payments",
        "issue_type": "upi_failed",
        "urgency": "medium",
        "sentiment": "negative",
        "language_mix": "balanced",
        "order_id": "ORD12345",
        "product_name": None,
        "payment_method": "upi",
        "resolution_requested": "information",
        "metadata": {
            "source": "test",
            "generator_version": "test",
            "scenario_id": "upi_failed",
            "template_family": "test-family",
            "style": "balanced",
            "noise_tags": [],
            "review_status": "test",
            "split_group": "test-group",
        },
    }


def test_valid_record_and_canonical_output() -> None:
    record = DatasetRecord.model_validate(valid_payload())
    output = record.training_output()
    assert output.order_id == "ORD12345"
    assert output.canonical_json().startswith('{"intent":"complaint"')


def test_rejects_ungrounded_payment_method() -> None:
    payload = valid_payload()
    payload["text"] = "payment fail ho rahi hai"
    payload["order_id"] = None
    with pytest.raises(ValidationError, match="payment_method is not grounded"):
        DatasetRecord.model_validate(payload)


def test_rejects_ungrounded_order_id() -> None:
    payload = valid_payload()
    payload["text"] = "UPI se payment fail ho rahi hai"
    with pytest.raises(ValidationError, match="order_id is not grounded"):
        DatasetRecord.model_validate(payload)


def test_rejects_extra_output_field() -> None:
    record = DatasetRecord.model_validate(valid_payload())
    output = record.training_output().model_dump()
    output["explanation"] = "extra"
    with pytest.raises(ValidationError, match="Extra inputs"):
        record.training_output().model_validate(output)


def test_rejects_unknown_issue_type() -> None:
    payload = valid_payload()
    payload["issue_type"] = "payment_problem"
    with pytest.raises(ValidationError, match="issue_type"):
        DatasetRecord.model_validate(payload)
