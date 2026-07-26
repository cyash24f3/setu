from setu.evaluation.parser import parse_strict

VALID_JSON = (
    '{"intent":"complaint","category":"payments","issue_type":"upi_failed",'
    '"urgency":"medium","sentiment":"negative","language_mix":"balanced",'
    '"order_id":null,"product_name":null,"payment_method":"upi",'
    '"resolution_requested":"information"}'
)


def test_strict_parser_accepts_exact_schema() -> None:
    result = parse_strict(VALID_JSON)
    assert result.valid
    assert result.value is not None
    assert result.value.issue_type == "upi_failed"


def test_strict_parser_rejects_prose_wrapper() -> None:
    result = parse_strict(f"Here is the answer: {VALID_JSON}")
    assert result.error_type == "invalid_json"


def test_strict_parser_rejects_missing_field() -> None:
    result = parse_strict('{"intent":"complaint"}')
    assert result.error_type == "schema_error"


def test_strict_parser_rejects_extra_field() -> None:
    result = parse_strict(VALID_JSON[:-1] + ',"reason":"because"}')
    assert result.error_type == "schema_error"
