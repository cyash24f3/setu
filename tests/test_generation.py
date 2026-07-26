from collections import Counter

from setu.data.generate import RESOLUTION_TEXT, generate_dataset
from setu.data.io import write_jsonl
from setu.data.validate import validate_dataset
from setu.schema import Resolution
from setu.taxonomy import INTENT_TARGETS


def test_generates_exactly_6000_unique_valid_records() -> None:
    records = generate_dataset()
    assert len(records) == 6000
    assert len({record.id for record in records}) == 6000
    assert len({record.text.casefold() for record in records}) == 6000
    assert Counter(record.intent for record in records) == Counter(INTENT_TARGETS)


def test_all_optional_extractions_are_grounded() -> None:
    for record in generate_dataset():
        text = record.text.casefold()
        if record.order_id:
            assert record.order_id.casefold() in text
        if record.product_name:
            assert record.product_name.casefold() in text
        if record.resolution_requested != Resolution.NONE:
            assert any(
                phrase.casefold() in text for phrase in RESOLUTION_TEXT[record.resolution_requested]
            )


def test_generated_dataset_passes_full_validation(tmp_path) -> None:
    path = tmp_path / "setu.jsonl"
    write_jsonl(path, generate_dataset())
    report = validate_dataset(path)
    assert report["valid"] is True
    assert report["duplicate_record_ids"] == 0
    assert report["taxonomy_or_metadata_mismatches"] == 0
    assert report["semantic_invariant_mismatches"] == 0
