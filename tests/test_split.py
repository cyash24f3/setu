from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split, validate_split_groups


def test_group_aware_split_is_exact_and_disjoint() -> None:
    splits = group_aware_split(generate_dataset())
    validate_split_groups(splits)
    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 4800,
        "valid": 600,
        "test": 600,
    }
    ids = [{record.id for record in rows} for rows in splits.values()]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]


def test_every_scenario_is_represented_in_each_split() -> None:
    splits = group_aware_split(generate_dataset())
    scenarios = [{record.metadata.scenario_id for record in records} for records in splits.values()]
    assert scenarios[0] == scenarios[1] == scenarios[2]
