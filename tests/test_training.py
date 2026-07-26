from pathlib import Path

from setu.training import run_training, validate_training_config


def test_reference_configs_are_valid() -> None:
    root = Path(__file__).parent.parent
    for name in ("train_2b_smoke.yaml", "train_2b_reference.yaml", "train_4b_final.yaml"):
        payload = validate_training_config(root / "configs" / name)
        assert payload["fine_tune_type"] == "lora"


def test_dry_run_builds_mlx_command() -> None:
    root = Path(__file__).parent.parent
    command = run_training(root / "configs" / "train_2b_smoke.yaml", dry_run=True)
    assert command[2:4] == ["mlx_lm", "lora"]
    assert "--train" in command
