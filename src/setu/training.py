from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

REQUIRED_CONFIG_KEYS = {
    "model",
    "data",
    "adapter_path",
    "fine_tune_type",
    "batch_size",
    "iters",
    "learning_rate",
}


def validate_training_config(config_path: Path) -> dict[str, object]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("training config must be a mapping")
    missing = REQUIRED_CONFIG_KEYS - payload.keys()
    if missing:
        raise ValueError(f"training config is missing: {', '.join(sorted(missing))}")
    if payload["fine_tune_type"] not in {"lora", "dora"}:
        raise ValueError("SETU only supports lora or dora adapter training")
    if int(payload["batch_size"]) < 1 or int(payload["iters"]) < 1:
        raise ValueError("batch_size and iters must be positive")
    return payload


def run_training(config_path: Path, dry_run: bool = False) -> list[str]:
    validate_training_config(config_path)
    command = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--config",
        str(config_path.resolve()),
        "--train",
    ]
    if not dry_run:
        subprocess.run(command, check=True)
    return command
