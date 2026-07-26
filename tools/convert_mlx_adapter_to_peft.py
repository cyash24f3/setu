from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def convert(source: Path, destination: Path) -> None:
    tensors: dict[str, np.ndarray] = {}
    with safe_open(source / "adapters.safetensors", framework="numpy") as weights:
        for name in weights:
            if name.endswith(".lora_a"):
                suffix = ".lora_A.weight"
                stem = name.removesuffix(".lora_a")
            elif name.endswith(".lora_b"):
                suffix = ".lora_B.weight"
                stem = name.removesuffix(".lora_b")
            else:
                raise ValueError(f"Unsupported adapter tensor: {name}")

            if not stem.startswith("language_model.model."):
                raise ValueError(f"Unexpected model path: {stem}")

            module = stem.removeprefix("language_model.model.")
            target = f"base_model.model.model.language_model.{module}{suffix}"
            tensors[target] = weights.get_tensor(name).T.copy()

    destination.mkdir(parents=True, exist_ok=True)
    save_file(tensors, destination / "adapter_model.safetensors")
    config = {
        "base_model_name_or_path": "Qwen/Qwen3.5-2B",
        "bias": "none",
        "inference_mode": True,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "peft_type": "LORA",
        "r": 8,
        "target_modules": ["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
        "task_type": "CAUSAL_LM",
        "use_dora": False,
    }
    (destination / "adapter_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)


if __name__ == "__main__":
    main()
