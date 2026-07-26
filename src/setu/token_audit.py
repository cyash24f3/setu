from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np

from setu.modeling import MODEL_A


def audit_tokens(
    dataset_path: Path,
    output_path: Path,
    model_id: str = MODEL_A,
    max_seq_length: int = 384,
) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the MLX dependencies with: pip install -e '.[mlx]'") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    lengths: list[int] = []
    over_limit: list[dict[str, int]] = []
    role_tokens: Counter[str] = Counter()

    with dataset_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            payload = json.loads(line)
            messages = payload["messages"]
            encoded = cast(
                Any,
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                ),
            )
            token_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            length = len(token_ids)
            lengths.append(length)
            for message in messages:
                role_tokens[message["role"]] += len(tokenizer.encode(message["content"]))
            if length > max_seq_length:
                over_limit.append({"line": line_number, "tokens": length})

    if not lengths:
        raise ValueError("token audit dataset is empty")

    array = np.asarray(lengths)
    report: dict[str, Any] = {
        "dataset": str(dataset_path),
        "model_id": model_id,
        "records": len(lengths),
        "max_seq_length": max_seq_length,
        "minimum": int(array.min()),
        "mean": round(float(array.mean()), 2),
        "p50": int(np.percentile(array, 50)),
        "p95": int(np.percentile(array, 95)),
        "p99": int(np.percentile(array, 99)),
        "maximum": int(array.max()),
        "over_limit_count": len(over_limit),
        "over_limit_examples": over_limit[:20],
        "untemplated_role_token_totals": dict(role_tokens),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
