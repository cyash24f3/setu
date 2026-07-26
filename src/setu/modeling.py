from __future__ import annotations

import time
from pathlib import Path
from threading import Lock
from typing import Any, cast

from setu.evaluation.parser import parse_strict
from setu.evaluation.predictions import PredictionRecord
from setu.prompting import PROMPT_VERSION, SYSTEM_PROMPT

MODEL_A = "mlx-community/Qwen3.5-2B-MLX-4bit"
MODEL_B = "mlx-community/Qwen3.5-4B-MLX-4bit"


class MlxSetuModel:
    def __init__(
        self,
        model_id: str,
        adapter_path: Path | None = None,
        model_revision: str | None = None,
    ) -> None:
        try:
            import mlx.core as mx
            from mlx_lm import load
        except ImportError as exc:
            raise RuntimeError(
                "Install the MLX dependencies with: pip install -e '.[mlx]'"
            ) from exc

        self.model_id = model_id
        self.adapter_path = adapter_path
        self.model_revision = model_revision
        self._mx = mx
        self._stream = mx.new_thread_unsafe_stream(mx.default_device())
        self._lock = Lock()
        mx.set_default_stream(self._stream)
        load_kwargs: dict[str, Any] = {}
        if adapter_path is not None:
            load_kwargs["adapter_path"] = str(adapter_path)
        if model_revision is not None:
            load_kwargs["revision"] = model_revision
        loaded = load(model_id, **load_kwargs)
        self.model, self.tokenizer = cast(tuple[Any, Any], loaded)

    def format_prompt(self, text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            return cast(
                str,
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ),
            )
        except TypeError:
            return cast(
                str,
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                ),
            )

    def predict(self, record_id: str, text: str, max_tokens: int = 180) -> PredictionRecord:
        from mlx_lm import generate

        prompt = self.format_prompt(text)
        started = time.perf_counter()
        with self._lock:
            self._mx.set_default_stream(self._stream)
            raw_output = generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                verbose=False,
            )
        latency_ms = (time.perf_counter() - started) * 1000
        parsed = parse_strict(raw_output)
        return PredictionRecord(
            id=record_id,
            model_id=self.model_id,
            model_revision=self.model_revision,
            adapter_path=str(self.adapter_path) if self.adapter_path else None,
            prompt_version=PROMPT_VERSION,
            raw_output=raw_output,
            parsed=parsed.value,
            error_type=parsed.error_type,
            error_message=parsed.error_message,
            latency_ms=latency_ms,
            input_tokens=len(self.tokenizer.encode(prompt)),
            output_tokens=len(self.tokenizer.encode(raw_output)),
        )
