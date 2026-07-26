from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from setu.schema import SetuOutput


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    model_id: str
    model_revision: str | None = None
    adapter_path: str | None = None
    prompt_version: str
    raw_output: str
    parsed: SetuOutput | None
    error_type: str | None = None
    error_message: str | None = None
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
