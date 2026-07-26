from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import ValidationError

from setu.schema import SetuOutput


@dataclass(frozen=True)
class ParseResult:
    value: SetuOutput | None
    error_type: str | None
    error_message: str | None

    @property
    def valid(self) -> bool:
        return self.value is not None


def parse_strict(raw_output: str) -> ParseResult:
    text = raw_output.strip()
    if not text:
        return ParseResult(None, "empty_output", "model returned no text")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return ParseResult(None, "invalid_json", str(exc))
    if not isinstance(payload, dict):
        return ParseResult(None, "not_an_object", "top-level JSON must be an object")
    try:
        return ParseResult(SetuOutput.model_validate(payload), None, None)
    except ValidationError as exc:
        return ParseResult(None, "schema_error", str(exc))
