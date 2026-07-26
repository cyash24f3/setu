from __future__ import annotations

from pathlib import Path

import pytest

from setu.token_audit import audit_tokens


def test_token_audit_rejects_empty_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyTokenizer:
        @classmethod
        def from_pretrained(cls, model_id: str) -> EmptyTokenizer:
            return cls()

    import transformers

    monkeypatch.setattr(transformers, "AutoTokenizer", EmptyTokenizer)
    dataset = tmp_path / "empty.jsonl"
    dataset.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        audit_tokens(dataset, tmp_path / "report.json")
