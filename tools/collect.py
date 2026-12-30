"""Build a private, independently double-labelled evaluation set from contribution files."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from setu.data.generate import generate_dataset
from setu.schema import DatasetRecord, SetuOutput
from setu.taxonomy import DESK_ROUTES


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    author: str = Field(pattern=r"^[a-zA-Z0-9_-]{2,32}$")
    reviewer: str = Field(pattern=r"^[a-zA-Z0-9_-]{2,32}$")
    consent: Literal[True]
    text: str = Field(min_length=12, max_length=600)
    labels: SetuOutput


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


def synthetic_texts():
    yield from (r.text for r in generate_dataset())
    for path in (
        "data/challenge/shift.jsonl",
        "data/routing/field.jsonl",
        "data/routing/paraphrases.jsonl",
    ):
        yield from (json.loads(line)["text"] for line in Path(path).read_text().splitlines())


def combine(reviews, blocked):
    groups = defaultdict(list)
    for r in reviews:
        groups[r.id].append(r)
    if not groups:
        raise ValueError("No reviewer files")
    seen = {normalize(text) for text in blocked}
    agreement = Counter()
    mistakes = []
    rows = []
    for uid, pair in groups.items():
        if len(pair) != 2:
            raise ValueError(f"{uid} needs two reviews")
        a, b = pair
        if (a.author, a.text) != (b.author, b.text) or len(
            {a.author.lower(), a.reviewer.lower(), b.reviewer.lower()}
        ) != 3:
            raise ValueError(f"{uid} needs the same original and three distinct aliases")
        text = unicodedata.normalize("NFKC", a.text).strip()
        if not normalize(text) or normalize(text) in seen:
            raise ValueError(f"{uid} duplicate or empty text")
        seen.add(normalize(text))
        for r in pair:
            label = r.labels
            if not any(
                (label.intent, label.category, label.issue_type) == route
                for route in DESK_ROUTES.values()
            ):
                raise ValueError(f"{uid} unknown route")
            if any(v and v not in text for v in (label.order_id, label.product_name)):
                raise ValueError(f"{uid} must copy entities exactly")
            DatasetRecord(
                id=str(uid),
                text=text,
                **label.model_dump(),
                metadata=dict(
                    source="human",
                    generator_version="1",
                    scenario_id="human",
                    template_family=str(uid),
                    style="independent",
                    split_group=str(uid),
                ),
            )
        diff = [k for k in SetuOutput.model_fields if getattr(a.labels, k) != getattr(b.labels, k)]
        agreement.update(k for k in SetuOutput.model_fields if k not in diff)
        if diff:
            mistakes.append({"id": str(uid), "fields": diff})
        else:
            rows.append(
                dict(
                    id=str(uid),
                    text=text,
                    source="human",
                    style="independent",
                    topic=a.labels.issue_type or "praise",
                    **a.labels.model_dump(),
                )
            )
    return rows, dict(total=len(groups), agreement=dict(agreement), disagreements=mistakes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    folder = args.directory.resolve()
    if folder.is_relative_to(Path("demo").resolve()):
        parser.error("Keep contributions outside the public site")
    blocked = synthetic_texts()
    original = [
        Review.model_validate_json(p.read_text()) for p in sorted(folder.glob("labels-*.json"))
    ]
    rows, report = combine(original, blocked)
    (folder / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["disagreements"]:
        parser.error("Resolve disagreements before freezing a set. See agreement.json")
    with (folder / "human.jsonl").open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
