"""Serialize the fitted sklearn vocabulary and linear heads."""

import json
from pathlib import Path

from classifiers import fit

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split


def export(vec, models):
    payload = {
        "terms": vec.get_feature_names_out().tolist(),
        "idf": vec.idf_.round(7).tolist(),
        "heads": {
            key: dict(
                labels=model.classes_.tolist(),
                bias=model.intercept_.tolist(),
                weights=model.coef_.round(7).tolist(),
            )
            for key, model in models.items()
        },
    }
    Path("demo/linear.json").write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    fit("svm", group_aware_split(generate_dataset())["train"], export)
