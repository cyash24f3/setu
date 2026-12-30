"""Fit the existing linear SVM route head with word and subword features."""

import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.taxonomy import DESK_ROUTES


def samples():
    aux = [
        json.loads(line) for line in Path("data/routing/paraphrases.jsonl").read_text().splitlines()
    ]
    fixed = group_aware_split(generate_dataset())
    train = [(r.text, r.metadata.scenario_id, 1) for r in fixed["train"]]
    train.extend((r["text"], r["topic"], 3) for r in aux if r["style"] < 8)
    calibration = [(r["text"], r["topic"]) for r in aux if r["style"] >= 8]
    return train, calibration, fixed


def train_router():
    train, _, _ = samples()
    texts, labels, weights = zip(*train, strict=True)
    script = """import {features} from './demo/normalize.mjs';
    import {readFileSync} from 'node:fs';
    console.log(JSON.stringify(JSON.parse(readFileSync(0,'utf8')).map(t=>features(t).join(' '))))"""
    tokens = json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", script], input=json.dumps(texts).encode()
        )
    )
    vec = TfidfVectorizer(lowercase=False, min_df=2, token_pattern=r"\S+", binary=True)
    x = vec.fit_transform(tokens)
    model = LinearSVC(C=3, random_state=42, max_iter=5000).fit(x, labels, sample_weight=weights)
    terms = {}
    for term, weight, column in zip(
        vec.get_feature_names_out(), vec.idf_, model.coef_.T, strict=True
    ):
        sparse = []
        for i in np.flatnonzero(abs(column) >= 0.025):
            sparse.extend([int(i), round(float(column[i]), 5)])
        terms[term] = [round(float(weight), 5), sparse]
    output = dict(
        routes=[DESK_ROUTES[k] for k in model.classes_],
        bias=model.intercept_.round(6).tolist(),
        terms=terms,
    )
    Path("demo/router.json").write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    train_router()
