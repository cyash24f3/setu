"""Train-only, multi-head baselines. No test IDs or metadata enter predict()."""

import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.schema import PAYMENT_ALIASES

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
HEADS = ("urgency", "sentiment", "language_mix", "resolution_requested")
ROUTE = ("intent", "category", "issue_type")
ORDER = re.compile(
    r"(?<!\w)(?:ORD\d{5,12}|IN-\d{5,6}|#\d{5,6}|(?<=order )\d{6,12}|"
    r"(?<=reference )\d{6,12}|(?<=order ID )\d{6,12})\b",
    re.I,
)


def entities(train):
    products = sorted({r.product_name for r in train if r.product_name}, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, products)) + r")\b", re.I)
    methods = [
        (re.compile(r"\b" + re.escape(a) + r"\b", re.I), p)
        for p, aliases in PAYMENT_ALIASES.items()
        for a in sorted(aliases)
    ]

    def extract(text, intent):
        if intent in {"spam", "out_of_domain"}:
            text = ""
        order, product = ORDER.search(text), pattern.search(text)
        return dict(
            order_id=order[0] if order else None,
            product_name=product[0] if product else None,
            payment_method=next((p for regex, p in methods if regex.search(text)), None),
        )

    return extract


def transformer():
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
    model = AutoModel.from_pretrained(ENCODER, revision=REVISION).eval()

    @torch.inference_mode()
    def encode(texts):
        inputs = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        vectors = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize((vectors * mask).sum(1) / mask.sum(1)).numpy()

    return encode


def fit(name, train, export=None):
    texts = [r.text for r in train]
    if name == "minilm":
        encode = transformer()
        matrix = np.vstack([encode(texts[i : i + 32]) for i in range(0, len(texts), 32)])
    else:
        vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]"
        )
        matrix = vec.fit_transform(texts)
        encode = vec.transform
    labels = {
        "route": [json.dumps([getattr(r, k) for k in ROUTE]) for r in train],
        **{k: [getattr(r, k).value for r in train] for k in HEADS},
    }
    models = {
        k: LinearSVC(C=3, random_state=42, max_iter=5000).fit(matrix, y) for k, y in labels.items()
    }
    if export:
        export(vec, models)
    extract = entities(train)

    def predict(text):
        features = encode([text])
        route = json.loads(models["route"].predict(features)[0])
        return {
            **dict(zip(ROUTE, route, strict=True)),
            **extract(text, route[0]),
            **{k: str(models[k].predict(features)[0]) for k in HEADS},
        }

    return predict


if __name__ == "__main__":
    name, output, *files = sys.argv[1:]
    splits = group_aware_split(generate_dataset())
    predict = fit(name, splits["train"])
    predict(splits["valid"][0].text)
    times = []
    for r in splits["valid"][1:31]:
        start = time.perf_counter()
        predict(r.text)
        times.append((time.perf_counter() - start) * 1000)
    rows = (
        [dict(id=r.id, text=r.text) for r in splits["test"]]
        if not files
        else [json.loads(line) for f in files for line in Path(f).read_text().splitlines()]
    )
    results = [dict(id=r["id"], text=r["text"], parsed=predict(r["text"])) for r in rows]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path(output).write_text(
        json.dumps(
            dict(
                rows=results,
                latency_ms=times,
                peak_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
            ),
            ensure_ascii=False,
        )
        + "\n"
    )
