"""Record the published MLX adapter, keeping batch throughput separate from latency."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from mlx_lm.generate import batch_generate

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.modeling import MODEL_A, MlxSetuModel

REVISION = "93760be4f1f69842a46bc13dbdc0f19e291392a3"
ADAPTER = Path("artifacts/adapters/2b-selected")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    splits = group_aware_split(generate_dataset())
    rows = (
        [json.loads(line) for line in args.input.read_text().splitlines()]
        if args.input
        else [dict(id=r.id, text=r.text) for r in splits["test"]]
    )
    model = MlxSetuModel(MODEL_A, ADAPTER, REVISION)
    model.predict("warmup", splits["valid"][0].text)
    times = [model.predict(r.id, r.text).latency_ms for r in splits["valid"][1:31]]
    outputs = []
    started = time.perf_counter()
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        prompts = [model.tokenizer.encode(model.format_prompt(r["text"])) for r in batch]
        result = batch_generate(model.model, model.tokenizer, prompts, max_tokens=180)
        outputs.extend(
            dict(id=r["id"], text=r["text"], raw=raw)
            for r, raw in zip(batch, result.texts, strict=True)
        )
        print(len(outputs), round(time.perf_counter() - started, 1), flush=True)
    elapsed = time.perf_counter() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args.output.write_text(
        json.dumps(
            dict(
                rows=outputs,
                latency_ms=times,
                seconds=elapsed,
                peak_mib=rss / (1048576 if sys.platform == "darwin" else 1024),
                revision=REVISION,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
