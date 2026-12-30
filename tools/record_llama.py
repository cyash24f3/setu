"""Record Qwen3.5-2B GGUF + LoRA predictions via llama-server (with optional GBNF grammar)."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from setu.data.generate import generate_dataset
from setu.data.split import group_aware_split
from setu.evaluation.parser import parse_strict
from setu.prompting import SYSTEM_PROMPT


def build_prompt(message: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{message}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def load_rows(dataset: str) -> list[dict[str, str]]:
    if dataset == "test":
        splits = group_aware_split(generate_dataset())
        return [{"id": r.id, "text": r.text} for r in splits["test"]]
    path = Path(dataset)
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    return [{"id": str(r["id"]), "text": str(r["text"])} for r in rows]


async def record(
    endpoint: str,
    rows: list[dict[str, str]],
    warmup_texts: list[str],
    grammar: str | None,
    concurrency: int,
    max_tokens: int,
    api_key: str | None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(max_connections=max(16, concurrency * 2))
    async with httpx.AsyncClient(timeout=120.0, headers=headers, limits=limits) as client:

        async def call_one(text: str) -> tuple[str, float]:
            payload: dict[str, Any] = {
                "prompt": build_prompt(text),
                "temperature": 0,
                "n_predict": max_tokens,
                "seed": 42,
                "cache_prompt": True,
                "stream": False,
            }
            if grammar is not None:
                payload["grammar"] = grammar
            t0 = time.perf_counter()
            resp = await client.post(endpoint, json=payload)
            resp.raise_for_status()
            ms = (time.perf_counter() - t0) * 1000.0
            return str(resp.json()["content"]), ms

        # Single-message warm latency probe (matching benchmark.py protocol).
        single_latencies_ms: list[float] = []
        for idx, text in enumerate(warmup_texts):
            _, ms = await call_one(text)
            if idx > 0:
                single_latencies_ms.append(round(ms, 3))

        # Concurrent dataset evaluation.
        sem = asyncio.Semaphore(concurrency)
        outputs: list[dict[str, Any] | None] = [None] * len(rows)
        completed = 0
        started = time.perf_counter()

        async def run_idx(i: int, row: dict[str, str]) -> None:
            nonlocal completed
            async with sem:
                raw, ms = await call_one(row["text"])
                outputs[i] = {"id": row["id"], "text": row["text"], "raw": raw, "ms": round(ms, 2)}
                completed += 1
                if completed % 50 == 0 or completed == len(rows):
                    elapsed = time.perf_counter() - started
                    print(f"  progress {completed}/{len(rows)} ({elapsed:.1f}s)", flush=True)

        await asyncio.gather(*(run_idx(i, row) for i, row in enumerate(rows)))
        wall_s = time.perf_counter() - started

    final_rows = [row for row in outputs if row is not None]
    valid = sum(parse_strict(r["raw"]).value is not None for r in final_rows)
    return {
        "backend": "llama-server-q8_0-lora-f16",
        "constrained_decoding": grammar is not None,
        "concurrency": concurrency,
        "valid": valid,
        "total": len(final_rows),
        "wall_seconds": round(wall_s, 3),
        "latency_ms": single_latencies_ms,
        "p50_ms": round(statistics.median(single_latencies_ms), 2) if single_latencies_ms else 0.0,
        "rows": final_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", default="test", help="'test' or path to JSONL dataset")
    parser.add_argument("--endpoint", default="http://127.0.0.1:18089/completion")
    parser.add_argument("--grammar-file", type=Path, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--warmup-count", type=int, default=31)
    args = parser.parse_args()

    grammar = args.grammar_file.read_text(encoding="utf-8") if args.grammar_file else None
    rows = load_rows(args.input)
    splits = group_aware_split(generate_dataset())
    warmup_texts = [r.text for r in splits["valid"][: args.warmup_count]]

    result = asyncio.run(
        record(
            endpoint=args.endpoint,
            rows=rows,
            warmup_texts=warmup_texts,
            grammar=grammar,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            api_key=args.api_key,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Saved {args.output}: valid={result['valid']}/{result['total']} "
        f"wall={result['wall_seconds']}s p50={result['p50_ms']}ms"
    )


if __name__ == "__main__":
    main()
