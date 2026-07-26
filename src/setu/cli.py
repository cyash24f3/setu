from __future__ import annotations

import argparse
import json
from pathlib import Path

from setu.data.format_sft import format_splits
from setu.data.generate import generate_to_path
from setu.data.split import split_file
from setu.data.validate import write_validation_report
from setu.demo import launch_demo
from setu.evaluation.error_report import write_error_report
from setu.evaluation.metrics import evaluate_files
from setu.evaluation.rule_baseline import run_rule_baseline
from setu.modeling import MODEL_A
from setu.predict import predict_dataset
from setu.reporting import build_data_report
from setu.review import create_review_queue
from setu.token_audit import audit_tokens
from setu.training import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="setu")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--output", type=Path, default=Path("data/generated/setu_6000.jsonl"))
    generate.add_argument("--size", type=int, default=6000)
    generate.add_argument("--seed", type=int, default=20260724)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--dataset", type=Path, default=Path("data/generated/setu_6000.jsonl"))
    prepare.add_argument("--records-dir", type=Path, default=Path("data/processed/records"))
    prepare.add_argument("--mlx-dir", type=Path, default=Path("data/processed/mlx"))
    prepare.add_argument("--seed", type=int, default=42)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--dataset", type=Path, default=Path("data/generated/setu_6000.jsonl"))
    validate.add_argument("--output", type=Path, default=Path("reports/data_validation.json"))

    report = subparsers.add_parser("data-report")
    report.add_argument("--dataset", type=Path, default=Path("data/generated/setu_6000.jsonl"))
    report.add_argument("--output-dir", type=Path, default=Path("reports/data"))

    review = subparsers.add_parser("review-queue")
    review.add_argument("--dataset", type=Path, default=Path("data/processed/records/test.jsonl"))
    review.add_argument("--output", type=Path, default=Path("data/review/review_queue.csv"))
    review.add_argument("--size", type=int, default=240)

    baseline = subparsers.add_parser("rule-baseline")
    baseline.add_argument("--dataset", type=Path, default=Path("data/processed/records/test.jsonl"))
    baseline.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/predictions/rule_baseline.jsonl"),
    )

    predict = subparsers.add_parser("predict")
    predict.add_argument("--dataset", type=Path, default=Path("data/processed/records/test.jsonl"))
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--model", default=MODEL_A)
    predict.add_argument("--adapter", type=Path)
    predict.add_argument("--limit", type=int)
    predict.add_argument("--revision")

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--gold", type=Path, default=Path("data/processed/records/test.jsonl"))
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--allow-partial", action="store_true")

    errors = subparsers.add_parser("error-report")
    errors.add_argument("--gold", type=Path, default=Path("data/processed/records/test.jsonl"))
    errors.add_argument("--predictions", type=Path, required=True)
    errors.add_argument("--output", type=Path, required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--dry-run", action="store_true")

    tokens = subparsers.add_parser("token-audit")
    tokens.add_argument("--dataset", type=Path, default=Path("data/processed/mlx/train.jsonl"))
    tokens.add_argument("--output", type=Path, default=Path("reports/token_audit_2b.json"))
    tokens.add_argument("--model", default=MODEL_A)
    tokens.add_argument("--max-seq-length", type=int, default=384)

    demo = subparsers.add_parser("demo")
    demo.add_argument("--model", default=MODEL_A)
    demo.add_argument("--adapter", type=Path)
    demo.add_argument("--share", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "generate":
        print(generate_to_path(args.output, args.size, args.seed))
    elif args.command == "prepare":
        counts = split_file(args.dataset, args.records_dir, args.seed)
        sft_counts = format_splits(args.records_dir, args.mlx_dir)
        print(json.dumps({"records": counts, "mlx": sft_counts}, indent=2))
    elif args.command == "validate":
        print(json.dumps(write_validation_report(args.dataset, args.output), indent=2))
    elif args.command == "data-report":
        print(build_data_report(args.dataset, args.output_dir))
    elif args.command == "review-queue":
        print(create_review_queue(args.dataset, args.output, args.size))
    elif args.command == "rule-baseline":
        print(run_rule_baseline(args.dataset, args.output))
    elif args.command == "predict":
        print(
            predict_dataset(
                args.dataset,
                args.output,
                args.model,
                args.adapter,
                args.limit,
                args.revision,
            )
        )
    elif args.command == "evaluate":
        print(
            json.dumps(
                evaluate_files(
                    args.gold,
                    args.predictions,
                    args.output,
                    allow_partial=args.allow_partial,
                ),
                indent=2,
            )
        )
    elif args.command == "error-report":
        print(write_error_report(args.gold, args.predictions, args.output))
    elif args.command == "train":
        print(" ".join(run_training(args.config, args.dry_run)))
    elif args.command == "token-audit":
        print(
            json.dumps(
                audit_tokens(
                    args.dataset,
                    args.output,
                    args.model,
                    args.max_seq_length,
                ),
                indent=2,
            )
        )
    elif args.command == "demo":
        launch_demo(args.model, args.adapter, args.share)


if __name__ == "__main__":
    main()
