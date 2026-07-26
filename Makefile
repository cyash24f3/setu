.PHONY: install data check smoke demo

install:
	python -m pip install -e '.[mlx,tracking,demo,dev]'

data:
	setu generate
	setu validate
	setu prepare
	setu data-report
	setu review-queue
	setu token-audit

check:
	ruff check src tests
	ruff format --check src tests
	mypy
	pytest

smoke:
	setu train --config configs/train_2b_smoke.yaml

demo:
	setu demo --model mlx-community/Qwen3.5-2B-MLX-4bit --adapter artifacts/adapters/2b-selected
