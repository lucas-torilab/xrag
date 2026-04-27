.PHONY: sync lint format check unit-test parser parser-smoke precommit-install precommit-run

sync:
	uv sync

lint:
	uv run ruff check .

format:
	uv run ruff format .

check: lint
	python3 -m compileall xrag examples tools

unit-test:
	uv run pytest tests/unit -q

parser:
	uv run python -m xrag.cli parser --config configs/baseline.yml --pretty

parser-smoke:
	uv run python -m xrag.cli parser --config configs/baseline.yml --output-dir data/artifacts/smoke-test --pretty

precommit-install:
	uv run pre-commit install

precommit-run:
	uv run pre-commit run --all-files
