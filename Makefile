.PHONY: sync reports gate test lint build check

sync:
	uv sync --frozen --all-extras

reports:
	uv run python experiments/run_all.py

gate:
	uv run python experiments/check_gate.py

test:
	uv run pytest -q

lint:
	uv run ruff check .

build:
	uv build

check: lint reports gate test
