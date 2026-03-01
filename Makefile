.PHONY: install dev test run-api run-graph check-providers lint fmt

install:
	uv sync

dev:
	uv sync --extra dev

test:
	uv run pytest tests/ -v

run-api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

run-graph:
	uv run python scripts/run_graph.py

check-providers:
	uv run python scripts/test_providers.py

lint:
	uv run ruff check src/ tests/

fmt:
	uv run ruff format src/ tests/
