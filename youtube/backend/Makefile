.DEFAULT_GOAL := help

# Passed to recipes through the environment, so special characters in a URL are safe.
export URL

.PHONY: help install ingest format lint typecheck test check

help: ## List available commands
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install dependencies
	uv sync

ingest: ## Store a video: make ingest URL="https://youtu.be/ID"
	@test -n "$$URL" || { echo 'Usage: make ingest URL="https://youtu.be/ID"'; exit 1; }
	uv run python main.py "$$URL"

format: ## Format code and apply safe lint fixes
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Check lint and formatting
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## Run mypy
	uv run mypy

test: ## Run tests
	uv run pytest

check: lint typecheck test ## Run all checks, as CI should
