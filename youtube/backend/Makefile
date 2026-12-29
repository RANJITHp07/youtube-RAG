.DEFAULT_GOAL := help

.PHONY: help install api format lint typecheck test check

help: ## List available commands
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  make %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install dependencies
	uv sync

api: ## Run the API on http://localhost:8000
	uv run uvicorn app.api.main:create_app --factory --reload --port 8000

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
