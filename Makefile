# spiral-selfcal Makefile
# ---------------------------------------------------------
# Convenience targets for project setup, linting, testing, and more.
# ---------------------------------------------------------

.PHONY: all sync deps lint format test docs docker-build docker-run clean help

all: sync ## Install dependencies and run initial checks

sync: ## Install dependencies with uv
	uv sync

deps: ## Install all dependencies (including dev)
	uv sync --all-extras

lint: ## Run ruff linter
	uv run ruff check .

format: ## Run ruff formatter
	uv run ruff format .

check: lint format ## Run both lint and format

test: ## Run pytest (includes intentional xfails)
	uv run pytest -q

test-cpu: ## Run CPU-only tests (skip GPU markers)
	uv run pytest -q -m "not gpu"

test-dev: ## Run tests with coverage
	uv run pytest --cov=src

mypy: ## Run type checking with mypy
	uv run mypy src/

precommit: ## Run pre-commit hooks on all files
	uv run pre-commit run --all-files

ci: sync lint test mypy ## Simulate CI pipeline (CPU-only)

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "} {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'
