.PHONY: test test-fast test-cov test-integration test-all lint format clean install

# Default Python
PYTHON := python

# Test commands
test:
	pytest tests/ -v --tb=short

test-fast:
	pytest tests/ -v --tb=short -m "not slow and not integration" -x

test-cov:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

test-integration:
	pytest tests/ -v -m integration --tb=short

test-all:
	pytest tests/ -v --tb=short --cov=src

test-parallel:
	pytest tests/ -v -n auto --tb=short -m "not slow"

test-full-pipeline:
	pytest tests/test_full_pipeline.py -v -s --tb=short

run-integration-test:
	$(PYTHON) scripts/run_full_integration_test.py --n-users 500 --verbose

run-integration-test-quick:
	$(PYTHON) scripts/run_full_integration_test.py --n-users 200 --verbose

# Linting and formatting
lint:
	flake8 src/ tests/ --max-line-length=100 --ignore=E501,W503
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/
	isort src/ tests/

# Installation
install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

# Data
download-data:
	$(PYTHON) scripts/download_data.py

# Analysis
run-analysis:
	$(PYTHON) scripts/run_complete_analysis.py

# Cleaning
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".coverage" -delete
	rm -rf htmlcov/
	rm -rf .mypy_cache/

# Help
help:
	@echo "Available targets:"
	@echo "  test                  - Run all tests"
	@echo "  test-fast             - Run fast tests only (skip slow and integration)"
	@echo "  test-cov              - Run tests with coverage report"
	@echo "  test-integration      - Run integration tests only"
	@echo "  test-all              - Run all tests with coverage"
	@echo "  test-parallel         - Run tests in parallel"
	@echo "  test-full-pipeline    - Run full end-to-end pipeline test"
	@echo "  run-integration-test  - Run standalone integration test (500 users)"
	@echo "  run-integration-test-quick - Run quick integration test (200 users)"
	@echo "  lint                  - Run linters"
	@echo "  format                - Format code with black and isort"
	@echo "  install               - Install dependencies"
	@echo "  install-dev           - Install with dev dependencies"
	@echo "  download-data         - Download datasets"
	@echo "  run-analysis          - Run complete analysis pipeline"
	@echo "  clean                 - Clean build artifacts"
