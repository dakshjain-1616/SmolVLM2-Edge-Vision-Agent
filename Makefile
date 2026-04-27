.PHONY: install test lint typecheck run clean help

# Default target
help:
	@echo "Available targets:"
	@echo "  install    Install dependencies and package"
	@echo "  test       Run pytest suite"
	@echo "  lint       Run ruff linting"
	@echo "  typecheck  Run mypy type checking"
	@echo "  run        Run the agent in mock mode"
	@echo "  clean      Remove build artifacts and cache"

install:
	pip install -e . --break-system-packages

test:
	python3 -m pytest tests/ -v

lint:
	python3 -m ruff check src/ tests/ --fix

typecheck:
	python3 -m mypy src/ --ignore-missing-imports

run:
	python3 -m src --mock --input ./data/test_images --duration 30

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
