PYTHON ?= python
export PYTHONPATH := src

.PHONY: test lint train up down

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

train:
	$(PYTHON) -m nvda.cli train

up:
	docker compose up --build -d

down:
	docker compose down
