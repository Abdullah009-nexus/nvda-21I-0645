PYTHON ?= python
export PYTHONPATH := src

.PHONY: test test-local lint train train-local up down

# `test` and `train` run inside the deployment image (the lab asks for this)
test:
	docker compose run --rm --no-deps app python -m pytest -q

train:
	docker compose run --rm --no-deps app python -m nvda.cli train --data /data/nvda.csv

test-local:
	$(PYTHON) -m pytest

train-local:
	$(PYTHON) -m nvda.cli train

lint:
	$(PYTHON) -m ruff check src tests

up:
	docker compose up --build -d

down:
	docker compose down
