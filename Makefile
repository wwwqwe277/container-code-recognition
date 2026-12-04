# Container code recognition - reproducibility entry points
#
#   make setup   install the pinned environment
#   make data    build the derived detector/recogniser datasets
#   make eval    run validation and regenerate reports/metrics.json
#   make test    run the unit tests with coverage
#   make lint    run ruff
#
# The grading harness only needs `make setup && make eval`; the training targets
# are provided so that the results can be reproduced from scratch.

SHELL := /bin/bash
PYTHON ?= python
SRC := src

DATA_ROOT ?= data/student_release
export CCR_DATA_ROOT := $(abspath $(DATA_ROOT))
# The package is also installed in editable mode by `setup`; the explicit
# PYTHONPATH keeps `make eval` working in environments where that step was
# skipped or blocked by a package index.
export PYTHONPATH := $(SRC)

.PHONY: help setup data eval test lint train-det train-rec all clean

help:
	@echo "make setup     - install pinned dependencies"
	@echo "make data      - build derived datasets from $(DATA_ROOT)"
	@echo "make eval      - validate and write reports/metrics.json"
	@echo "make test      - unit tests with coverage"
	@echo "make lint      - ruff check + format check"
	@echo "make train-det - fine-tune the YOLO-OBB detector"
	@echo "make train-rec - train the eleven-slot recogniser"
	@echo "make report    - regenerate reports/final_report.pdf"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps

data:
	$(PYTHON) tools/prepare_data.py --data-root $(DATA_ROOT) --resolve-rotation
	$(PYTHON) tools/prepare_rec_from_detector.py

eval:
	$(PYTHON) -m ccr.evaluate --split val

test:
	$(PYTHON) -m pytest tests --cov=ccr --cov-report=term-missing --cov-report=xml

lint:
	$(PYTHON) -m ruff check src tools tests baseline predict.py
	$(PYTHON) -m ruff format --check src tools tests baseline predict.py

train-det:
	$(PYTHON) tools/train_detector.py

train-rec:
	$(PYTHON) tools/train_recognizer.py

report:
	$(PYTHON) tools/make_report.py

all: setup data eval test

clean:
	rm -rf data/derived runs htmlcov .coverage coverage.xml
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
