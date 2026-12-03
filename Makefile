.PHONY: setup extract extract-modern scan-bnp-index scan-bnp-transcribe build-dataset test lint clean

PYTHON ?= python
VENV ?= .venv
ifeq ($(OS),Windows_NT)
	VENV_BIN := $(VENV)/Scripts
else
	VENV_BIN := $(VENV)/bin
endif

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_BIN)/pip install --upgrade pip
	$(VENV_BIN)/pip install -e ".[dev]"

extract:
	$(VENV_BIN)/python -m src.extract.parser --input data/raw --output data/interim/extracted_parallel.jsonl

extract-modern:
	$(VENV_BIN)/python -m src.extract.ingest_raw extract-modern

scan-bnp-index:
	$(VENV_BIN)/python -m src.extract.ingest_raw scan-bnp --mode index

scan-bnp-transcribe:
	$(VENV_BIN)/python -m src.extract.ingest_raw scan-bnp --mode transcribe

build-dataset:
	$(VENV_BIN)/python -m src.dataset.build_hf_dataset --input data/interim/extracted_parallel.jsonl --output data/processed

test:
	$(VENV_BIN)/pytest

lint:
	$(VENV_BIN)/ruff check src tests
	$(VENV_BIN)/mypy src tests

clean:
	rm -rf data/interim/*.jsonl data/processed/*.parquet data/processed/*.jsonl .pytest_cache .mypy_cache .ruff_cache
