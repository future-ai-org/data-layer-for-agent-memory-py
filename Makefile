PY      ?= python3
VENV    ?= .venv
BIN     := $(VENV)/bin
SAMPLES := samples

.PHONY: help install test lint samples ingest dashboard mcp mcp-http mcp-demo demo demo-offline docker clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

$(BIN)/python:
	$(PY) -m venv $(VENV)

install: $(BIN)/python  ## create .venv and install with dev extras
	$(BIN)/pip install -q -e '.[dev]'
	@test -f .env || cp .env.example .env

test: install    ## run the test suite (Bedrock faked, everything else real)
	$(BIN)/pytest -q

lint: install    ## ruff: lint and formatting-independent checks
	$(BIN)/ruff check .

samples: install ## write sample BOM/spares/kit documents to ./samples
	$(BIN)/python scripts/make_samples.py $(SAMPLES)

ingest: samples  ## process the samples through Bedrock from the CLI
	$(BIN)/adl-ingest $(SAMPLES)/*

dashboard: install  ## run the dashboard on http://127.0.0.1:8080
	$(BIN)/adl-dashboard

mcp: install     ## run the MCP server over stdio
	$(BIN)/adl-mcp

mcp-http: install   ## run the MCP server over HTTP on :8765
	$(BIN)/adl-mcp --transport http --port 8765

mcp-demo: install   ## query the index through the MCP server, as an agent would
	$(BIN)/python scripts/mcp_demo.py

demo: ingest mcp-demo  ## end to end on Bedrock: samples -> Bedrock -> index -> MCP search
	@echo "\nNow run 'make dashboard' and open http://127.0.0.1:8080"

demo-offline: install  ## the same flow with no AWS (heuristic stub extractor)
	rm -rf data-offline
	ADL_BEDROCK_STUB=1 ADL_DATA_DIR=./data-offline $(MAKE) --no-print-directory ingest mcp-demo
	@echo "\nNow run: ADL_BEDROCK_STUB=1 ADL_DATA_DIR=./data-offline make dashboard"

docker:          ## dashboard on :8080 and MCP on :8765 in containers
	docker compose up --build

clean:           ## remove local data, samples and caches
	rm -rf data data-offline $(SAMPLES) .pytest_cache
	find . -name __pycache__ -prune -exec rm -rf {} +
