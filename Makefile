.DEFAULT_GOAL := help
SHELL := /bin/bash

# ── tooling (override on the command line, e.g. `make test PYTEST="python -m pytest"`) ──
PY     ?= uv run python
PYTEST ?= uv run pytest

# ── pipeline inputs: relative paths resolve against src/, absolute paths are kept ──
# Leave empty to use the values in src/.env.
VIDEOS_DIR     ?=
OUTPUT_DIR     ?=
META_DIR       ?=
CHUNK_DURATION ?=
LIMIT          ?=
LOG_LEVEL      ?=
ARGS           ?=

PIPELINE_FLAGS = \
	$(if $(VIDEOS_DIR),--videos-dir "$(VIDEOS_DIR)") \
	$(if $(OUTPUT_DIR),--output-dir "$(OUTPUT_DIR)") \
	$(if $(META_DIR),--meta-dir "$(META_DIR)") \
	$(if $(CHUNK_DURATION),--chunk-duration $(CHUNK_DURATION)) \
	$(if $(LIMIT),--limit $(LIMIT)) \
	$(if $(LOG_LEVEL),--log-level $(LOG_LEVEL)) \
	$(ARGS)

# ── optional local services (docker) ──
QDRANT_PORT       ?= 6333
POSTGRES_PORT     ?= 5432
POSTGRES_USER     ?= postgres
POSTGRES_PASSWORD ?= postgres
POSTGRES_DB       ?= videorag
NEO4J_PASSWORD    ?= changeme-please

.PHONY: help install env \
        pipeline split transcribe caption rerun \
        check check-llm check-vectordb check-graphdb \
        test test-unit test-qdrant test-pgvector test-llm test-graphdb test-live \
        qdrant-up qdrant-down pgvector-up pgvector-down neo4j-up neo4j-down services-down \
        clean response index

help: ## Show this help
	@echo "Usage: make <target> [VAR=value]"
	@echo
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo
	@echo "Pipeline variables: VIDEOS_DIR OUTPUT_DIR META_DIR CHUNK_DURATION LIMIT LOG_LEVEL ARGS"
	@echo "Example: make pipeline VIDEOS_DIR=/data/episodes META_DIR=/data/meta LIMIT=1"

# ───────────────────────────── setup ─────────────────────────────

install: ## Install dependencies from pyproject / uv.lock
	uv sync

env: ## Create src/.env from src/.env.example (never overwrites)
	@if [ -f src/.env ]; then echo "src/.env already exists, left untouched"; \
	else cp src/.env.example src/.env && echo "Created src/.env, now fill in your keys and paths"; fi

# ───────────────────────────── ingestion pipeline ─────────────────────────────

pipeline: ## Run all stages: split -> transcribe -> caption
	cd src && $(PY) -m scripts.process_videos $(PIPELINE_FLAGS)

split: ## Stage 1 only: cut videos into chunks (FFmpeg, CPU)
	cd src && $(PY) -m scripts.process_videos --stages split $(PIPELINE_FLAGS)

transcribe: ## Stage 2 only: speech-to-text + align subtitles to chunks
	cd src && $(PY) -m scripts.process_videos --stages transcribe $(PIPELINE_FLAGS)

caption: ## Stage 3 only: VLM captions (needs a GPU and the earlier stages)
	cd src && $(PY) -m scripts.process_videos --stages caption $(PIPELINE_FLAGS)

rerun: ## Recompute everything, ignoring results already on disk
	cd src && $(PY) -m scripts.process_videos --no-skip-existing $(PIPELINE_FLAGS)

# ───────────────────────────── connection checks ─────────────────────────────

check: ## Check LLM, vector DB and Neo4j connections from src/.env
	cd src && $(PY) -m scripts.check_connections

check-llm: ## Check generation + embedding models (needs API keys)
	cd src && $(PY) -m scripts.check_connections llm

check-vectordb: ## Check the configured vector DB
	cd src && $(PY) -m scripts.check_connections vectordb

check-graphdb: ## Check Neo4j
	cd src && $(PY) -m scripts.check_connections graphdb

# ───────────────────────────── tests ─────────────────────────────

test: ## Run the whole test suite
	$(PYTEST) -q

test-unit: ## Run tests, stop at the first failure, show slowest 5
	$(PYTEST) -x -q --durations=5

test-qdrant: ## Qdrant provider tests
	$(PYTEST) -q tests/test_qdrant_provider.py

test-pgvector: ## PGVector provider tests (fake session; live test needs PGVECTOR_TEST_URL)
	$(PYTEST) -q tests/test_pgvector_provider.py

test-llm: ## LLM provider tests (live tests need OPENAI_API_KEY / COHERE_API_KEY)
	$(PYTEST) -q tests/test_llm_providers.py

test-graphdb: ## Graph store tests (live test needs NEO4J_PASSWORD)
	$(PYTEST) -q tests/test_graphdb_provider.py

test-live: ## Run everything and list why live tests were skipped
	$(PYTEST) -q -rs

# ───────────────────────────── local services (docker) ─────────────────────────────

qdrant-up: ## Start Qdrant on :6333 (then set VECTOR_DB_URL=http://localhost:6333)
	docker run -d --name videorag-qdrant -p $(QDRANT_PORT):6333 \
		-v videorag_qdrant:/qdrant/storage qdrant/qdrant

qdrant-down: ## Stop and remove the Qdrant container (data volume is kept)
	-docker rm -f videorag-qdrant

pgvector-up: ## Start Postgres + pgvector on :5432
	docker run -d --name videorag-pgvector -p $(POSTGRES_PORT):5432 \
		-e POSTGRES_USER=$(POSTGRES_USER) -e POSTGRES_PASSWORD=$(POSTGRES_PASSWORD) \
		-e POSTGRES_DB=$(POSTGRES_DB) \
		-v videorag_pgdata:/var/lib/postgresql/data pgvector/pgvector:pg16

pgvector-down: ## Stop and remove the pgvector container (data volume is kept)
	-docker rm -f videorag-pgvector

neo4j-up: ## Start Neo4j 5 with APOC on :7474 / :7687 (set NEO4J_PASSWORD=...)
	docker run -d --name videorag-neo4j -p 7474:7474 -p 7687:7687 \
		-e NEO4J_AUTH=neo4j/$(NEO4J_PASSWORD) -e NEO4J_PLUGINS='["apoc"]' \
		-v videorag_neo4j:/data neo4j:5

neo4j-down: ## Stop and remove the Neo4j container (data volume is kept)
	-docker rm -f videorag-neo4j

services-down: qdrant-down pgvector-down neo4j-down ## Stop all local services

# ───────────────────────────── housekeeping ─────────────────────────────

clean: ## Remove caches and logs (never touches your data or outputs)
	find . -type d \( -name __pycache__ -o -name .pytest_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -f src/video_processing.log video_processing.log

response:
	cd src && python -m scripts.generate_response

index: ## Generate knowledge graph from captions and chunks
	cd src && python -m scripts.indexing
