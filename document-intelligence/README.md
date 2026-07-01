# RHP Document Intelligence System

An internal analyst tool that (A) generates faithful, cited summaries of a Red Herring Prospectus and (B) lets analysts chat with the document using retrieval + web search + calculator — every answer traceable to a page/section.

**Design priority:** quality > latency > cost.

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) (`pip install uv`)
- Docker + Docker Compose (for Qdrant + Postgres)
- API keys: Anthropic, OpenAI, Cohere, Mistral (see `.env.example`)

### Setup

```bash
cd backend
uv sync --extra dev
cp ../.env.example ../.env
# Fill in API keys in .env
```

### Run

```bash
# Start infrastructure
docker-compose -f infra/docker-compose.yml up -d

# Start backend
cd backend
uv run uvicorn app.api.main:app --reload
```

### Test

```bash
cd backend

# Lint
uv run ruff check .
uv run black --check .

# Type check
uv run mypy app

# Tests
uv run pytest

# Single file
uv run pytest tests/test_smoke.py

# By keyword
uv run pytest -k golden
uv run pytest -k config
uv run pytest -k llm_wrapper  # requires RUN_LIVE=1

# Live integration tests (require API keys in .env)
RUN_LIVE=1 uv run pytest -k llm_wrapper
RUN_LIVE=1 uv run pytest -k parse_sample
```

### Eval Harness

```bash
# From repo root
python eval/run_eval.py --pipeline dummy
python eval/run_eval.py --pipeline retrieval
python eval/run_eval.py --pipeline agent
python eval/run_eval.py --full

# A/B retrieval
python eval/run_eval.py --pipeline retrieval --rerank on
python eval/run_eval.py --pipeline retrieval --rerank off

# Bake-offs
python eval/parser_bakeoff.py --docs eval/sample_docs
python eval/embedding_bakeoff.py
```

---

## Repository Layout

```
document-intelligence/
├── backend/
│   ├── app/
│   │   ├── ingestion/     # parsing, QA gate, versioning
│   │   ├── structure/     # tree, entities, cross-refs
│   │   ├── chunking/      # chunker, hierarchical summaries
│   │   ├── indexing/      # embeddings, qdrant, bm25
│   │   ├── retrieval/     # hybrid, rrf, rerank, expansion
│   │   ├── reasoning/     # numeric layer, grounding, summarizer, agent
│   │   ├── api/           # FastAPI routers
│   │   ├── core/          # config, llm wrapper, logging
│   │   └── models/        # pydantic + db models
│   ├── tests/
│   └── pyproject.toml
├── frontend/              # React + Vite + TypeScript
├── eval/                  # golden set, harness, reports
│   ├── golden/
│   ├── sample_docs/
│   └── reports/
├── infra/                 # docker-compose, Dockerfiles, CI
├── docs/                  # architecture decisions, runbook
└── .github/workflows/
```

---

## Architecture

See `docs/` for detailed architecture decisions:
- Parser selection rationale
- Embedding model selection
- Retrieval pipeline design (dense + BM25 + RRF + reranker)
- Numeric fidelity layer
- Grounding and citation enforcement

Key decisions:
- **BM25 is co-primary** (not a fallback) — outperforms dense on exact financial tokens
- **HyDE is off by default** — fabricates numbers on financial docs
- **Parse QA gate is mandatory** — table extraction is not solved even for frontier models
- **Eval harness is Phase 0** — every quality decision requires a golden set to measure against
