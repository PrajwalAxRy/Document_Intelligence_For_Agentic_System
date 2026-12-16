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

**Full stack (backend + frontend + Qdrant + Postgres) via Docker Compose:**

```bash
# Provide secrets to the backend container (never committed). Either export them
# in your shell or put them in infra/.env — compose passes them through:
#   ANTHROPIC_API_KEY, OPENAI_API_KEY, COHERE_API_KEY
export ANTHROPIC_API_KEY=sk-...        # required: the app refuses to boot without it

docker-compose -f infra/docker-compose.yml up --build
#   backend  → http://localhost:8000        (OpenAPI at /docs, liveness at /health)
#   frontend → http://localhost:5173        (React UI)
#   qdrant   → http://localhost:6333
#   postgres → localhost:5432
```

Compose starts the backend only after Qdrant and Postgres report healthy; the
frontend starts only after the backend is healthy. The UI reaches the backend at
the **host-published** port (`VITE_API_BASE=http://localhost:8000`), baked in at
build time — override with
`docker-compose ... build --build-arg VITE_API_BASE=<url>` for other hosts.

> The E2E smoke test (`pytest -k e2e_smoke`) needs none of this — it is fully
> hermetic (in-process TestClient, mocked agent). Compose/Dockerfiles are the
> deliverable deployment config; `docker-compose up` is the manual, Docker-dependent
> path.

**Backend only (local dev, no containers):**

```bash
cd backend
uv run uvicorn app.api.main:app --reload
```

### Demo / seed path (ingest → summary → chat → citation)

```bash
# 1. Seed the bundled sample RHP: ingest → parse → chunk → index.
#    Idempotent, and degrades gracefully when Qdrant / an embeddings key is
#    absent (ingest+chunk still complete; it reports what was not indexed).
cd backend
uv run python scripts/seed.py                 # or: python scripts/seed.py --skip-index

# 2. Exercise the journey against a running backend:
curl -s localhost:8000/health
# ingest (note the returned doc_id + doc_version)
curl -s -F "file=@../eval/sample_docs/tiger.html;type=text/html" localhost:8000/documents
# summary (once a summary stage has run for the doc)
curl -s localhost:8000/documents/<doc_id>/summary
# chat — returns an answer object with a citations array (or a first-class abstention)
curl -s -X POST localhost:8000/chat \
  -H 'content-type: application/json' \
  -d '{"question":"What does the document report?","doc_version":"<doc_version>"}'
# resolve any citation's chunk_id to its page/section/bbox provenance
curl -s localhost:8000/sources/<chunk_id>
```

Or open the React UI at `http://localhost:5173` and click any citation to inspect
its exact source.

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

## Documentation

**New to the codebase (or to RAG)? Start with the beginner learning suite** — a guided,
interconnected walkthrough from first principles to the hot functions. Index:
[`docs/00_README.md`](docs/00_README.md).

1. [Conceptual Foundations & RAG Theory](docs/01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md) — RAG, parsing/GIGO, Mistral OCR deep dive, glossary
2. [Design Choices & Alternatives](docs/02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md) — why this way; parser/retrieval trade-offs
3. [Repository Architecture & Data Flow](docs/03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md) — layered pipeline + Mermaid data-flow diagram
4. [File-by-File Explorer](docs/04_FILE_BY_FILE_EXPLORER.md) — every file's job and dependencies
5. [Hot Functions & Code Deep Dive](docs/05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md) — the ~13 core functions, line by line
6. [Onboarding, Debugging & Hands-On](docs/06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md) — setup, breakpoints, exercises

> Note: **Mistral OCR / PDF ingestion is designed but deferred** — the shipping parser is
> HTML/text. The suite flags `[SHIPS TODAY]` vs `[DESIGNED / DEFERRED]` throughout. See
> [doc 01's reality check](docs/01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#️-important-reality-check-before-you-begin).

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
