# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **design workspace** for an internal analyst tool — the **RHP Document Intelligence System**. The codebase does not yet exist; this directory currently contains planning and architecture documents that define what will be built.

**The system has two products on one substrate:**
- **Part A — Summarization:** faithful, hierarchical, cited executive/section summaries of a 500-page Red Herring Prospectus (RHP)
- **Part B — Chat:** an agent that answers analyst questions using retrieval + web search + calculator, with every claim grounded and cited to a page/section

The design priority is **quality > latency > cost**: correctness, numeric fidelity, and auditability are paramount.

## Documents in This Workspace

| File | Purpose |
|---|---|
| `Draft2.md` | Full architecture spec (12 stages, evidence-backed decisions) — the canonical design |
| `Exec_Summary.md` | One-page summary of what changed from Draft1 and why |
| `Architecture_Diagram.md` | ASCII diagrams of the build-time pipeline and query-time flow |
| `Build_Plan.md` | Phased rollout (8 phases), gates, cost/effort estimates |
| `Build_Plan_Detailed.md` | Milestone-by-milestone build plan with tasks, DoD, tests, and git commit messages |
| `tiger.html` / `tiger.txt` | Sample document used as the initial test fixture (move to `eval/sample_docs/` at Milestone 0.1) |
| `Draft1.md` | The initial design (superseded by Draft2) |

## Planned Tech Stack (from `Build_Plan_Detailed.md`)

| Layer | Choice |
|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2, `uv` for env/deps |
| Frontend | React + Vite + TypeScript (Streamlit is the fast alternative) |
| Parsing (primary) | Mistral OCR `mistral-ocr-4-0` |
| Parsing (fallback) | Docling; bake-off vs Gemini 3, LlamaParse Agentic, Reducto, Azure DI, Textract |
| Vector/search | Qdrant (dense + sparse/BM25 in one store); pgvector+OpenSearch as alt |
| Metadata store | PostgreSQL (documents, versions, chunks, provenance, entities, eval labels) |
| Reranker | Cohere Rerank 3.5 (swappable via interface) |
| Embeddings | OpenAI `text-embedding-3-large` vs finance-tuned challenger — pick via bake-off on labeled RHP data |
| LLM | Anthropic Claude: Opus for hard reasoning/judge, Sonnet for routine; wrapped in a provider-agnostic interface |
| Agent | Custom tool-calling loop over native LLM tool use (LangGraph optional) |
| Eval | RAGAS + custom golden-set harness; `pytest` for regression; GitHub Actions CI |

## Planned Repository Layout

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
├── frontend/
├── eval/                  # golden set, harness, reports
│   ├── golden/
│   └── sample_docs/
├── infra/                 # docker-compose, Dockerfiles, CI
└── docs/
```

## Key Architectural Decisions (from `Draft2.md`)

**Retrieval pipeline:** Dense + BM25 (co-primary) → RRF fusion → cross-encoder reranker → parent/table/cross-ref expansion. BM25 is co-primary (not a fallback) because it outperforms dense retrieval on financial docs with exact tokens (ISINs, regulation numbers, dates). The reranker adds ~+17pp MRR@3 / +12pp Recall@5 on financial QA benchmarks.

**HyDE is off by default.** It fabricates plausible-but-wrong numbers on financial documents and consistently underperforms plain dense retrieval. Keep behind a feature flag; only enable if proven on the eval set.

**No full knowledge graph.** A lightweight entity/cross-reference layer (stored relationally) covers the use case. A full KG is gated behind Phase 8 and only built if chat logs demonstrate sustained multi-hop demand.

**Parse QA gate is mandatory.** Table extraction is not solved even for frontier models. Every parse runs through arithmetic reconciliation, coverage checks, and confidence-floor enforcement before anything is indexed.

> **Status (Milestone 1.4 — IMPLEMENTED):** The gate now EXISTS and runs automatically on ingest. `backend/app/ingestion/parse_qa.py::run_parse_qa` performs table arithmetic reconciliation (totals/subtotals cross-footed and %-columns ≈ 100%, all via the Decimal numeric layer — no free-hand arithmetic), coverage checks (page count > 0, empty/garbled pages, monotonic reading order), and confidence-floor enforcement. `ingest_document` runs it after parsing and BEFORE indexing, attaches a persist-ready `ParseQAReport` plus a `needs_review` flag to the stored document, and (under the conservative default `parse_qa_block_on_fail=True`) marks a hard-failing version needs-review rather than silently indexing it. It validates the **offline HTML/text parse**. Still DEFERRED (blocked on API keys): the live-OCR parsers (Mistral/Docling, M1.2), the parser bake-off + selection (M1.3), and therefore the gate's primary-vs-fallback parser-diff cross-check.

**Numeric fidelity layer is mandatory.** All arithmetic goes through `calculate()` / table-QA against structured cells — never free-hand LLM generation. Unit/period/scale guards (₹ lakh vs crore vs mn, fiscal periods) enforce consistency.

**Evaluation harness is Phase 0, not an afterthought.** The golden set (labeled Q&A with source spans) must exist before any parser, embedding model, or retrieval configuration is chosen. Every later quality decision depends on it.

## Build Phases (from `Build_Plan.md`)

| Phase | What it delivers | Gate |
|---|---|---|
| 0 — Foundations | Repo skeleton, eval scaffold, golden-set schema | Golden set signed off; eval runner executes end-to-end |
| 1 — Parsing | Parser bake-off + selection, Parse QA gate | Primary parser meets table-accuracy threshold; gate flags known-bad pages |
| 2 — Retrieval MVP | Structure-aware chunking + dense+BM25 + RRF + basic agent | Hybrid beats dense-only on golden set; 100% citations |
| 3 — Retrieval quality | Cross-encoder reranker + parent/table/xref expansion | ~+10pp Recall@5 / MRR@3 over Phase 2 |
| 4 — Numeric fidelity | Table-QA, calculator, unit guards | Numeric slice hits accuracy target; no free-hand arithmetic |
| 5 — Summarization | Hierarchical section→chapter→doc summaries (Part A) | Faithfulness score meets target; analyst spot-review passes |
| 6 — Guardrails | Multi-model judge panel, two-phase grounding, web search, "I don't know" | Panel aligned with human labels; web/doc sources separated |
| 7 — Production | CI regression gate, observability, HITL review, auth/audit, caching, runbook | Regression suite green; dashboards live; deploy from scratch per runbook |
| 8 — Graph (optional) | KG + multi-hop traversal | Only if chat logs prove multi-hop demand and graph shows lift |

**Do not skip Phase 0.** Every later quality decision — parser choice, embedding model, reranker on/off, HyDE on/off — requires a golden set to measure against.

## Conventions (from `Build_Plan_Detailed.md`)

- **Conventional Commits** for all commit messages; each milestone has a prescribed commit message.
- Each milestone ends with: `git add -A && git commit -m "<message>" && git push`.
- Every agent tool result must carry provenance (`page`, `section`, `bbox`, or URL).
- Web-sourced facts are a **distinct cited source class** and must never silently override document facts.

## Environment Notes

- **GitHub CLI (`gh`)** is installed but requires the path to be set before use. Run this in the terminal before any `gh` commands:
  ```powershell
  $env:Path += ";C:\Program Files\GitHub CLI"
  ```
  Or add it permanently to the system PATH via Windows environment settings.

## Commands (once the repo is bootstrapped at Milestone 0.1)

```bash
# Install dependencies
uv sync

# Lint and type-check
ruff check .
black --check .
mypy backend

# Run all tests
pytest

# Run a single test file
pytest backend/tests/test_config.py

# Run tests matching a keyword
pytest -k parse_qa
pytest -k numeric
pytest -k grounding

# Run live integration tests (require API keys)
RUN_LIVE=1 pytest -k llm_wrapper
RUN_LIVE=1 pytest -k parse_sample

# Run the eval harness
python eval/run_eval.py --pipeline dummy
python eval/run_eval.py --pipeline retrieval
python eval/run_eval.py --pipeline agent
python eval/run_eval.py --full

# A/B retrieval configurations
python eval/run_eval.py --pipeline retrieval --rerank on
python eval/run_eval.py --pipeline retrieval --rerank off

# Parser and embedding bake-offs
python eval/parser_bakeoff.py --docs eval/sample_docs
python eval/embedding_bakeoff.py

# Start the full stack
docker-compose up

# Frontend (once scaffolded)
npm run build
npm test        # Vitest
npm run lint
```
