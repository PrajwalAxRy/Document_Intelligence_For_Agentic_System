# 04 · File-by-File Explorer

> **Purpose:** an exhaustive map of the repository. Every source file, what it's responsible
> for, and what it depends on. Use this as a reference — skim the tree, then jump to the layer
> you're touching. For the *most important* functions inside these files, see
> [05 · Hot Functions](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md).

**Legend:** 📦 data models · ⚙️ logic · 🌐 HTTP · 🧪 tests · 🎨 frontend · 🏗️ infra ·
**[DEFERRED]** = designed but not implemented.

---

## Directory tree (source only; caches/venv/node_modules omitted)

```
document-intelligence/
├── backend/app/
│   ├── ingestion/     parser.py  parse_qa.py  service.py  store.py
│   ├── structure/     tree.py  entities.py
│   ├── chunking/      chunker.py  summaries.py
│   ├── indexing/      pipeline.py  qdrant.py  bm25.py
│   ├── retrieval/     retriever.py  dense.py  sparse.py  rrf.py  reranker.py  expansion.py
│   ├── reasoning/     agent.py  tools.py  grounding.py  numeric.py  numeric_text.py
│   │                  units.py  table_qa.py  summarizer.py  review.py
│   │                  judge.py  judge_calibration.py  eval_metrics.py
│   ├── conversation/  store.py  streaming.py
│   ├── api/           app.py  main.py  dependencies.py  errors.py  security.py
│   │   └── routers/   documents.py  chat.py  sessions.py  sources.py  review.py
│   ├── core/          config.py  llm.py  versioning.py  cache.py  cache_integration.py
│   │                  audit.py  metrics.py  redaction.py  tracing.py  logging.py  alerting.py
│   └── models/        document.py  structure.py  chunks.py  entities.py  summaries.py
│                      retrieval.py  grounding.py  numeric.py  agent.py  conversation.py
│                      api.py  parse_qa.py  review.py  eval.py
├── backend/tests/     ~30 test files + conftest.py
├── backend/scripts/   seed.py
├── eval/              run_eval.py  corpus.py  gate.py  align_golden.py
│                      embedding_bakeoff.py  make_generation_fixture.py  + data dirs
├── frontend/src/      App.tsx  main.tsx  api/  components/
├── infra/             docker-compose.yml  docker-compose.prod.yml  Dockerfiles  observability/
└── docs/              (architecture docs + this 01–06 suite)
```

---

## ① `backend/app/ingestion/` — raw bytes → validated document

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `parser.py` | The parser **seam**. Defines the `Parser` protocol (`:46`), ships `HTMLParser` (`:302`) + `TextParser` (`:343`) for the offline path, and resolves the config-selected parser via `get_parser()` (`:472`). **[DEFERRED]** `mistral`/`docling` raise `ParserNotImplementedError` (`:441`). | stdlib `html.parser`, `models/document` |
| ⚙️ `parse_qa.py` | **Mandatory** post-parse gate (`run_parse_qa`, `:102`). Cross-foots table totals, checks %-of-total columns, coverage (empty/garbled/reading-order), and confidence floor. Hard arithmetic contradiction / zero coverage = `error` (fails gate). | `reasoning/numeric` (Decimal), `models/parse_qa` |
| ⚙️ `service.py` | The ingest **entrypoint** `ingest_document()` (`:49`): version (content hash) → parse (cached) → Parse QA → store. Idempotent on identical bytes. | `parser`, `parse_qa`, `store`, `core/cache_integration` |
| ⚙️ `store.py` | `DocumentStore` protocol + in-memory impl; `StoredDocument` (raw + parsed + QA report + `indexable`/`needs_review` flags). | `models/document`, `models/parse_qa` |

---

## ② `backend/app/structure/` — outline, entities, cross-refs

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `tree.py` | `build_tree()` (`:123`) — walks parsed blocks with a heading-level stack to build a `DocumentTree` (chapter→section→paragraph nodes), extracts cross-reference edges ("See Note 24"), resolves them, and propagates page ranges. | `models/document`, `models/structure` |
| ⚙️ `entities.py` | `extract_entities()` (`:109`) — LLM-based, section-by-section extraction of entities (companies, directors, metrics…) and relationships, deduped into an `EntityStore`. | `core/llm`, `models/entities`, `models/structure` |

---

## ③ `backend/app/chunking/` — retrievable pieces + summaries

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `chunker.py` | `chunk_document()` (`:55`) — structure-aware chunking: tables never split, chunks respect section boundaries, every chunk carries full provenance. Returns `(chunks, ParentMap)`. Knobs: `max_chunk_chars`, `overlap_chars`. | `models/chunks`, `models/structure`, `models/document` |
| ⚙️ `summaries.py` | Builds **hierarchical** summaries (section → chapter → document), each faithful + cited. Feeds the Part-A executive summary and the `summarize_section` tool. | `core/llm`, `models/summaries`, `models/structure` |

---

## ④ `backend/app/indexing/` — embed + store for search

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `pipeline.py` | `embed_chunks()`/`embed_texts()` (`:21`,`:35`) — batched, **content-addressed cached**, exponential-backoff-retry embedding (`_embed_with_retry`, `:74`). Provider-aware (OpenAI/VoyageAI). | `core/llm`, `core/cache_integration`, `core/versioning` |
| ⚙️ `qdrant.py` | Qdrant integration: `guard_indexable()` (`:38`) enforces the Parse QA gate at the index boundary; `ensure_collection()`, `stable_point_id()` (collision-resistant id from doc_version+chunk_id), `index_chunks()` (`:152`, idempotent upsert), `delete_by_doc_version()`. | `qdrant_client`, `pipeline`, `models/chunks` |
| ⚙️ `bm25.py` | In-memory **BM25** (Okapi) sparse index: `build()`, `idf()`, `score_doc()`, `search()` (`:80`), plus `to_dict`/`from_dict` for persistence. | stdlib `re`, `collections.Counter` |

---

## ⑤ `backend/app/retrieval/` — question → best chunks

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `retriever.py` | The **entrypoint** `retrieve()` (`:41`): dense + BM25 → RRF → optional rerank → optional expand, wrapped in a retrieval cache. Pure-Python above the Qdrant boundary (mockable). | all retrieval submodules, `core/cache_integration` |
| ⚙️ `dense.py` | `dense_search()` (`:18`) — embed the query, query Qdrant filtered by `doc_version`, rebuild `SearchResult`s with full provenance. | `core/llm`, `indexing/qdrant`, `models/retrieval` |
| ⚙️ `sparse.py` | `build_bm25_index()` + `bm25_search()` — BM25 search returning provenance-bearing `SearchResult`s. **Co-primary with dense.** | `indexing/bm25`, `models/retrieval` |
| ⚙️ `rrf.py` | `rrf_fuse()` (`:17`) — Reciprocal Rank Fusion (`1/(k+rank)`, k=60) merging ranked lists into one `source="hybrid"` list. | `models/retrieval` |
| ⚙️ `reranker.py` | `Reranker` protocol (`:19`) + `CohereReranker` (`:38`) cross-encoder; `resolve_reranker_by_name()` fails loudly on unknown providers. | `cohere`, `core/config`, `models/retrieval` |
| ⚙️ `expansion.py` | `expand_results()` (`:51`) — parent-section / full-table / cross-reference expansion. Also the **HyDE-off guard** `assert_hyde_off()` (`:36`, raises `HydeEnabledError`). | `models/chunks`, `models/structure`, `core/config` |

---

## ⑥ `backend/app/reasoning/` — compose grounded answers

This is the largest, most important layer (~6,000 LOC).

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `agent.py` | Part-B **agent orchestrator** `run_agent()` (`:217`) — the tool-calling loop with a hard budget, graceful compose-on-exhaustion, calc/web marker handling, then grounding. | `core/llm`, `tools`, `grounding`, `core/versioning` |
| ⚙️ `tools.py` | The provenance-bearing **tool layer**: `search_semantic`/`search_bm25`/`search_tables`, `calculate`/`calculate_from_table` (the ONLY arithmetic path), `web_search` (distinct source class), `follow_reference`, `find_entity`, `retrieve_page`, `summarize_section`. `ToolContext`/`ToolOutput`, `dispatch()`, and the `WebSearchProvider` seam. | `numeric`, `table_qa`, retrieval modules |
| ⚙️ `grounding.py` | The **anti-hallucination firewall** `ground_answer()` (`:629`): structural check + LLM support check + deterministic numeric-fidelity gate; abstains when evidence is too weak. | `core/llm`, `numeric_text`, `units`, `models/grounding` |
| ⚙️ `numeric.py` | The deterministic **calculator**: safe expression eval, `reconcile_total()` (used by Parse QA), guard flags (unit mismatch, div-by-zero…), Decimal exactness. | `models/numeric` |
| ⚙️ `numeric_text.py` | The **subtlest file in the repo**. Shared numeric-literal extraction + the clause-level figure↔label↔period attribution used by both grounding and the summarizer. Catches metric-swap, wrong-year, scale (crore/lakh), count↔% reframes, positional lists. | `units` |
| ⚙️ `units.py` | Scale-word parsing (`parse_scale`): crore≡Cr, lakh≡Lac, million≡mn, etc. The single source of scale vocabulary. | — |
| ⚙️ `table_qa.py` | Reads exact values from structured table cells (`lookup_value`) with full cell provenance; backs `calculate_from_table`. | `numeric`, `models/numeric`, `models/document` |
| ⚙️ `summarizer.py` | Part-A **executive summary** `build_executive_summary()` (`:353`): composes from hierarchical summaries, then drops any claim not traceable-to + entailed-by the source pool. Overview is explicitly ungrounded. | `core/llm`, `grounding.support_check`, `numeric_text` |
| ⚙️ `review.py` | Human-in-the-loop **review service**: enqueue answers/summaries, decisions (approve/edit/reject), append approved labels to the reviewed golden set. | `models/review`, `models/eval` |
| ⚙️ `judge.py` | **LLM-as-judge** panel (≥3 members, majority vote) scoring faithfulness/relevance. | `core/llm`, `models/eval` |
| ⚙️ `judge_calibration.py` | Calibrates the judge panel against human labels (Cohen's kappa, thresholds). See [`docs/judge_calibration.md`](judge_calibration.md). | `judge`, `models/eval` |
| ⚙️ `eval_metrics.py` | Deterministic scorer + RAGAS-style metrics (faithfulness, answer-relevance, context precision/recall, citation correctness) used by the eval harness. | `numeric_text`, `models/eval` |

---

## `backend/app/conversation/` — multi-turn chat

| File | Purpose | Key dependencies |
|------|---------|------------------|
| ⚙️ `store.py` | `ConversationStore` protocol + in-memory impl. A session is bound to one `doc_version`; append-only ordered history. | `models/conversation` |
| ⚙️ `streaming.py` | **Server-Sent-Events** for chat: `sse_events()` yields `token` → `final` → `done` frames from a complete `AgentAnswer`. Deterministic segmentation (testable). | `models/agent`, `models/api`, `models/grounding` |

---

## ⑦ `backend/app/api/` — authenticated HTTP surface

| File | Purpose | Key dependencies |
|------|---------|------------------|
| 🌐 `app.py` | FastAPI **app factory** `create_app()` (`:63`): error handlers, `/health`, `/metrics`, and the five routers. | routers, `security`, `core/metrics` |
| 🌐 `main.py` | ASGI entrypoint: configures logging, exposes `app = create_app()` for uvicorn. | `app`, `core/config` |
| 🌐 `dependencies.py` | **Dependency injection** wiring: document/conversation/review stores, stateless + history-aware agent runners, summary builder, citation resolver — all singletons overridable with fakes in tests. `chunks_for()` (`:43`) is the shared per-process chunk cache. | ingestion, chunking, structure, reasoning, indexing |
| 🌐 `errors.py` | Structured error envelope `ErrorResponse` + `register_exception_handlers()` so every non-2xx is machine-readable. | `models/api` |
| 🌐 `security.py` | **AuthN/AuthZ**: bearer-token hashing, `Principal` (deny-by-default scope), `get_current_principal()` (`:185`), `authorize_document()`/`authorize_role()`, `ScopedDocumentStore` (prevents out-of-scope citation leakage). | `core/audit`, `core/redaction` |
| 🌐 `routers/documents.py` | `POST /documents` (ingest, idempotent) + `GET /documents/{doc_id}/summary` (Part A). | `ingestion/service`, `dependencies`, `security` |
| 🌐 `routers/chat.py` | `POST /chat` — single grounded question (Part B), wrapped in `request_trace()`. | `dependencies`, `security`, `core/tracing` |
| 🌐 `routers/sessions.py` | Multi-turn: create/get/history + `POST /sessions/{id}/chat` and `.../chat/stream` (SSE). Scope re-checked every turn. | `conversation`, `dependencies`, `streaming` |
| 🌐 `routers/sources.py` | `GET /sources/{ref}` — resolve any citation (chunk id or `web-*`) to provenance; scope-filtered so out-of-scope refs 404 (no existence leak). | `dependencies`, `security` |
| 🌐 `routers/review.py` | Human-in-the-loop endpoints (`POST/GET /review`, decision). Reviewer-role gated + audited. | `reasoning/review`, `security` |

---

## `backend/app/core/` — cross-cutting plumbing

| File | Purpose |
|------|---------|
| ⚙️ `config.py` | The single validated `Settings` model + `get_settings()` (lru-cached). Safety-critical flag defaults + cross-field `model_validator`. **Start here to understand behavior.** |
| ⚙️ `llm.py` | Provider-agnostic LLM wrapper: `complete()`, `tool_call()`, `embed()`. **The only door to any model** — monkeypatched in every test. |
| ⚙️ `versioning.py` | `PROMPT_VERSION` constant + `VersionManifest` + `build_version_manifest()` — the reproducibility stamp on every answer. |
| ⚙️ `cache.py` | Content-addressed `Cache` protocol + `InMemoryCache`/`DiskCache`; `make_key()` (namespace:scope:sha256). |
| ⚙️ `cache_integration.py` | Thin `cached_parse`/`cached_embed`/`cached_summary`/`cached_retrieve` wrappers + `invalidate_doc_version`. |
| ⚙️ `audit.py` | Access audit log (who/what/when/outcome) — `AuditEvent`, in-memory store, `emit_audit()`. |
| ⚙️ `metrics.py` | Prometheus text-exposition registry: citation-coverage, abstention, flagged-numeric rates + latency/error counters. |
| ⚙️ `redaction.py` | Log redaction: mask secrets (`redact_secret`), truncate free text (`scrub`) so confidential content/keys never hit logs. |
| ⚙️ `tracing.py` | Per-request `RequestTrace` (retrieval hits, tool calls, citations, abstention, tokens, latency) via ContextVar; feeds metrics. |
| ⚙️ `logging.py` | Structlog JSON configuration + `get_logger()`. |
| ⚙️ `alerting.py` | Python-testable copy of the Prometheus citation-coverage alert threshold (0.95). |

---

## `backend/app/models/` — the shared data contracts (📦 all Pydantic)

| File | Represents | Key classes |
|------|-----------|-------------|
| `document.py` | Parser output | `ParsedDocument`, `ParsedPage`, `ParsedBlock`, `ParsedTable`, `TableCell`, `ContentType`, `HeadingLevel` |
| `structure.py` | Document outline | `DocumentTree`, `DocumentNode`, `ReferenceEdge`, `NodeType` |
| `chunks.py` | Retrievable units | `Chunk`, `ChunkMetadata`, `ChunkType`, `ParentMap` |
| `entities.py` | Entities/relations | `Entity`, `Relationship`, `EntityStore`, `EntityType` |
| `summaries.py` | Summaries | `Summary`, `HierarchicalSummaryStore`, `ExecutiveSummary`, `CitedClaim` |
| `retrieval.py` | Search | `SearchResult`, `RetrievalQuery` |
| `grounding.py` | Citation enforcement | `GroundedAnswer`, `GroundedClaim`, `Citation`, `Claim`, `SourceClass`, `SupportVerdict`, `CalcProvenance` |
| `numeric.py` | Numeric fidelity | `CalcResult`, `TableAnswer`, `Scale`, `Operation`, `NumericFlag`, `CellProvenance` |
| `agent.py` | Agent output | `AgentAnswer`, `ToolCallRecord` |
| `conversation.py` | Chat sessions | `Conversation`, `Message`, `MessageRole` |
| `api.py` | HTTP contract | `ChatRequest/Response`, `SummaryResponse`, `Ingest*`, `Session*`, `SourceResponse`, `Review*`, `ErrorResponse` |
| `parse_qa.py` | QA verdict | `ParseQAReport`, `PageQA`, `QAIssue`, `TableReconciliation` |
| `review.py` | HITL | `ReviewItem`, `ReviewDecision`, `ReviewStatus`, `ReviewKind`, `ReviewSpan` |
| `eval.py` | Evaluation | `GoldenSet`, `GoldenItem`, `EvalReport`, `RetrievalMetrics`, `GenerationMetrics`, `JudgeVerdict`, `PanelVerdict`, `CalibrationReport` |

---

## `eval/` — golden set, harness, CI gate (lives *outside* `backend/`)

| File | Purpose |
|------|---------|
| `run_eval.py` | The harness CLI. Pipelines: `dummy`, `retrieval`, `agent`, `--full`; `--gate` runs the CI regression gate. Re-execs under `backend/.venv` automatically. |
| `corpus.py` | Deterministic sample-doc chunker (`build_eval_chunks`: 40 chunks / 20 pages) shared by all eval consumers — so wrong-content retrieval genuinely loses recall. |
| `gate.py` | The regression-gate logic: per-slice floors, baseline±tolerance, and the per-item **numeric-fidelity teeth** (`check_numeric_fidelity_per_item`). |
| `align_golden.py` | Maintenance: re-align golden source-span pages to the deterministic chunking. |
| `embedding_bakeoff.py` | Compare embedding models (OpenAI vs. VoyageAI) on the golden set → `docs/embedding_selection.md`. |
| `make_generation_fixture.py` | Build the recorded-generation fixture the hermetic generation gate scores against. |
| `golden/` | `seed_v0.2.json` (labeled Q&A), `reviewed_appends.json` (HITL appends). |
| `sample_docs/` | `tiger.html` / `tiger.txt` — the stand-in "RHP" (actually a TimescaleDB article). |
| `fixtures/`, `baselines/`, `judge/`, `reports/` | Recorded generation fixture, committed retrieval baseline, held-out judge labels, JSON reports. |

---

## `frontend/src/` — 🎨 citation-inspection UI (React + Vite + TS)

| File | Purpose |
|------|---------|
| `App.tsx` | Shell: tabs between Summary (Part A) and Chat (Part B); shared citation viewer; lazy session creation. |
| `main.tsx` | React entry point. |
| `api/client.ts` | Typed HTTP client mapping every backend endpoint + SSE streaming helper. |
| `api/sse.ts` | Dependency-free SSE parser matching `conversation/streaming.py`'s frames. |
| `api/types.ts` | TypeScript projections of the backend's Pydantic HTTP contract. |
| `components/ChatView.tsx` | Multi-turn chat; streams tokens; renders citations + abstention. |
| `components/SummaryView.tsx` | Renders the executive summary with clickable cited claims + coverage indicator. |
| `components/CitationChip.tsx` | Clickable citation badge (index + source class + locator). |
| `components/CitationViewer.tsx` | Resolves a citation via `/sources/{ref}`; renders document vs. web source; degrades gracefully (no page image today). |
| `components/citations.ts` | Shared helpers enforcing the hard document-vs-web visual distinction. |

---

## `infra/` — 🏗️ deployment & observability

| File | Purpose |
|------|---------|
| `docker-compose.yml` | Dev stack: backend + frontend + Qdrant + Postgres + (optional) Prometheus/Grafana; health-gated startup. |
| `docker-compose.prod.yml` | Production overlay: no host DB/Qdrant ports, resource limits, read-only FS, `no-new-privileges`, secrets via env file. |
| `Dockerfile.*` | Backend/frontend images. |
| `observability/prometheus.yml`, `alerts.yml` | Scrape config + quality alerts (low citation coverage, high abstention, high flagged-numeric, elevated errors). |
| `ci.yml` | **Reference-only** copy of CI (the active one is at the git root). |

---

## `backend/tests/` — 🧪 ~30 hermetic test files

One file per milestone/subsystem (e.g. `test_grounding.py`, `test_numeric.py`,
`test_retrieval.py`, `test_agent.py`, `test_api.py`, `test_security.py`, `test_parse_qa.py`,
`test_eval_regression.py`, `test_e2e_smoke.py`, …). All hermetic. The engine room is
`conftest.py`, which injects dummy keys at collection time (via `setdefault`, so your real
keys are untouched), clears the settings cache, provides an admin-auth override, and resets
process caches between tests. **604 pass, 4 skipped** (live-gated) on this machine — verified.

`backend/scripts/seed.py` — an offline ingest→parse→chunk→index run over the sample doc that
degrades gracefully when Qdrant / an embeddings key is absent.

---

**Next:** [05 · Hot Functions Deep Dive](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md) — a
line-by-line walk through the ~12 functions that drive the core logic.
