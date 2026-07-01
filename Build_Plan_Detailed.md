# Build Plan (Detailed) — RHP Document Intelligence System

Full development flow for an **internal, auditable, quality-first** analyst tool that (A) generates faithful,
cited summaries of a 500-page Red Herring Prospectus and (B) lets analysts chat with the document using
retrieval + web search + calculator, with **every answer traceable to a page/section**.

This plan is ordered by dependency — follow it top to bottom. Each **milestone** is a shippable, independently
verifiable increment ending in a commit + push.

> Companion docs: `Draft2.md` (architecture), `Exec_Summary.md` (one-pager), `Build_Plan.md` (phase overview +
> cost/effort), `Architecture_Diagram.md` (diagrams).

---

## Key Decisions & Assumptions

These were confirmed with the requester. Anything marked **(default, swappable)** can be changed without
reshaping the plan.

| Area | Decision |
|---|---|
| Backend | Python 3.11, FastAPI, Pydantic v2, `uv` for env/deps |
| Frontend | React + Vite + TypeScript; PDF/page-image citation viewer **(default, swappable — Streamlit is the fast alternative)** |
| Parsing/OCR | Mistral OCR `mistral-ocr-4-0` primary, Docling fallback; bake-off vs Gemini 3, LlamaParse Agentic |
| Vector/search | Qdrant (dense + sparse/BM25 in one store) **(default, swappable — pgvector+OpenSearch alt)** |
| Metadata store | PostgreSQL (documents, versions, chunks, provenance, entities, eval labels) |
| Reranker | Cohere Rerank 3.5 **(default, swappable)** |
| Embeddings | OpenAI `text-embedding-3-large` baseline vs finance-tuned challenger; final pick via bake-off |
| LLM (reason/summarize/judge) | Anthropic Claude (Opus for hard reasoning/judge, Sonnet for routine) via provider-agnostic wrapper |
| Agent orchestration | Custom tool-calling loop over native LLM tool use (LangGraph optional later) |
| Eval | RAGAS + custom golden-set harness; `pytest` for regression; CI via GitHub Actions |
| Version control | `git init` + `gh repo create`; **commit + push after every milestone** |
| Scope | Full end-to-end: parsing → structure → retrieval → reasoning → API → UI → eval → ops |
| Sample data | `tiger.html` / `tiger.txt` in repo treated as an initial test document |

**Conventions**
- Conventional Commits; each milestone lists its exact commit message.
- After each milestone: `git add -A && git commit -m "<message>" && git push`.
- Every task is a checkbox; tick as you complete.
- "Gate" = the Definition of Done must fully pass before the next milestone starts.

**Repository layout (target)**
```text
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
├── infra/                 # docker-compose, Dockerfiles, CI
└── docs/
```

---

# Phase 0 — Project Setup & Foundations

High-level goal: a reproducible skeleton, config/secrets, and the evaluation scaffold that every later quality
decision depends on.

## Milestone 0.1 — Repository & Tooling Scaffold
1. **Goal:** Create the versioned project skeleton with linting, typing, and CI so all later work lands in a consistent, checked structure.
2. **Tasks**
   - [ ] `git init`; add `.gitignore` (Python, Node, `.env`, data artifacts) and `LICENSE`
   - [ ] `gh repo create document-intelligence --private --source=. --remote=origin`
   - [ ] Create the repo layout above; add `backend/pyproject.toml` with `uv`
   - [ ] Add dev tooling: `ruff`, `black`, `mypy`, `pytest`, `pre-commit`
   - [ ] Add GitHub Actions workflow (`infra/ci.yml`) running lint + type-check + tests
   - [ ] Add root `README.md` (setup, run, test instructions)
   - [ ] Move `tiger.html`/`tiger.txt` into `eval/sample_docs/`
3. **Definition of Done**
   - [ ] `uv sync` installs cleanly; `ruff check .`, `black --check .`, `mypy backend`, `pytest` all exit 0
   - [ ] CI is green on the first push
   - [ ] `git remote -v` shows `origin`; branch pushed
4. **Tests**
   - Unit: one trivial `test_smoke.py` (`assert True`) to prove the runner works — `pytest -q`
   - Manual: confirm GitHub Actions run passes on the PR/commit
5. **Git commit message:** `chore: scaffold repo, tooling, and CI`

## Milestone 0.2 — Configuration & Secrets Management
1. **Goal:** Centralize settings and API keys so providers can be swapped and secrets never hit the repo.
2. **Tasks**
   - [ ] `app/core/config.py` with Pydantic `BaseSettings` (LLM, OCR, embeddings, rerank, Qdrant, Postgres keys)
   - [ ] `.env.example` documenting every variable; load from `.env` locally
   - [ ] Provider-agnostic **LLM wrapper** (`app/core/llm.py`) with `complete()` / `tool_call()` / `embed()` interfaces
   - [ ] Structured logging setup (`app/core/logging.py`, JSON logs)
3. **Definition of Done**
   - [ ] App boots and reads config; missing required keys raise a clear error at startup
   - [ ] LLM wrapper returns a completion from a live call in a guarded integration test (skipped if no key)
   - [ ] No secrets committed (`git grep` for key patterns returns nothing)
4. **Tests**
   - Unit: `test_config.py` (defaults, missing-var error) — `pytest backend/tests/test_config.py`
   - Integration (opt-in): `RUN_LIVE=1 pytest -k llm_wrapper` hits the LLM once
5. **Git commit message:** `feat: add config, secrets, and provider-agnostic LLM wrapper`

## Milestone 0.3 — Evaluation Scaffold & Golden-Set Schema
1. **Goal:** Stand up the labeling schema and eval runner stub so quality is measurable from day one.
2. **Tasks**
   - [ ] Define golden-item schema (question, category, expected answer, **source spans**, difficulty)
   - [ ] Create `eval/golden/` with a seed set (10–20 items across factual/table/synthesis/not-in-doc) from the sample doc
   - [ ] Build `eval/run_eval.py` skeleton (loads golden set, calls a pipeline callable, writes JSON report)
   - [ ] Define metric stubs: retrieval (precision/recall/MRR), generation (faithfulness, citation correctness)
3. **Definition of Done**
   - [ ] `python eval/run_eval.py --pipeline dummy` runs end-to-end and emits a valid report file
   - [ ] Golden schema validates via Pydantic; malformed items are rejected with line-level errors
   - [ ] Seed set reviewed and checked in
4. **Tests**
   - Unit: `test_golden_schema.py` (valid/invalid items) — `pytest -k golden`
   - Manual: inspect the generated report JSON structure
5. **Git commit message:** `feat: add evaluation scaffold and golden-set schema`

---

# Phase 1 — Document Ingestion & Parsing

High-level goal: turn a raw RHP into trustworthy, versioned, multi-representation structured data.

## Milestone 1.1 — Document Model, Ingestion & Versioning
1. **Goal:** Accept a PDF/HTML document, register it with a version, and store raw + normalized artifacts.
2. **Tasks**
   - [ ] Postgres schema + migrations (Alembic): `documents`, `document_versions`, `pages`
   - [ ] Ingestion endpoint/CLI to register a document, assign `doc_version`, store raw file (object store or local)
   - [ ] Page-splitting + page-image rendering for later citation display
   - [ ] Idempotent re-ingest (same file → same version hash)
3. **Definition of Done**
   - [ ] Ingesting the sample doc creates a `document_version` row and N `pages` rows with images
   - [ ] Re-ingesting the identical file does not duplicate versions
   - [ ] Migrations apply cleanly on an empty DB
4. **Tests**
   - Integration: `test_ingest.py` against a test Postgres (docker) — `pytest -k ingest`
   - Manual: verify page count matches the source PDF
5. **Git commit message:** `feat: add document ingestion, versioning, and page rendering`

## Milestone 1.2 — Parser Integration (Primary + Fallback)
1. **Goal:** Produce multi-representation output (Markdown, JSON, tables, bboxes, OCR confidence, reading order) from a pluggable parser.
2. **Tasks**
   - [ ] Define `Parser` interface returning the canonical multi-representation object
   - [ ] Implement Mistral OCR (`mistral-ocr-4-0`) adapter (primary)
   - [ ] Implement Docling adapter (fallback)
   - [ ] Persist parsed artifacts keyed by `(doc_version, parser)`
   - [ ] Confidence-based routing: low confidence → fallback re-parse, page flagged
3. **Definition of Done**
   - [ ] Parsing the sample doc yields tables as structured objects (not just text) with page + bbox
   - [ ] Switching parser is a config change; both adapters satisfy the same interface (contract test passes)
   - [ ] Artifacts persisted and reloadable without re-parsing
4. **Tests**
   - Unit: interface contract test both adapters share — `pytest -k parser_contract`
   - Integration (opt-in, live API): `RUN_LIVE=1 pytest -k parse_sample`
   - Manual: spot-check 3 known tables for cell accuracy
5. **Git commit message:** `feat: add pluggable OCR parsing with Mistral primary and Docling fallback`

## Milestone 1.3 — Parser Bake-Off & Selection
1. **Goal:** Choose the primary parser empirically on labeled RHP pages rather than by leaderboard.
2. **Tasks**
   - [ ] Label ~15–25 representative pages (dense tables, multi-column risk factors, footnotes, restated financials) with ground-truth table cells + reading order
   - [ ] Add Gemini 3 and LlamaParse Agentic adapters as bake-off candidates
   - [ ] `eval/parser_bakeoff.py`: score table-cell accuracy, reading-order, footnote linkage per parser
   - [ ] Record results; set primary + fallback in config with rationale in `docs/parser_selection.md`
3. **Definition of Done**
   - [ ] Bake-off report ranks all candidates on the labeled set with numeric scores
   - [ ] Primary parser meets a pre-agreed table-cell accuracy threshold (documented)
   - [ ] `docs/parser_selection.md` records the decision + numbers
4. **Tests**
   - Integration: `python eval/parser_bakeoff.py --docs eval/sample_docs` produces a scored report
   - Manual: reviewer signs off on the chosen parser
5. **Git commit message:** `feat: add parser bake-off harness and record selection`

## Milestone 1.4 — Parse QA Gate
1. **Goal:** Block mis-parsed content from poisoning downstream stages via automated validation.
2. **Tasks**
   - [ ] Table arithmetic checks (subtotals→totals, balance-sheet identities, %-columns ≈ 100%)
   - [ ] Coverage checks (page count, empty/garbled pages, monotonic reading order)
   - [ ] Confidence-floor enforcement → queue pages for review
   - [ ] Primary-vs-fallback diff on a sample → flag large divergences
   - [ ] Persist QA results + a `needs_review` flag per page
3. **Definition of Done**
   - [ ] Gate runs automatically after parsing and produces a pass/fail + flagged-page list
   - [ ] A deliberately corrupted table fixture is caught (arithmetic check fails)
   - [ ] Clean sample doc passes the gate
4. **Tests**
   - Unit: `test_parse_qa.py` with good + corrupted table fixtures — `pytest -k parse_qa`
   - Integration: gate runs on the sample doc end-to-end
5. **Git commit message:** `feat: add parse QA gate with table and coverage validation`

---

# Phase 2 — Structural Understanding & Chunking

High-level goal: represent document structure, entities, and cross-references, then chunk and pre-summarize.

## Milestone 2.1 — Structure Tree & Reference Edges
1. **Goal:** Build the Document→Chapter→Section→Paragraph/Table/Footnote tree with reference edges to power expansion.
2. **Tasks**
   - [ ] Derive the hierarchy from parser headings/structure
   - [ ] Extract reference edges (`references`, `continued_on`, `belongs_to`, `cites`) e.g. "See Note 24"
   - [ ] Persist tree + edges keyed to `doc_version`
3. **Definition of Done**
   - [ ] Sample doc produces a navigable tree with correct top-level sections (Risk Factors, Financials, etc.)
   - [ ] "See Note N" style references resolve to the target node in ≥90% of a labeled sample
4. **Tests**
   - Unit: `test_structure.py` on a fixture with known headings/refs — `pytest -k structure`
   - Manual: eyeball the tree for the sample doc
5. **Git commit message:** `feat: build document structure tree and reference edges`

## Milestone 2.2 — Entity & Cross-Reference Layer (lightweight)
1. **Goal:** Extract entities and relationships as structured metadata (not a full KG) to answer entity questions.
2. **Tasks**
   - [ ] LLM extraction pass for entities (companies, directors, investors, subsidiaries, laws, metrics, risks, dates, shareholding)
   - [ ] Store entities + relationships in a small relational schema linked to source spans
   - [ ] Entity-lookup function (`find_entity`) returning entities with provenance
3. **Definition of Done**
   - [ ] "Which investors have board seats?" resolvable via entity + cross-ref lookup on the sample doc
   - [ ] Every extracted entity carries a source `(page, section)` span
4. **Tests**
   - Unit: `test_entities.py` on a labeled fixture (precision/recall vs gold entities) — `pytest -k entities`
   - Manual: review extracted promoter/investor list against the doc
5. **Git commit message:** `feat: add lightweight entity and cross-reference extraction`

## Milestone 2.3 — Structure-Aware Chunking & Provenance
1. **Goal:** Produce structure-aware chunks with rich metadata + provenance and whole, arithmetic-checked tables.
2. **Tasks**
   - [ ] Structure-aware chunker (respects sections/paragraphs; never splits tables)
   - [ ] Attach metadata: `page, section, parent, entities, references, content_type, doc_version, parser, bbox`
   - [ ] Serialize table chunks as structured, arithmetic-checked table objects
   - [ ] Parent-map (child→section→chapter) persisted
3. **Definition of Done**
   - [ ] Chunks cover 100% of document text (no dropped pages); count is reproducible
   - [ ] Every chunk has complete provenance metadata (schema-validated)
   - [ ] Table chunks reload as computable objects, not just Markdown
4. **Tests**
   - Unit: `test_chunker.py` (coverage %, no table splits, metadata completeness) — `pytest -k chunk`
   - Manual: inspect a sampled chunk's metadata
5. **Git commit message:** `feat: add structure-aware chunking with provenance metadata`

## Milestone 2.4 — Hierarchical Summaries (pre-computed)
1. **Goal:** Generate section→chapter→document summaries to enable coarse-to-fine retrieval and Part A.
2. **Tasks**
   - [ ] Section summarizer (faithfulness-biased prompt; cite source spans)
   - [ ] Compose chapter summaries from section summaries; document summary from chapter summaries
   - [ ] Persist summaries with links back to source sections
3. **Definition of Done**
   - [ ] Every section has a summary with citations to its own spans
   - [ ] Document summary generated and drill-back links resolve to real sections
   - [ ] Faithfulness spot-check: no unsupported claim in a reviewed sample of 10 summaries
4. **Tests**
   - Integration: `pytest -k summaries` (structure + citation presence)
   - Manual: analyst reviews 5 section summaries for faithfulness
5. **Git commit message:** `feat: add hierarchical section/chapter/document summaries`

---

# Phase 3 — Indexing & Retrieval

High-level goal: hybrid retrieval with fusion + reranking that provably beats a dense-only baseline.

## Milestone 3.1 — Index Infrastructure & Embedding Pipeline
1. **Goal:** Stand up Qdrant + the embedding pipeline so chunks can be indexed and searched.
2. **Tasks**
   - [ ] `docker-compose` for Qdrant + Postgres in `infra/`
   - [ ] Embedding pipeline (batching, retries) via the LLM wrapper's `embed()`
   - [ ] Qdrant collection schema (dense vectors + payload metadata + sparse vectors)
   - [ ] Idempotent (re)index keyed by `doc_version`
3. **Definition of Done**
   - [ ] `docker-compose up` brings up Qdrant + Postgres; health checks pass
   - [ ] Indexing the sample doc populates Qdrant with correct vector + payload counts
   - [ ] Re-index of same version is idempotent
4. **Tests**
   - Integration: `pytest -k indexing` against dockerized Qdrant
   - Manual: Qdrant dashboard shows expected point count
5. **Git commit message:** `feat: add Qdrant infra and embedding/index pipeline`

## Milestone 3.2 — Dense + Sparse (BM25) Indexing
1. **Goal:** Index both dense and BM25 sparse representations (BM25 is co-primary for RHP exact-token queries).
2. **Tasks**
   - [ ] Sparse/BM25 indexing (Qdrant sparse vectors or `bm25s`)
   - [ ] Dense search fn + sparse search fn, each returning ranked hits with scores + provenance
3. **Definition of Done**
   - [ ] Exact-token query (e.g. an ISIN / "Regulation X") returns the correct chunk via BM25
   - [ ] Semantic query returns relevant chunks via dense search
   - [ ] Both return provenance for every hit
4. **Tests**
   - Unit/Integration: `test_search.py` with exact-match and semantic queries — `pytest -k search`
5. **Git commit message:** `feat: add dense and BM25 sparse retrieval`

## Milestone 3.3 — Hybrid Retrieval & RRF Fusion
1. **Goal:** Fuse dense + sparse (+ entity) result lists with Reciprocal Rank Fusion.
2. **Tasks**
   - [ ] RRF implementation combining ranked lists
   - [ ] `retrieve()` entrypoint: multi-query rewrite → dense + sparse → RRF → top-k with provenance
   - [ ] Wire the retriever into `eval/run_eval.py`
3. **Definition of Done**
   - [ ] Hybrid+RRF beats dense-only on the golden set's retrieval metrics (MRR@k, recall) — numbers recorded
   - [ ] Retriever returns provenance for every result
4. **Tests**
   - Integration: `python eval/run_eval.py --pipeline retrieval` reports hybrid vs dense
5. **Git commit message:** `feat: add hybrid retrieval with RRF fusion`

## Milestone 3.4 — Cross-Encoder Reranker
1. **Goal:** Add reranking after fusion — the single biggest measured retrieval-quality gain.
2. **Tasks**
   - [ ] Cohere Rerank 3.5 adapter behind a `Reranker` interface (swappable)
   - [ ] Insert rerank stage over the fused candidate pool
   - [ ] Make reranker on/off a config flag for A/B in eval
3. **Definition of Done**
   - [ ] Reranked pipeline shows a material gain (target ≈ +10pp Recall@5 / MRR@3) over unreranked on the golden set — recorded
   - [ ] Reranker is swappable via config (contract test passes)
4. **Tests**
   - Integration: `python eval/run_eval.py --pipeline retrieval --rerank on|off` compares
5. **Git commit message:** `feat: add cross-encoder reranking stage`

## Milestone 3.5 — Expansion (Parent / Table / Cross-Reference)
1. **Goal:** Expand results to full context: parent section, whole table, and followed references.
2. **Tasks**
   - [ ] Parent expansion (paragraph→section) when helpful
   - [ ] Table expansion (return whole table object for a matched row)
   - [ ] Cross-reference following via Stage 2 edges ("See Note 24")
   - [ ] Keep **HyDE off by default**; add behind a flag with an eval toggle only
3. **Definition of Done**
   - [ ] A matched table row returns the full table; a referenced note is retrievable via its edge
   - [ ] Expansion does not reduce golden-set metrics (no regression)
   - [ ] HyDE default is off (config asserts it)
4. **Tests**
   - Integration: `pytest -k expansion` (table/parent/xref cases)
   - Regression: `python eval/run_eval.py --pipeline retrieval` unchanged-or-better
5. **Git commit message:** `feat: add parent, table, and cross-reference expansion`

## Milestone 3.6 — Embedding Bake-Off & Retrieval Gate
1. **Goal:** Finalize the embedding model on our own data and lock a retrieval-quality gate.
2. **Tasks**
   - [ ] Bake-off: OpenAI `text-embedding-3-large` vs a finance-tuned challenger on the golden set
   - [ ] Record decision in `docs/embedding_selection.md`
   - [ ] Freeze a retrieval-metrics baseline that CI will guard against regressions
3. **Definition of Done**
   - [ ] Embedding choice justified with golden-set numbers (not MTEB rank)
   - [ ] Baseline metrics committed; a regression test fails if retrieval drops below threshold
4. **Tests**
   - Integration: `python eval/embedding_bakeoff.py` produces a scored report
   - Regression: `pytest -k retrieval_gate`
5. **Git commit message:** `feat: finalize embedding selection and retrieval regression gate`

---

# Phase 4 — Reasoning Layers

High-level goal: correct numbers, grounded answers, faithful summaries, and a tool-using agent.

## Milestone 4.1 — Numeric-Fidelity Layer
1. **Goal:** Guarantee numeric correctness via table-QA over cells + a calculator + unit/period guards.
2. **Tasks**
   - [ ] `calculate()` tool for all arithmetic (ratios, growth, dilution, totals)
   - [ ] Table-QA resolving numeric questions against structured cells (not prose)
   - [ ] Unit/period/scale guards (₹ lakh vs crore vs mn; fiscal periods) + reconciliation checks
3. **Definition of Done**
   - [ ] Numeric golden slice hits its accuracy target; no arithmetic done by free-hand generation
   - [ ] A unit-mismatch fixture is flagged rather than silently answered
4. **Tests**
   - Unit: `test_numeric.py` (calculator, unit guards, reconciliation) — `pytest -k numeric`
   - Integration: numeric slice of `eval/run_eval.py`
5. **Git commit message:** `feat: add numeric-fidelity layer with table-QA and calculator`

## Milestone 4.2 — Grounding & Citation Enforcement
1. **Goal:** Enforce that every claim is grounded and cited, with "I don't know" as a valid output.
2. **Tasks**
   - [ ] Post-generation citation check: cited spans were retrieved and support the claim
   - [ ] Two-phase acceptance (fulfills request → fully grounded); drop/re-retrieve unsupported claims
   - [ ] First-class "I don't know" when evidence is weak/absent; confidence surfacing
3. **Definition of Done**
   - [ ] 100% of answer claims carry a resolvable citation or are dropped
   - [ ] "Not in document" golden items return an abstention, not a fabrication
4. **Tests**
   - Unit: `test_grounding.py` (unsupported claim dropped; abstention path) — `pytest -k grounding`
   - Integration: not-in-doc slice of the golden set → 100% abstention
5. **Git commit message:** `feat: add grounding, citation enforcement, and abstention`

## Milestone 4.3 — Part A: Summarization Service
1. **Goal:** Deliver the faithful, cited executive/section summary product on the hierarchical summaries.
2. **Tasks**
   - [ ] Summarization service assembling hierarchical summaries into an executive summary
   - [ ] Faithfulness-biased prompting; explicit "omitted for space" over loose paraphrase
   - [ ] Every summary claim carries citations
3. **Definition of Done**
   - [ ] Executive summary generated for the sample doc with citations on every substantive claim
   - [ ] Faithfulness score meets target on the summary eval slice
4. **Tests**
   - Integration: `pytest -k summarization` (citation coverage, structure)
   - Manual: analyst faithfulness review of the exec summary
5. **Git commit message:** `feat: add faithful hierarchical summarization service`

## Milestone 4.4 — Part B: Agent Orchestrator & Tools
1. **Goal:** A tool-using agent that plans retrieval, uses web search + calculator, and returns cited answers.
2. **Tasks**
   - [ ] Agent loop over native tool-calling with tools: `search_semantic`, `search_bm25`, `search_tables`, `follow_reference`, `find_entity`, `retrieve_page`, `web_search`, `calculate`, `summarize_section`
   - [ ] Web search as a **distinct cited source class** (never overrides doc facts)
   - [ ] Tool-call budget + loop guard; every tool result carries provenance
3. **Definition of Done**
   - [ ] Agent answers factual, table/numeric, and cross-section questions on the sample doc with citations
   - [ ] Web-sourced facts are visibly labeled separately from document facts
   - [ ] Loop guard prevents runaway tool calls (tested)
4. **Tests**
   - Integration: full-pipeline run of `eval/run_eval.py --pipeline agent`
   - Unit: `test_agent_guard.py` (budget/loop limits) — `pytest -k agent`
5. **Git commit message:** `feat: add agentic orchestrator with retrieval, web, and calculator tools`

---

# Phase 5 — API & Frontend Integration

High-level goal: expose the system over FastAPI and a React UI with citation viewing.

## Milestone 5.1 — FastAPI Service
1. **Goal:** Expose ingestion, summary, chat, and source-retrieval over a documented HTTP API.
2. **Tasks**
   - [ ] Routers: `POST /documents` (ingest), `GET /documents/{id}/summary`, `POST /chat`, `GET /sources/{ref}`
   - [ ] Request/response Pydantic models; OpenAPI docs
   - [ ] Error handling + health endpoint
3. **Definition of Done**
   - [ ] All endpoints return 200 on happy paths; `/docs` renders OpenAPI
   - [ ] `/chat` returns an answer object with citations array
   - [ ] Health endpoint returns 200
4. **Tests**
   - Integration: `pytest -k api` using FastAPI `TestClient`; `curl localhost:8000/health`
   - Manual: exercise endpoints via `/docs`
5. **Git commit message:** `feat: add FastAPI service for ingest, summary, and chat`

## Milestone 5.2 — Conversation State & Streaming
1. **Goal:** Support multi-turn chat sessions with streamed, citation-carrying responses.
2. **Tasks**
   - [ ] Session/conversation persistence (Postgres)
   - [ ] Streaming responses (SSE) with incremental tokens + final citations
   - [ ] Per-session document scoping
3. **Definition of Done**
   - [ ] A multi-turn conversation retains context across turns
   - [ ] Streamed response completes with a citations payload
4. **Tests**
   - Integration: `pytest -k chat_session` (multi-turn, streaming assembles fully)
   - Manual: observe streaming via `curl -N`
5. **Git commit message:** `feat: add conversation state and streaming chat`

## Milestone 5.3 — Frontend (Chat + Summary + Citation Viewer)
1. **Goal:** A React UI where analysts read summaries, chat, and click any citation to see the exact source page.
2. **Tasks**
   - [ ] Vite + React + TS app in `frontend/`; API client
   - [ ] Summary view; chat view with streaming
   - [ ] **Citation viewer**: click a citation → render the source page image with the region highlighted
   - [ ] Visual separation of document vs web sources; abstention rendered clearly
3. **Definition of Done**
   - [ ] `npm run build` succeeds; app renders summary + chat against the live API
   - [ ] Clicking a citation opens the correct page image
   - [ ] Web vs document sources are visually distinct
4. **Tests**
   - Unit: component tests — `npm test` (Vitest)
   - Lint: `npm run lint`
   - Manual: end-to-end click-through on the sample doc
5. **Git commit message:** `feat: add React UI with chat, summary, and citation viewer`

## Milestone 5.4 — End-to-End Integration
1. **Goal:** Wire everything into a single runnable stack and verify the full user journey.
2. **Tasks**
   - [ ] `docker-compose` for backend + frontend + Qdrant + Postgres
   - [ ] Seed script: ingest → parse → index → ready-to-query
   - [ ] Smoke test covering ingest → summary → chat → citation view
3. **Definition of Done**
   - [ ] `docker-compose up` yields a working app reachable in the browser
   - [ ] The E2E smoke test passes from a clean state
4. **Tests**
   - E2E: `pytest -k e2e_smoke` (or Playwright) covering the full journey
   - Manual: run the documented demo script
5. **Git commit message:** `feat: wire full stack with docker-compose and E2E smoke test`

---

# Phase 6 — Evaluation, Guardrails & Hardening

High-level goal: make quality measurable, calibrated, and regression-protected.

## Milestone 6.1 — Full Golden-Set Eval Harness & Metrics
1. **Goal:** Expand the golden set and produce component-level metrics (retrieval vs generation) via RAGAS + custom.
2. **Tasks**
   - [ ] Grow golden set to statistically useful size per slice (high-risk categories upsized)
   - [ ] Integrate RAGAS (faithfulness, answer relevance, context precision/recall) + citation correctness
   - [ ] Report separates retrieval failures from generation failures
3. **Definition of Done**
   - [ ] `python eval/run_eval.py --full` reports per-slice retrieval + generation metrics
   - [ ] Each metric has a documented target threshold
4. **Tests**
   - Integration: full eval run produces a complete report
   - Manual: review metric breakdown by slice
5. **Git commit message:** `feat: add full eval harness with RAGAS and component metrics`

## Milestone 6.2 — LLM-as-Judge Panel & Calibration
1. **Goal:** Add a multi-model judge panel calibrated against human labels (LLM judges alone are unreliable).
2. **Tasks**
   - [ ] ≥3-model judge panel with majority/agg scoring
   - [ ] Validate judge prompt against a human-labeled held-out set; record alignment
   - [ ] Use panel offline + for high-stakes answers; single judge inline for cost
3. **Definition of Done**
   - [ ] Judge panel alignment with human labels meets a documented threshold on the held-out set
   - [ ] Judge prompt + calibration numbers recorded in `docs/judge_calibration.md`
4. **Tests**
   - Integration: `pytest -k judge` (panel aggregation; alignment computed)
   - Manual: compare panel verdicts vs human labels on a sample
5. **Git commit message:** `feat: add calibrated multi-model LLM-as-judge panel`

## Milestone 6.3 — Regression Tests in CI
1. **Goal:** Block quality regressions automatically on every change.
2. **Tasks**
   - [ ] Wire the eval gate into CI (thresholds for retrieval + faithfulness + citation coverage)
   - [ ] Cache indexes/fixtures for fast CI runs
   - [ ] Fail the build on threshold breach
3. **Definition of Done**
   - [ ] A deliberate quality-lowering change fails CI
   - [ ] CI eval run completes within an acceptable time budget
4. **Tests**
   - CI: eval job runs on PR; passes on main, fails on a seeded regression
5. **Git commit message:** `ci: add eval regression gate to pipeline`

## Milestone 6.4 — Guardrails End-to-End & Red-Team
1. **Goal:** Verify guardrails hold under adversarial and edge-case inputs.
2. **Tasks**
   - [ ] Red-team prompts (prompt injection via document/web content, out-of-scope, numeric traps)
   - [ ] Assert abstention + citation enforcement hold under these
   - [ ] Document handling of failures
3. **Definition of Done**
   - [ ] Red-team suite passes: no ungrounded claims, no injection-driven behavior, correct abstentions
4. **Tests**
   - Integration: `pytest -k redteam`
   - Manual: review red-team report
5. **Git commit message:** `test: add guardrail red-team suite`

---

# Phase 7 — Observability & Production Readiness

High-level goal: operate, secure, and maintain the system.

## Milestone 7.1 — Logging, Tracing & Monitoring
1. **Goal:** Make runtime behavior observable (retrievals, tool calls, citations, confidence, feedback).
2. **Tasks**
   - [ ] Structured request tracing (retrieval hits, tool calls, tokens, latency)
   - [ ] Metrics: citation-coverage rate, abstention rate, flagged-numeric rate
   - [ ] Dashboard (Grafana or hosted) + basic alerts
3. **Definition of Done**
   - [ ] A chat request emits a full trace; dashboard shows the key rates
   - [ ] An alert fires on a simulated citation-coverage drop
4. **Tests**
   - Integration: `pytest -k observability` (trace fields present)
   - Manual: view dashboard populated by test traffic
5. **Git commit message:** `feat: add logging, tracing, and monitoring dashboards`

## Milestone 7.2 — Caching Layer
1. **Goal:** Cache expensive artifacts (parses, embeddings, summaries, repeated retrievals) for cost + reproducibility.
2. **Tasks**
   - [ ] Content-addressed caches for parses/embeddings/summaries
   - [ ] Retrieval result cache with invalidation on `doc_version` change
3. **Definition of Done**
   - [ ] Re-running ingest/query on an unchanged doc hits caches (measurably faster; no re-parse)
   - [ ] Cache invalidates correctly on new version
4. **Tests**
   - Integration: `pytest -k cache` (hit/miss + invalidation)
5. **Git commit message:** `feat: add caching for parses, embeddings, and retrieval`

## Milestone 7.3 — Security, PII & Access Control
1. **Goal:** Enforce access control and audit logging appropriate for confidential pre-listing RHPs.
2. **Tasks**
   - [ ] AuthN/AuthZ on API + UI; per-document access scoping
   - [ ] Audit log of who queried what, when
   - [ ] Data-handling policy doc (what is sent to which cloud API)
3. **Definition of Done**
   - [ ] Unauthorized access is rejected (401/403); authorized flows work
   - [ ] Audit log records every query with user + document + timestamp
4. **Tests**
   - Integration: `pytest -k security` (authz matrix, audit entries)
   - Manual: attempt unauthorized access
5. **Git commit message:** `feat: add auth, access control, and audit logging`

## Milestone 7.4 — Human-in-the-Loop Review Workflow
1. **Goal:** Route published summaries and high-stakes answers through analyst review, feeding edits back to the golden set.
2. **Tasks**
   - [ ] Review queue UI with inline source spans for one-click verification
   - [ ] Approve/edit/reject actions; captured edits become new golden labels
3. **Definition of Done**
   - [ ] An answer can be routed to review, edited, approved, and the edit lands in the golden set
4. **Tests**
   - Integration: `pytest -k hitl` (review lifecycle → golden-set append)
   - Manual: run the review flow on a sample answer
5. **Git commit message:** `feat: add human-in-the-loop review workflow`

## Milestone 7.5 — Deployment & Runbook
1. **Goal:** Deploy the stack reproducibly with a documented operational runbook.
2. **Tasks**
   - [ ] Production Dockerfiles + deploy config (target env of choice)
   - [ ] Pin model/parser/prompt versions per release; record with each answer for reproducibility
   - [ ] Runbook: deploy, rollback, re-index, incident response in `docs/runbook.md`
3. **Definition of Done**
   - [ ] A clean deploy from scratch succeeds following the runbook
   - [ ] Versions are pinned and recorded on answers (reproducible audit)
4. **Tests**
   - Manual: perform a full deploy + a rollback per runbook
   - Smoke: post-deploy `pytest -k e2e_smoke` against the deployed env
5. **Git commit message:** `feat: add deployment config and operational runbook`

---

# Phase 8 (Optional / Conditional) — Graph Escalation

High-level goal: only if logged usage proves sustained multi-hop demand.

## Milestone 8.1 — Multi-Hop Demand Instrumentation
1. **Goal:** Measure whether analysts actually ask multi-hop questions that current retrieval underserves.
2. **Tasks**
   - [ ] Classify/log queries as single- vs multi-hop; track failure/low-confidence on multi-hop
   - [ ] Report on multi-hop volume and quality gap
3. **Definition of Done**
   - [ ] A report quantifies multi-hop demand and the measured quality gap
4. **Tests**
   - Integration: `pytest -k hop_metrics`; Manual: review the report
5. **Git commit message:** `feat: add multi-hop query instrumentation`

## Milestone 8.2 — Knowledge Graph Build (conditional)
1. **Goal:** If justified, add a knowledge graph + traversal for multi-hop reasoning.
2. **Tasks**
   - [ ] Build KG from the entity/cross-ref layer; add graph-traversal retrieval tool
   - [ ] A/B multi-hop queries: graph traversal vs current pipeline
3. **Definition of Done**
   - [ ] Graph traversal shows a measured lift on the multi-hop slice; otherwise the phase is closed as "not justified"
4. **Tests**
   - Integration: `python eval/run_eval.py --pipeline agent --graph on|off` compares on multi-hop slice
5. **Git commit message:** `feat: add knowledge graph and multi-hop traversal retrieval`

---

## Execution Checklist (per milestone)
- [ ] All milestone tasks ticked
- [ ] Definition of Done fully passes
- [ ] Tests green (`pytest` / `npm test` / relevant commands)
- [ ] `git add -A && git commit -m "<milestone message>" && git push`
- [ ] CI green on the pushed commit before starting the next milestone
