# 03 · Repository Architecture & Data Flow

> **Prerequisite:** [01 · Conceptual Foundations](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md)
> for vocabulary, [02 · Design Choices](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md) for the
> "why". This document is the **map**: how the pieces fit, the exact path a document takes, and
> the configuration that controls it all.

---

## 1. The 10,000-foot view

The system is a **layered pipeline**. Data flows strictly downhill, each layer depending only
on the ones above it. This is the single most useful mental model for the whole repo:

```
INGESTION → STRUCTURE → CHUNKING → INDEXING → RETRIEVAL → REASONING → API
```

| Layer | Question it answers | Directory |
|-------|--------------------|-----------|
| **Ingestion** | "Turn raw bytes into a validated, versioned, parsed document." | `backend/app/ingestion/` |
| **Structure** | "What's the document's outline, entities, and cross-references?" | `backend/app/structure/` |
| **Chunking** | "Break it into retrievable pieces + hierarchical summaries." | `backend/app/chunking/` |
| **Indexing** | "Embed the chunks; store them for dense + sparse search." | `backend/app/indexing/` |
| **Retrieval** | "Given a question, find the best chunks." | `backend/app/retrieval/` |
| **Reasoning** | "Compose a grounded, cited answer — or abstain." | `backend/app/reasoning/` |
| **API** | "Expose it all over authenticated HTTP." | `backend/app/api/` |

Two cross-cutting layers support all of the above:

- **`core/`** — config, the LLM wrapper, caching, audit, metrics, redaction, tracing,
  versioning. The plumbing.
- **`models/`** — Pydantic data contracts shared by every layer (`ParsedDocument`, `Chunk`,
  `SearchResult`, `Citation`, `GroundedAnswer`, …). The nouns.

> **The golden rule that makes this testable:** the LLM is reached *only* through
> `core/llm.py`. So a test can drive the entire agent + grounding loop deterministically by
> monkeypatching two functions (`complete` / `tool_call`). No keys, no network. This is why
> the suite is hermetic — **604 tests pass with zero external dependencies** (verified).

---

## 2. Project layout (top level)

```
document-intelligence/                 ← the project subtree (git root is one level up)
├── backend/
│   ├── app/                           ← THE SYSTEM (see layers above)
│   │   ├── ingestion/  structure/  chunking/  indexing/
│   │   ├── retrieval/  reasoning/   api/       conversation/
│   │   ├── core/       models/
│   ├── tests/                         ← ~600 hermetic tests, one file per milestone
│   ├── scripts/                       ← seed.py (offline ingest→chunk→index demo)
│   └── .venv/                         ← Python 3.14 virtualenv
├── frontend/                          ← React + Vite + TypeScript citation-inspection UI
│   └── src/                           ← App, ChatView, SummaryView, CitationViewer, api client
├── eval/                              ← golden set + hermetic harness + CI regression gate
│   ├── golden/  sample_docs/  fixtures/  baselines/  judge/  reports/
├── infra/                             ← docker-compose (base + prod), Dockerfiles, observability
├── docs/                              ← architecture-decision docs + THIS beginner suite (01–06)
└── .github/workflows/                 ← (reference copy; the ACTIVE CI lives at the git root)
```

For the exhaustive, file-by-file breakdown, see
[04 · File-by-File Explorer](04_FILE_BY_FILE_EXPLORER.md).

---

## 3. The two journeys

There are two things a user does, and they exercise different parts of the pipeline.

### Journey 1 — Ingestion (happens once per document)

`raw bytes` → parse → **Parse QA gate** → version → store → chunk → embed → index into Qdrant +
build BM25. After this, the document is queryable.

### Journey 2 — Query (happens per question)

`question` → retrieve (dense + BM25 → RRF → rerank → expand) → agent tool loop → **grounding
gate** → cited answer *or* abstention → HTTP response with resolvable citations.

Both are drawn together below.

---

## 4. The complete data-flow diagram

This traces a document from upload all the way to a cited answer. It shows **both** the
path that ships today (solid) and the **[DESIGNED / DEFERRED]** Mistral OCR path (dashed).

```mermaid
flowchart TD
    subgraph CLIENT["Client"]
        UP["Analyst uploads a document<br/>(HTML/text today; PDF is the design target)"]
        Q["Analyst asks a question"]
    end

    %% ---------- INGESTION ----------
    subgraph ING["① INGESTION  (app/ingestion)"]
        SVC["ingest_document()<br/>service.py"]
        VER["content-address version<br/>v-sha256(bytes)[:16]  (idempotent)"]
        SEL{"get_parser(settings)<br/>parser.py"}
        HTMLP["HTMLParser / TextParser<br/>[SHIPS TODAY]"]
        OCR["MistralOCRParser (mistral-ocr-4-0)<br/>Docling fallback<br/>[DESIGNED / DEFERRED]<br/>raises ParserNotImplementedError"]
        PD["ParsedDocument<br/>pages · blocks · tables · reading order"]
        QA{"Parse QA gate<br/>parse_qa.py<br/>tables cross-foot? coverage? confidence?"}
        STORE[("DocumentStore<br/>raw + parsed + QA report<br/>(in-memory)")]
        REVIEW["mark needs_review<br/>NOT indexed"]
    end

    %% ---------- STRUCTURE / CHUNK / INDEX ----------
    subgraph BUILD["② STRUCTURE → ③ CHUNKING → ④ INDEXING"]
        TREE["build_tree()<br/>structure/tree.py<br/>heading hierarchy + xref edges"]
        ENT["extract_entities()<br/>structure/entities.py (LLM)"]
        CHUNK["chunk_document()<br/>chunking/chunker.py<br/>structure-aware; tables never split"]
        EMB["embed_texts()<br/>indexing/pipeline.py<br/>(cached, retry)"]
        QDRANT[("Qdrant<br/>dense vectors")]
        BM25[("BM25Index<br/>sparse, in-memory")]
    end

    %% ---------- RETRIEVAL ----------
    subgraph RET["⑤ RETRIEVAL  (app/retrieval/retriever.py)"]
        DENSE["dense_search()<br/>(Qdrant)"]
        SPARSE["bm25_search()<br/>(co-primary!)"]
        RRF["rrf_fuse()<br/>Reciprocal Rank Fusion"]
        RERANK["Cohere rerank<br/>cross-encoder"]
        EXPAND["expand_results()<br/>parent · table · xref"]
    end

    %% ---------- REASONING ----------
    subgraph REASON["⑥ REASONING  (app/reasoning)"]
        AGENT["run_agent()<br/>agent.py<br/>tool-calling loop + budget"]
        TOOLS["tools.py<br/>search · calculate · web · tables · entity"]
        GROUND{"ground_answer()<br/>grounding.py<br/>cited? supported? numbers exact?"}
        ANS["AgentAnswer<br/>cited claims + version manifest"]
        ABSTAIN["Abstention<br/>'I don't know' (first-class)"]
    end

    %% ---------- API ----------
    subgraph API["⑦ API  (app/api, FastAPI)"]
        AUTHZ["auth + per-doc scope<br/>security.py"]
        RESP["ChatResponse / SummaryResponse<br/>+ resolvable citations"]
    end

    UP --> SVC --> VER --> SEL
    SEL -- "auto/html/text" --> HTMLP --> PD
    SEL -. "mistral/docling" .-> OCR -. "when built" .-> PD
    PD --> QA
    QA -- "pass" --> STORE
    QA -- "hard fail" --> REVIEW
    STORE --> TREE --> ENT --> CHUNK --> EMB --> QDRANT
    CHUNK --> BM25

    Q --> AUTHZ --> AGENT
    AGENT --> TOOLS
    TOOLS --> DENSE & SPARSE
    DENSE --> RRF
    SPARSE --> RRF --> RERANK --> EXPAND --> AGENT
    QDRANT -.-> DENSE
    BM25 -.-> SPARSE
    AGENT --> GROUND
    GROUND -- "claims survive" --> ANS --> RESP
    GROUND -- "too weak" --> ABSTAIN --> RESP
    RESP --> Q
```

**How to read it:** follow the solid arrows for the real, shipping path. The one dashed
detour (`SEL -. mistral/docling .-> OCR`) is the deferred OCR seam — today it raises rather
than producing a `ParsedDocument`. Everything from `ParsedDocument` onward is fully built and
tested regardless of which parser produced it.

---

## 5. Step-by-step: what actually happens on ingest

Concretely, when you `POST /documents` with the sample file (traced through the real code):

1. **Read input** — `api/routers/documents.py::_read_input()` handles multipart upload or a
   JSON path reference.
2. **Version** — `ingestion/service.py::_content_version()` hashes the bytes →
   `v-<16 hex>`. Identical bytes = same version = **idempotent** (no re-parse, `service.py:88-92`).
3. **Select parser** — `parser.py::get_parser(settings)`. With the default
   `PRIMARY_PARSER=auto`, it content-detects HTML vs text (`parser.py:502-506`).
4. **Parse** — the parser produces a `ParsedDocument` (pages, blocks, tables, reading order).
   Wrapped in a content-addressed parse cache (`service.py:108-117`).
5. **Parse QA gate (mandatory)** — `parse_qa.py::run_parse_qa()` cross-foots table totals,
   checks coverage/confidence. A hard failure marks the version `needs_review` and makes it
   **not indexable** (`service.py:119-131`). A wrong number is worse than "I don't know".
6. **Store** — the `StoredDocument` (raw + parsed + QA report + flags) goes into the
   in-memory `DocumentStore` (`ingestion/store.py`).
7. **Structure + chunk (lazy)** — on first query for a version, `dependencies.py::chunks_for()`
   builds the tree (`structure/tree.py`) and chunks (`chunking/chunker.py`), caching the result
   so chunk ids are stable across requests (`api/dependencies.py:40-59`).
8. **Index** — `indexing/pipeline.py::embed_texts()` embeds chunks (cached + retry) and
   `indexing/qdrant.py::index_chunks()` upserts them; `guard_indexable()` refuses a version the
   QA gate blocked (`qdrant.py:38`). BM25 is built from the same chunks
   (`retrieval/sparse.py::build_bm25_index()`).

For the offline demo of steps 1–8 without a running server, see `backend/scripts/seed.py` and
[06 · Hands-On](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md).

---

## 6. Step-by-step: what happens on a chat question

When you `POST /chat` (traced through `api/routers/chat.py` → `reasoning/agent.py`):

1. **Authorize** — `security.py::authorize_document()` checks the caller's per-document scope
   (deny-by-default). Everything is wrapped in a `request_trace()` for structured logging.
2. **Agent loop** — `agent.py::run_agent()` runs a tool-calling loop (`agent.py:259-315`). The
   model calls provenance-bearing tools (`search_semantic`, `search_bm25`, `search_tables`,
   `calculate`, `follow_reference`, `find_entity`, `retrieve_page`, `web_search`,
   `summarize_section`). A hard **tool budget** (`agent_max_tool_calls=12`) prevents runaway
   loops — on exhaustion it forces a final compose.
3. **Retrieve** — the search tools call `retrieval/retriever.py::retrieve()`: dense + BM25 →
   RRF → rerank → expand.
4. **Compose** — the model writes one cited claim per line.
5. **Ground** — `grounding.py::ground_answer()` drops any claim that isn't cited to a retrieved
   span, isn't entailed by it, or asserts a number the span doesn't contain. Too few survivors
   → **abstention**.
6. **Attach web citations** — only web facts the model *explicitly referenced* are stapled on,
   as the distinct `source_class=web`, after document grounding (`agent.py:188-214`).
7. **Stamp + return** — a `VersionManifest` (`core/versioning.py`) is attached for
   reproducibility, and the answer is projected to a `ChatResponse` with resolvable citations.

---

## 7. Configuration: the control panel

Everything tunable lives on one validated Pydantic model: `Settings` in
`backend/app/core/config.py`, loaded from environment / `.env` and cached by
`get_settings()`. Copy `.env.example` → `.env` and fill in keys. **Only
`ANTHROPIC_API_KEY` is required to boot**; everything else degrades gracefully when absent.

### 7.1 The safety-critical feature flags

These defaults are **asserted by tests** (`tests/test_config.py`) — neutering one turns the
suite red by design:

| Flag | Default | Why | `config.py` |
|------|---------|-----|-------------|
| `hyde_enabled` | **False** | HyDE fabricates numbers on financial docs | `:189` |
| `web_search_enabled` | **False** | Web is a distinct source class, never a silent override | `:110` |
| `auth_enabled` | **True** | RHPs are confidential; refused *off* outside `development` | `:164`, `:207` |
| `auth_dev_bypass` | **False** | Local-only escape hatch; refused outside `development` | `:170`, `:214` |
| `parse_qa_block_on_fail` | **True** | A hard-failed parse is not indexed silently | `:78` |
| `judge_panel_enabled` | **True** | ≥3-member panel mitigates single-judge bias | `:133` |

A `model_validator` (`config.py:195-220`) enforces cross-field invariants: the required
provider key must be present, and auth cannot be disabled (nor the dev bypass enabled) unless
`environment == "development"`.

### 7.2 The knobs you'll actually touch

| Setting | Default | What it does |
|---------|---------|--------------|
| `primary_parser` | `"auto"` | Parser selection. `auto`/`html`/`text` ship; `mistral`/`docling` raise until built. `:65` |
| `agent_max_tool_calls` | `12` | Tool budget per question (loop guard). `:139` |
| `reranker_enabled` | `True` | Toggle the Cohere cross-encoder rerank stage. `:89` |
| `embedding_provider` | `"openai"` | `openai` (3072-dim) or `voyageai` (finance-tuned, 1024-dim). `:81` |
| `cache_enabled` / `cache_backend` | `True` / `"memory"` | Content-addressed caching; `memory` or `disk`. `:147`, `:152` |
| `environment` | `"development"` | Set to `"production"` to enforce the auth invariants. `:193` |

### 7.3 Key external dependencies (and what happens without them)

| Dependency | Used for | Absent = |
|-----------|----------|----------|
| **Anthropic** (`ANTHROPIC_API_KEY`) | Generation, judging | App refuses to boot (it's the only *required* key) |
| **OpenAI / VoyageAI** | Embeddings (dense search) | Dense search fails → BM25 carries retrieval alone (graceful `degraded`) |
| **Cohere** | Cross-encoder rerank | Rerank stage skipped; RRF order used |
| **Mistral** | OCR parsing | **[DEFERRED]** — not wired; HTML/text parser runs instead |
| **Qdrant** | Vector store | Dense search degrades; ingest+chunk still work (`seed.py` handles this) |
| **Postgres** | (Designed) persistent stores | Unused today; in-memory stores are the default |

Full annotated reference: `.env.example` (repo root) and `quick_guide.md`.

---

## 8. How the pieces stay decoupled (the seam pattern)

Every external or swappable capability sits behind a **protocol** with a config-selected
implementation. This is the repo's defining structural idea:

| Capability | Protocol / seam | Default impl | Config |
|-----------|-----------------|--------------|--------|
| Parsing | `Parser` (`parser.py:46`) | HTML/text | `primary_parser` |
| Reranking | `Reranker` (`reranker.py:19`) | Cohere | `reranker_provider` |
| Web search | `WebSearchProvider` (`tools.py:69`) | Null (no-op) | `web_search_provider` |
| LLM | functions in `core/llm.py` | Anthropic | `llm_provider` |
| Embeddings | functions in `core/llm.py` | OpenAI | `embedding_provider` |
| Caching | `Cache` (`core/cache.py:114`) | In-memory | `cache_backend` |
| Doc / conversation / audit / review stores | protocols in each module | In-memory | (deferred: Postgres) |

Unknown/unimplemented names **fail loudly** rather than silently falling back — a
misconfiguration surfaces at wiring time, not as mysteriously-wrong output later.

---

## 9. CI & the eval gate (how quality is defended)

- The **active** CI workflow lives at the *git root*:
  `.github/workflows/ci.yml` (working directory `document-intelligence/backend`, triggers on
  `master`). It runs ruff + black + mypy + pytest, lints `eval/`, and runs the hermetic eval
  gate. (The copies under `document-intelligence/.github/` and `infra/ci.yml` are
  reference-only.)
- The **eval gate** (`eval/run_eval.py --gate`) deterministically chunks the sample doc so
  wrong-content retrieval genuinely loses recall — no "green theater". Thresholds and rationale:
  [`docs/eval_thresholds.md`](eval_thresholds.md). A verified real run produced overall
  retrieval **recall@k ≈ 0.879, MRR ≈ 0.698** on the hermetic corpus.

---

**Next:** [04 · File-by-File Explorer](04_FILE_BY_FILE_EXPLORER.md) — every file, its job, and
its dependencies.
