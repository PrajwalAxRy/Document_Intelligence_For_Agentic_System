# User Action Items

Things you need to do before the next phase can start. Check off each item when done.

---

## Phase 1 status note (Parsing & Ingestion)

- **Parse QA gate (Milestone 1.4) — DONE and live.** The mandatory gate now runs
  automatically on every ingest (after parsing, before indexing): table arithmetic
  reconciliation, coverage checks, and confidence-floor enforcement. A
  `ParseQAReport` and a `needs_review` flag are attached to each stored document;
  a hard failure (arithmetic contradiction / zero coverage) marks the version
  needs-review instead of silently indexing it (default `parse_qa_block_on_fail=True`).
  It validates the current **offline HTML/text parse**.
- **Still deferred (blocked on API keys):** the live-OCR parsers
  (Mistral primary / Docling fallback, M1.2) and the parser bake-off + selection
  (M1.3). Until those land, `Settings.primary_parser="mistral"` is not runnable
  offline — the offline path auto-detects HTML/text, and explicitly selecting an
  unimplemented live parser raises a clear error rather than silently mis-parsing.
  The gate's primary-vs-fallback parser-diff cross-check is deferred with them.

---

## Before Phase 1 (Parsing & Ingestion)

- [ ] **Review and sign off the golden set**
  Open `eval/golden/seed_v0.1.json` and scan the 17 labeled items.
  Check that questions, expected answers, and source spans look correct.
  Tell Claude to fix anything that looks wrong, then confirm sign-off.

- [ ] **Create your `.env` file**
  ```bash
  cp .env.example .env
  # fill in your API keys
  ```
  Minimum keys needed for Phase 1:

  | Key | Used for |
  |---|---|
  | `ANTHROPIC_API_KEY` | App startup (required) |
  | `MISTRAL_API_KEY` | Milestone 1.2 — primary OCR parser |
  | `POSTGRES_DSN` | Milestone 1.1 — document/version storage |

- [ ] **Verify CI is green**
  Visit https://github.com/PrajwalAxRy/document-intelligence/actions
  Confirm the last pushed commit shows a green check.

- [ ] **Ensure Docker is running**
  Required for Postgres (Milestone 1.1) and Qdrant (Phase 3).
  ```bash
  docker info
  ```

---

## Before Phase 3 (Indexing & Retrieval)

- [ ] **Add new API keys to `.env`**

  | Key | Used for |
  |---|---|
  | `OPENAI_API_KEY` | Embeddings — `text-embedding-3-large` |
  | `COHERE_API_KEY` | Reranker — Cohere Rerank 3.5 |

- [ ] **Confirm Docker is running**
  Phase 3 spins up Qdrant + Postgres via docker-compose.
  ```bash
  docker info
  ```

- [ ] **Sign off the golden set (if not done before Phase 1)**
  The eval runner starts scoring real retrieval results in Phase 3.
  Open `eval/golden/seed_v0.1.json`, review all 17 items, and confirm sign-off.
  This gate must pass before retrieval metrics mean anything.

- [ ] **Verify CI is still green after Phase 2**
  Visit https://github.com/PrajwalAxRy/document-intelligence/actions
  Confirm the latest commit (Phase 2) shows a green check.

---

## Before Phase 4 (Reasoning Layers)

**No hard blockers** — Phase 4 can start immediately. The items below are deferred Phase 3 tasks you can complete in parallel.

- [ ] **Run the embedding bake-off** *(deferred from Phase 3 — does not block Phase 4)*
  ```bash
  python eval/embedding_bakeoff.py --docs eval/sample_docs
  ```
  Requires `OPENAI_API_KEY` (and optionally `VOYAGEAI_API_KEY` for the challenger).
  Fill in the results table in `docs/embedding_selection.md` and commit.

- [ ] **Verify CI is green after Phase 3**
  Visit https://github.com/PrajwalAxRy/document-intelligence/actions
  Confirm the Phase 3 commits show a green check.

- [ ] **`ANTHROPIC_API_KEY` is set in `.env`** *(required — already done since Phase 0)*
  Phase 4 makes live LLM calls for numeric extraction, grounding, and summarization.

- [ ] **Docker / Qdrant are not required for Phase 4 unit tests**
  The agent milestone (M4.4) does live retrieval, but the first three milestones
  (numeric fidelity, grounding, summarization) are pure reasoning logic and mock
  all infrastructure. Start them without Docker running.

- [ ] **`COHERE_API_KEY`** *(only needed for live reranker integration tests — not Phase 4)*

---

## Recurring (before each phase)

- [ ] Add any new API keys to `.env` as new providers are integrated (Cohere for Phase 3, etc.)
- [ ] Review new golden-set items added by Claude before sign-off
