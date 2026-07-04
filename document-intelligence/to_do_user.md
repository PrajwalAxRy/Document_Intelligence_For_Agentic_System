# User Action Items

Things you need to do. Check off each item when done.

---

## ✅ Phases 4–7 are COMPLETE — here is what needs ACTION FROM YOU

All milestones 4.1 → 7.5 are implemented, committed, and CI-green (backend + frontend
jobs + a hermetic eval regression gate). The system is fully runnable **hermetically**
(no keys → graceful degradation). To run it for real and sign it off for production, do
the following. See `quick_guide.md` (repo root) for exact run commands and the full
feature-flag table.

### A. API keys / accounts / env vars to provide (`document-intelligence/.env`)

Copy `document-intelligence/.env.example` → `.env` and fill in. Only `ANTHROPIC_API_KEY`
is required to boot; the rest unlock specific features (absent = that feature degrades).

- [ ] **`ANTHROPIC_API_KEY`** — *required.* App boot + numeric/grounding/summarizer LLM calls, agent, judge panel.
- [ ] **`OPENAI_API_KEY`** — dense embeddings (`text-embedding-3-large`) and/or `LLM_PROVIDER=openai`. Without it, retrieval runs **BM25-only** (dense degrades silently but is flagged `retrieval_degraded`).
- [ ] **`COHERE_API_KEY`** — cross-encoder reranker (Cohere Rerank 3.5). Without it, `RERANKER_ENABLED` is effectively a no-op.
- [ ] **`VOYAGEAI_API_KEY`** — *optional.* Only if you run the finance-tuned embedding challenger (`EMBEDDING_PROVIDER=voyageai`) or the embedding bake-off.
- [ ] **`MISTRAL_API_KEY`** — for the live-OCR parser **once its adapter is built** (deferred; see §D). Not needed for the offline HTML/text parser that ships today.
- [ ] **Web-search provider** — *no key today.* Web search is a **distinct, non-overriding source class**; it ships with a `null` provider (`WEB_SEARCH_ENABLED=false`, `WEB_SEARCH_PROVIDER=null`). To enable it you must (1) add a real provider adapter (there is a `WebSearchProvider` seam in `backend/app/reasoning/tools.py`), (2) supply that provider's key, (3) set `WEB_SEARCH_ENABLED=true` + `WEB_SEARCH_PROVIDER=<name>`. Until an adapter exists, enabling it fails fast by design. **This is a piece I could not complete for you — it needs your choice of provider + account.**
- [ ] **`POSTGRES_DSN`** / **`QDRANT_API_KEY`** — only if you point at a real Postgres / hosted Qdrant (see §B).
- [ ] **Set `ENVIRONMENT=production`** for any non-local deployment (this makes `AUTH_ENABLED=false` and `AUTH_DEV_BYPASS=true` fail at startup — a safety guard for the confidential corpus).

### B. Infrastructure to stand up

- [ ] **Docker running** (`docker info`). Full stack: `docker-compose -f infra/docker-compose.yml up --build` (backend :8000, frontend :5173, Qdrant :6333, Postgres :5432). Prod hardening overlay: add `-f infra/docker-compose.prod.yml`.
- [ ] **Qdrant** — required for dense/hybrid retrieval and the `scripts/seed.py` index step. Health: `:6333/readyz`.
- [ ] **Postgres** — running via compose. **Note:** the document/conversation/audit/review/golden stores currently ship with **in-memory defaults** behind swappable interfaces; there are **no Alembic migrations yet**. Persisting across restarts requires implementing the Postgres-backed store adapters (documented swap points). **This is deferred infra I could not complete without your DB + a decision to build it.**
- [ ] **Observability (optional)** — `docker-compose -f infra/docker-compose.yml --profile observability up -d` brings up Prometheus + Grafana; dashboards/alerts in `infra/observability/`. Set `GRAFANA_ADMIN_PASSWORD` (and `POSTGRES_PASSWORD`) for the prod overlay.
- [ ] **Auth provider (production)** — AuthN ships as bearer-token with an **in-memory principal provider** (seeded dev users) behind a `PrincipalProvider` seam. For production, wire your real IdP/JWT and per-document scopes. **Deferred — needs your IdP.**

### C. Manual sign-offs you must perform (I cannot do these for you)

- [ ] **Sign off the golden set.** Review `eval/golden/seed_v0.2.json` (36 items grounded in `eval/sample_docs/tiger.txt`). Note: `tiger` is a tech blog used as scaffolding, **not a real RHP**, and the set is far below Draft2's ~246-items/slice target — grow + relabel against a real RHP before trusting slice-average generation metrics. The per-item numeric-fidelity gate does not depend on set size.
- [ ] **Run the embedding bake-off & record the decision.** `python eval/embedding_bakeoff.py` (needs `OPENAI_API_KEY`, optionally `VOYAGEAI_API_KEY`); fill in `docs/embedding_selection.md`.
- [ ] **Analyst faithfulness review (Part A summaries).** Generate an executive summary on a real doc and spot-review claims/citations. (M4.3/M5 deliverable; needs a human analyst.)
- [ ] **Judge-panel human calibration.** `docs/judge_calibration.md` + `eval/judge/held_out.json` currently report numbers computed from **frozen fixture outputs** (agreement 0.80 / κ 0.60), not live Claude. Run the panel against a **human-labeled** held-out set and confirm alignment ≥ the documented 0.80 threshold before relying on it for high-stakes scoring.
- [ ] **Red-team review.** Read `docs/redteam.md`; the automated suite passes, but review the threat catalog against your deployment and add cases as needed.
- [ ] **Deploy + runbook dry-run.** Follow `docs/runbook.md` end-to-end (deploy from scratch, rollback, re-index, incident response) on your target environment and confirm each step; run `pytest -k e2e_smoke` post-deploy.
- [ ] **Live generation-quality eval is NOT enforced in CI** (by design — needs a live key). Run `python eval/run_eval.py --pipeline agent` with real keys periodically and review per-slice faithfulness/citation numbers; wire it into a nightly job if you want it gated.

### D. Things I could not complete, and why

- **Live-OCR parsers (Mistral primary / Docling fallback) + parser bake-off (M1.2/1.3)** — blocked on `MISTRAL_API_KEY` and a labeled RHP page set. The offline HTML/text parser ships and passes the Parse-QA gate; `PRIMARY_PARSER=mistral` raises `ParserNotImplementedError` until the adapter is built. Default flips to `mistral` when it lands.
- **Real web-search provider** — needs your provider choice + account (see §A).
- **Postgres-backed stores + migrations, and a real auth IdP** — need your DB/IdP and a build decision (see §B). In-memory defaults keep everything hermetic and testable today.
- **Docker `up` was not run in my environment** (no daemon here) — compose config validates; you must run it on a machine with Docker.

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
