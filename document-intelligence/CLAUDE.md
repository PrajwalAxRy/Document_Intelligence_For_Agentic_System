# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An internal analyst tool over Red Herring Prospectuses (RHPs): **(A)** faithful, cited
executive summaries and **(B)** grounded chat (retrieval + web + calculator). Every answer
traces to a page/section/bbox, and **abstention ("I don't know") is a first-class outcome**,
never a fabrication. Design priority is explicit and load-bearing: **quality > latency > cost**.

RHPs are confidential pre-listing material (MNPI) — auth is on by default and every answer
carries a reproducibility manifest.

## Repository shape

The git root is `C:\Projects\Document_Intelligence`; **the project lives in the
`document-intelligence/` subtree** (this directory). Almost all work happens in `backend/`.

- `backend/app/` — the system, layered ingestion → structure → chunking → indexing →
  retrieval → reasoning → api (see Architecture below).
- `eval/` — golden set, hermetic eval harness, and the CI regression gate. **Lives outside
  `backend/`** but is linted/typed with the backend config.
- `frontend/` — React + Vite + TypeScript UI (citation-inspection focused).
- `infra/` — docker-compose (base + prod overlay), Dockerfiles, observability.
- `docs/` — architecture-decision docs; read these before changing the corresponding layer.

## Commands

The venv is at `backend/.venv` (Python 3.14). **Run all backend tooling from `backend/`.**
Two equivalent entrypoints — `uv run <tool>` (per README) or `.venv/Scripts/python.exe -m <tool>`
(the verified-working form on this Windows box):

```bash
cd backend
uv run ruff check .          # lint  (also: black --check ., mypy app)
uv run black --check .
uv run mypy app              # strict mode, excludes tests/
uv run pytest                # full suite (~600 tests), hermetic
uv run pytest tests/test_grounding.py          # single file
uv run pytest -k numeric                        # by keyword
RUN_LIVE=1 uv run pytest -k llm_wrapper          # live tests need real keys + RUN_LIVE=1
```

Frontend (`cd frontend`): `npm run test` (vitest), `npm run lint`, `npm run build`.

**Eval harness & CI gate** (from repo subtree root `document-intelligence/`):

```bash
python eval/run_eval.py --pipeline retrieval          # dummy | retrieval | agent | --full
python eval/run_eval.py --pipeline retrieval --gate   # the CI regression gate; exits non-zero on breach
```

`run_eval.py` re-execs itself under `backend/.venv` automatically, so it works from a bare shell.

## CI

The **active** workflow is at the git root: `.github/workflows/ci.yml` (i.e.
`C:\Projects\Document_Intelligence\.github\workflows\ci.yml`), with
`working-directory: document-intelligence/backend`, triggering on `master`. It runs
ruff + black + mypy + pytest, lints `eval/`, and runs the hermetic eval gate.
The copies at `document-intelligence/.github/workflows/ci.yml` and `infra/ci.yml` are
**reference-only** — GitHub only executes workflows at the repo root. Watch runs with
`gh run watch <id> --exit-status`.

## Non-negotiable invariants

These are enforced by code + tests; breaking one turns the suite red by design. Do not
"fix" a red test by neutering the guard.

- **Grounding gate** (`app/reasoning/grounding.py`): no claim survives unless cited to an
  actually-retrieved span AND entailed by it. Below-threshold support → **abstain**. The
  generator emits one claim per line terminated by `[chunk-id]` markers; uncited lines are dropped.
- **All arithmetic goes through the calculator tool.** The agent never emits free-hand
  numbers into a grounded answer.
- **Web is a distinct source class**, collected separately and attached as `source_class=web`
  citations only *after* document grounding — it can never override a document fact.
- **Numeric fidelity** (`app/reasoning/numeric_text.py`, shared by grounding + summarizer):
  the numeric-attribution gate guards against metric-swap, wrong-year, scale (crore/lakh/Cr),
  count↔% reframes, positional/"respectively" lists, etc. This is the subtlest code in the
  repo — every change needs a both-directions test.
- **Parse QA gate is mandatory** (`app/ingestion/parse_qa.py`): a hard failure (arithmetic
  contradiction / zero coverage) marks the version needs-review and is *not* indexed silently.
- **Config feature-flag defaults are safety-critical** (`app/core/config.py`, asserted in
  `tests/test_config.py`): `hyde_enabled` OFF (fabricates numbers), `web_search_enabled` OFF,
  `auth_enabled` ON (and the dev bypass is refused outside a development environment). A
  `model_validator` enforces cross-field invariants (e.g. required provider key present).
- **Every answer carries a `VersionManifest`** (`app/core/versioning.py`) pinning model/parser/
  prompt/app versions. Bump `PROMPT_VERSION` whenever you materially change any prompt.

## Architecture (the big picture)

Pipeline, in dependency order under `backend/app/`:

- **`ingestion/`** — parse (parser selection via `primary_parser`; live-OCR adapters raise
  loudly until implemented), the mandatory `parse_qa` gate, and versioned storage.
- **`structure/`** — document tree, entities, cross-refs.
- **`chunking/`** — chunker + hierarchical summaries.
- **`indexing/`** — embeddings + Qdrant (dense) and BM25 (sparse); the `pipeline` wires them.
- **`retrieval/`** — `retriever.retrieve()` is the entrypoint: hybrid **dense + BM25 → RRF
  fusion → Cohere rerank → expansion**. BM25 is **co-primary, not a fallback** (it wins on
  exact financial tokens). HyDE is off by default. Everything above the Qdrant boundary is
  pure Python and unit-tested with a mocked client.
- **`reasoning/`** — the answer layer: `agent.py` (tool-calling loop with a hard tool budget
  that forces a graceful final compose on exhaustion), `tools.py` (provenance-bearing search /
  web / `calculate`), `grounding.py`, `numeric.py` / `numeric_text.py`, `summarizer.py` (Part A),
  `review.py` (HITL), and the LLM-as-judge `judge.py` / `judge_calibration.py` (≥3-member panel,
  majority vote, calibrated against human labels — mitigates single-judge self-preference bias).
- **`core/`** — `config.py` (single validated `Settings`, `get_settings()` lru-cached),
  `llm.py` (provider-agnostic `complete` / `tool_call` / `embed`; swap providers via config),
  plus caching, audit, metrics, redaction, tracing, versioning.
- **`api/`** — FastAPI app factory (`app.api.app.create_app`, served as `app.api.main:app`).
  Every external handle (DB, Qdrant, LLM, auth principal) is injected via FastAPI dependencies,
  so the whole HTTP surface is tested with fakes — **no DB / Qdrant / LLM / keys needed**.
  Routers: `documents` (ingest), `summary` (via documents), `chat`, `sessions` (multi-turn +
  SSE stream), `sources` (resolve any citation → provenance), `review` (HITL).

The LLM is reached *only* through `app/core/llm.py`, so tests drive the entire agent/grounding
loop deterministically by monkeypatching `complete` / `tool_call`.

## Testing conventions

- Tests are **hermetic**: `backend/tests/conftest.py` injects dummy API keys at collection
  time (via `setdefault`, so your real keys are left untouched) and clears the settings cache.
  **Never make a unit test depend on real keys** — guard live tests with `RUN_LIVE` + `skipif`.
- API tests authenticate via a dependency override (`override_auth_admin`) rather than
  disabling auth globally; real authn/authz is exercised in `test_security.py`.
- The eval gate is meaningfully hermetic: `eval/corpus.py::build_eval_chunks` deterministically
  chunks the sample doc into 40 chunks / 20 pages so wrong-content retrieval actually loses
  recall/MRR (avoids "green theater"). All eval consumers use that one builder. Thresholds and
  the rationale live in `docs/eval_thresholds.md`.

## What is deferred (needs the user)

Live-OCR parsers (Mistral/Docling — need keys), a real web-search provider, Postgres-backed
stores + migrations and a real auth IdP (in-memory defaults ship today), and live
generation-quality / judge-calibration evals (need live keys + human labels). See
`to_do_user.md` §C/§D.
