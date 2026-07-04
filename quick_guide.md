# Quick Guide — RHP Document Intelligence System

A practical, copy-pasteable operator guide. The project lives in the
`document-intelligence/` subtree of this repo. Backend is Python 3.11 + FastAPI
(managed with `uv`); frontend is Vite + React + TS.

> Conventions in this guide: run backend commands from `document-intelligence/backend`
> and eval/stack commands from `document-intelligence/`. On Windows the venv Python is
> `backend/.venv/Scripts/python.exe`; with `uv` you can use `uv run <cmd>` instead.

---

## 1. Prerequisites & one-time setup

- **Python 3.11+**, **[uv](https://docs.astral.sh/uv/)**, **Node 22 + npm**, **Docker** (for Qdrant/Postgres and the full stack).
- **GitHub CLI** (optional, for CI checks). On this machine it needs its path set first:
  ```bash
  export PATH="$PATH:/c/Program Files/GitHub CLI"
  ```

```bash
# Backend deps
cd document-intelligence/backend
uv sync --extra dev

# Frontend deps
cd ../frontend
npm ci

# Env file (fill in your keys — see the flag table below for what each is for)
cd ..
cp .env.example .env
```

**Minimum keys to boot the API:** `ANTHROPIC_API_KEY` (required by config validation).
Everything else degrades gracefully when absent (dense search, rerank, web, OCR).

**Infra services (Qdrant + Postgres):**
```bash
docker-compose -f infra/docker-compose.yml up -d qdrant postgres
docker info   # confirm Docker is running
```
> Postgres-backed stores (documents/conversations/audit/golden) are provided behind
> swappable interfaces but ship with **in-memory defaults**; there are no Alembic
> migrations to run yet. Qdrant is used by dense/hybrid retrieval and the seed script.

---

## 2. Run everything

### Full stack (Docker)
```bash
cd document-intelligence
docker-compose -f infra/docker-compose.yml up --build
# backend  -> http://localhost:8000  (OpenAPI at /docs, health at /health, metrics at /metrics)
# frontend -> http://localhost:5173
# prod hardening overlay (non-root, resource limits, required secrets):
#   docker-compose -f infra/docker-compose.yml -f infra/docker-compose.prod.yml up --build
```

### Backend only (dev)
```bash
cd document-intelligence/backend
uv run uvicorn app.api.main:app --reload --port 8000
```

### Frontend only (dev)
```bash
cd document-intelligence/frontend
npm run dev          # VITE_API_BASE defaults to http://localhost:8000
```

### Seed a document (ingest → parse → Parse-QA gate → index)
```bash
cd document-intelligence/backend
uv run python scripts/seed.py                    # uses eval/sample_docs/tiger.html
uv run python scripts/seed.py --doc /path/to/file.html
uv run python scripts/seed.py --skip-index       # ingest+parse only (no Qdrant)
# exit 2 = Parse-QA hard failure (a mis-parsed doc is refused indexing, by design)
```

### Exercise the API (auth is ON by default)
```bash
# In development you can bypass auth for manual curling (dev-only; refused in prod):
export ENVIRONMENT=development AUTH_DEV_BYPASS=true
curl -s localhost:8000/health
curl -s localhost:8000/openapi.json | head
# Ingest, summary, chat, source resolution:
curl -s -X POST localhost:8000/documents -F "file=@eval/sample_docs/tiger.html"
curl -s localhost:8000/documents/<doc_id>/summary
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"question":"What is the revenue?","doc_version":"<ver>"}'
curl -s localhost:8000/sources/<ref>
# Multi-turn + streaming (SSE): POST /sessions, then /sessions/{id}/chat[/stream]
```

### Tests & gate (what CI runs)
```bash
cd document-intelligence/backend
uv run ruff check .          # lint
uv run black --check .       # format
uv run mypy app              # types
uv run pytest                # full backend suite (hermetic; no keys needed)

cd ../frontend
npm run lint && npm run build && npm test    # eslint + tsc/vite build + vitest
```

---

## 3. Eval harness & A/B commands

Run from `document-intelligence/`. The harness self-relaunches under the backend venv.
It is **hermetic** (no keys → dense degrades to BM25; agent items abstain).

```bash
python eval/run_eval.py --pipeline dummy
python eval/run_eval.py --pipeline retrieval          # BM25(+dense) → RRF → rerank
python eval/run_eval.py --pipeline retrieval --rerank on|off
python eval/run_eval.py --pipeline agent              # full agent (live LLM if key set)
python eval/run_eval.py --full                        # all pipelines, per-slice metrics
python eval/run_eval.py --scorer deterministic|ragas  # metric backend (ragas optional extra)

# Regression GATE (retrieval + per-item generation numeric fidelity); exits non-zero on breach.
# A dummy key satisfies config validation; the gate itself is hermetic (BM25-only).
ANTHROPIC_API_KEY=test-ci-key python eval/run_eval.py --pipeline retrieval --gate
python eval/run_eval.py --update-baseline             # re-capture eval/baselines/retrieval_baseline.json

# Parser & embedding bake-offs (need live keys / labeled pages)
python eval/parser_bakeoff.py --docs eval/sample_docs
python eval/embedding_bakeoff.py
```

Thresholds & baselines: `docs/eval_thresholds.md`, `eval/gate.py` (`RETRIEVAL_FLOORS`,
`GENERATION_FLOORS`), `eval/baselines/retrieval_baseline.json`. Golden set:
`eval/golden/seed_v0.2.json`. Judge calibration: `docs/judge_calibration.md`.

---

## 4. Every feature flag

All live on `Settings` in **`document-intelligence/backend/app/core/config.py`** and are
overridable via env var / `.env` (UPPER_SNAKE of the field name). Defaults below are the
shipped values.

| Flag (env var) | Default | What it does / how to change |
|---|---|---|
| `HYDE_ENABLED` | **`false`** | HyDE query expansion. **Keep OFF** — it fabricates numbers on financial docs. Enforced at the retrieval boundary (`assert_hyde_off` raises `HydeEnabledError`); asserted off by `test_config.py`. Turn on only behind an eval that proves lift. |
| `RERANKER_ENABLED` | `true` | Cross-encoder rerank stage after RRF. A/B via `--rerank on|off` in the eval harness, or set `RERANKER_ENABLED=false`. |
| `RERANKER_PROVIDER` | `cohere` | Reranker implementation (swappable seam). Unknown name → loud error. Needs `COHERE_API_KEY`. |
| `LLM_PROVIDER` | `anthropic` | LLM backend: `anthropic` \| `openai`. Requires the matching key or startup fails. |
| `ANTHROPIC_MODEL_STRONG` / `ANTHROPIC_MODEL_ROUTINE` | `claude-opus-4-8` / `claude-sonnet-4-6` | Strong (hard reasoning/judge) vs routine models. |
| `EMBEDDING_PROVIDER` | `openai` | Embeddings: `openai` (`text-embedding-3-large`) \| `voyageai` (`voyage-finance-2`). Final pick via `embedding_bakeoff.py`. Cache is provider-aware (no cross-provider poisoning). |
| `PRIMARY_PARSER` | `auto` | Parser selection in the real ingest path. `auto` = HTML/text content-detection (what ships). `html`/`text` force it. `mistral`/`docling` are recognized but raise `ParserNotImplementedError` (live-OCR adapters not built yet). Default flips to `mistral` once OCR lands. |
| `FALLBACK_PARSER` | `docling` | Documented fallback parser (adapter not built yet). |
| `PARSE_QA_BLOCK_ON_FAIL` | `true` | Parse-QA gate policy. On hard failure (arithmetic contradiction / zero coverage) the version is marked `needs_review` and **not indexed**. Set `false` only to observe the gate without blocking (e.g. bake-off). |
| `PARSE_QA_CONFIDENCE_FLOOR` | `0.5` | Blocks/pages below this parse confidence are flagged for human review. |
| `WEB_SEARCH_ENABLED` | **`false`** | Agent web-search tool. Web facts are a **distinct cited source class** that never override document facts. Off by default (no key needed). |
| `WEB_SEARCH_PROVIDER` | `null` | Web provider (swappable). `null` returns no results. When `WEB_SEARCH_ENABLED=true` an unknown provider raises (fail-fast) — you must wire a real adapter. |
| `JUDGE_PANEL_ENABLED` | `true` | LLM-as-judge **panel** (≥3 members) for high-stakes/offline scoring. Off → callers use the single inline judge / deterministic scorer. |
| `JUDGE_PANEL_MODELS` | opus:strict, opus:balanced@0.3, sonnet:strict | Panel composition (`model[:variant][@temp]`). Config-driven & swappable. |
| `JUDGE_INLINE_MODEL` | `claude-sonnet-4-6:balanced` | Cheap inline single-judge model. |
| `AGENT_MAX_TOOL_CALLS` | `12` | Loop guard: hard cap on tool calls per question. On exceed, the agent answers from gathered evidence or abstains — never loops forever. |
| `CACHE_ENABLED` | `true` | Content-addressed caches (parses/embeddings/summaries/retrievals). Off → always recompute (reference path for correctness A/B). |
| `CACHE_BACKEND` | `memory` | `memory` (in-process) or `disk` (content-addressed files under `CACHE_DIR`, survive restarts). |
| `CACHE_DIR` | `.cache/rhp` | Disk-cache directory (ignored for `memory`). |
| `AUTH_ENABLED` | `true` | AuthN/AuthZ on API+UI. **Refused off outside `ENVIRONMENT=development`** (RHPs are confidential) — startup fails if you try. |
| `AUTH_DEV_BYPASS` | `false` | Local-only escape hatch: no-credential requests resolve to a dev admin. Refused unless `ENVIRONMENT=development`. Never set in shared/prod. |
| `METRICS_REQUIRE_AUTH` | `false` | Whether `/metrics` needs a bearer token. Metrics are aggregate-only (no PII); default open for in-cluster Prometheus (firewall at the network layer) — flip on to require auth. |
| `REVIEWER_ROLE` | `reviewer` | Role required to act on the HITL review queue (deny-by-default; admins always allowed). |
| `REVIEWED_GOLDEN_PATH` | `eval/golden/reviewed_appends.json` | Where reviewer-approved edits are appended as new golden labels (kept separate from the signed-off seed set). |
| `ENVIRONMENT` | `development` | `development` \| `production`. Gates the auth escape hatches above. |
| `LOG_LEVEL` | `INFO` | Structured (JSON) log level. |

Keys (no default; required only for the feature that uses them): `ANTHROPIC_API_KEY`
(required to boot), `OPENAI_API_KEY` (embeddings / openai LLM), `COHERE_API_KEY` (rerank),
`MISTRAL_API_KEY` (OCR, once implemented), `VOYAGEAI_API_KEY` (finance embeddings),
`QDRANT_API_KEY` (hosted Qdrant), `POSTGRES_DSN`.

---

## 5. Observability

- `GET /metrics` → Prometheus text (citation-coverage, abstention, flagged-numeric,
  retrieval-degraded, latency, request/error counts).
- Dashboards & alerts: `infra/observability/` (Grafana dashboard JSON, `prometheus.yml`,
  `alerts.yml`). Bring them up with the compose `observability` profile:
  ```bash
  docker-compose -f infra/docker-compose.yml --profile observability up -d
  ```
- Every chat request emits one structured, **redacted** trace line (ids/counts/provenance
  only — never secrets or document text).

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| App won't boot: *"ANTHROPIC_API_KEY is required"* | Set `ANTHROPIC_API_KEY` in `.env` (required even for non-LLM flows because config validates it). |
| Startup error: *"auth_enabled=False … refuses to run"* / *"auth_dev_bypass … outside development"* | You set `AUTH_ENABLED=false` or `AUTH_DEV_BYPASS=true` with `ENVIRONMENT` ≠ `development`. Either set `ENVIRONMENT=development` (local) or provide real auth. |
| `/chat` abstains ("I don't know") on answerable questions | Retrieval is likely degraded — check `retrieval_degraded` in the trace / `rhp_retrieval_degraded_total` metric. Ensure Qdrant is up and the doc was seeded; without `OPENAI_API_KEY` dense search is off and only BM25 runs. |
| Ingest exits with code 2 / "Parse-QA blocked" | The Parse-QA gate found an arithmetic contradiction or zero coverage; the doc is refused indexing by design. Inspect the attached `ParseQAReport`; set `PARSE_QA_BLOCK_ON_FAIL=false` only to observe (not for production). |
| `ParserNotImplementedError: mistral`/`docling` | Live-OCR adapters aren't built. Use `PRIMARY_PARSER=auto` (or `html`/`text`). |
| Eval `--gate` exits non-zero | A retrieval or per-item generation-fidelity floor was breached — a real regression. See the printed per-slice/per-item table; compare to `eval/baselines/` and `docs/eval_thresholds.md`. |
| `pytest`/`ruff`/`mypy` differ from CI | CI runs from `document-intelligence/backend` (ruff/black `.`, `mypy app`, `pytest`) + `ruff/black` over `eval/` and the frontend job. Run the exact commands in §2. |
| Docker `up` can't reach services | `docker info` to confirm the daemon; Qdrant health on `:6333/readyz`, Postgres `pg_isready`. |
| Web search returns nothing | Expected: `WEB_SEARCH_ENABLED=false` / `WEB_SEARCH_PROVIDER=null` by default. Wire a real provider adapter and set both to enable. |
