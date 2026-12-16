# Operational Runbook (Milestone 7.5)

> 📚 **New here?** This is a deep-reference doc for operators. For a first
> orientation to the system, start with the [documentation index](00_README.md) and
> the beginner suite (docs 01–06), especially
> [03 · Architecture & Data Flow](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md).

Operational procedures for the **RHP Document Intelligence System**: first deploy
from scratch, rollback, re-index, incident response, backup/restore, and reading
the observability dashboards. Every command references exact paths in this repo.

This system handles **confidential, pre-listing RHPs (MNPI)** — auth is on by
default and every answer carries a reproducibility manifest (see
`backend/app/core/versioning.py`). Treat secrets and datastores accordingly.

---

## Target environment

- **Runtime:** a single Docker host (or Compose-compatible runtime — Podman /
  Docker Swarm). Kubernetes is supported by reusing the same images, env, and
  health probes; treat the compose files as the reference topology.
- **Reverse proxy / TLS:** terminate TLS in a proxy in front of the published
  ports (backend `8000`, frontend `80`). The app speaks plain HTTP behind it.
- **Compose files:**
  - `infra/docker-compose.yml` — the base/dev stack (works with a plain
    `docker compose up`). Publishes Postgres/Qdrant to the host for local
    inspection.
  - `infra/docker-compose.prod.yml` — a hardening **overlay** applied on top of
    the base (restart policies, resource limits, `no-new-privileges`, read-only
    backend rootfs, required secrets). Never run it alone.
- **Images:**
  - Backend: `backend/Dockerfile` — Python 3.11-slim, `uv`, runtime deps only
    (no dev/test group), runs as non-root `appuser` (uid 10001), `/health`
    HEALTHCHECK.
  - Frontend: `frontend/Dockerfile` — Vite build → nginx serve, `/` HEALTHCHECK.

---

## 1. First deploy from scratch

### 1.1 Prerequisites

- Docker Engine + Compose v2 (`docker compose version`).
- Git checkout of this repo.
- API keys (see §1.2). At minimum `ANTHROPIC_API_KEY` — the backend **refuses to
  boot** without it when `LLM_PROVIDER=anthropic` (enforced by the config
  validator in `backend/app/core/config.py`).

### 1.2 Environment & secrets

Secrets are **never** committed or baked into images. They are injected via an
env file consumed by compose. Create `infra/.env.prod` (git-ignored) from your
secret store:

```bash
cat > infra/.env.prod <<'EOF'
# LLM (required)
ANTHROPIC_API_KEY=sk-ant-...
# Optional providers (leave empty to disable that capability)
OPENAI_API_KEY=
COHERE_API_KEY=
MISTRAL_API_KEY=
VOYAGEAI_API_KEY=
# Datastore + dashboard secrets (required by the prod overlay)
POSTGRES_PASSWORD=<strong-random>
GRAFANA_ADMIN_PASSWORD=<strong-random>
# Frontend build-time backend URL (browser-reachable, behind your proxy)
VITE_API_BASE=https://api.your-domain.example
EOF
chmod 600 infra/.env.prod
```

Every variable is documented in `backend/.env.example`. The full list of what
data leaves the system per external API is in `docs/data_handling.md`.

### 1.3 Bring the stack up

```bash
cd infra
# Prod = base + overlay + secrets env file. Add the observability profile to
# also start Prometheus + Grafana.
docker compose \
  -f docker-compose.yml -f docker-compose.prod.yml \
  --env-file .env.prod \
  --profile observability \
  up -d --build
```

Validate the merged config before deploying (no containers started):

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml \
  --env-file .env.prod config
```

### 1.4 Seed the sample document (ingest → parse → chunk → index)

```bash
# Inside the backend container (uses the bundled sample RHP by default):
docker compose -f docker-compose.yml -f docker-compose.prod.yml \
  exec backend python scripts/seed.py
# Or seed a specific document:
docker compose ... exec backend python scripts/seed.py --doc /path/to/rhp.html
```

The seed script is **idempotent** (content-addressed ingest; indexing skips a
`doc_version` already present in Qdrant), so re-running is a cheap no-op. Exit `0`
= seeded (or index intentionally skipped/unavailable but ingest+chunk succeeded);
exit `2` = hard failure (document unreadable / parse error).

### 1.5 Health checks

```bash
# Container health (all should read "healthy"):
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps

# App liveness (no DB/Qdrant/LLM dependency):
curl -sf http://localhost:8000/health          # => {"status":"ok"}
# Qdrant readiness:
curl -sf http://localhost:6333/readyz          # (host port only in dev)
# Metrics scrape target (aggregate rates/counts only, no content/PII):
curl -sf http://localhost:8000/metrics | head
# Frontend:
curl -sf http://localhost:5173/ >/dev/null && echo frontend-ok
```

### 1.6 Post-deploy smoke test

Run the hermetic end-to-end smoke test to confirm the ingest → summary → chat →
citation-resolution path is intact (it mocks only the LLM boundary):

```bash
docker compose ... exec backend pytest -k e2e_smoke -q
```

---

## 2. Reproducibility & version pinning

Every answer carries a **version manifest** (`ChatResponse.versions`,
`AgentAnswer.version_manifest`, and the M7.1 request trace) capturing the pinned
model ids (Anthropic strong/routine, embedding, rerank, OCR), parser selection,
prompt version, and app version. Source of truth: `backend/app/core/versioning.py`.

- **To pin a new release:** bump `version` in `backend/pyproject.toml`, and — if
  any prompt in `backend/app/reasoning/*` changed materially — bump
  `PROMPT_VERSION` in `versioning.py`. Model/parser ids are config-driven
  (`config.py` / env), so a swap is reflected in the manifest with no code change.
- **To audit an answer:** read its `versions` block; it deterministically
  identifies the exact model/parser/prompt/app configuration that produced it.
  `git_revision` is best-effort metadata and excluded from the manifest's identity.

---

## 3. Rollback

Rollback is an image + config revert. Images are immutable and tagged by the git
release; datastore volumes are preserved.

```bash
# 1. Check out the previous known-good release.
git checkout <previous-release-tag>

# 2. Rebuild and restart the app tier only (leave datastores running so their
#    volumes are untouched).
cd infra
docker compose -f docker-compose.yml -f docker-compose.prod.yml \
  --env-file .env.prod up -d --build backend frontend

# 3. Re-verify.
curl -sf http://localhost:8000/health
docker compose ... exec backend pytest -k e2e_smoke -q
```

If a rollback also requires a **schema** rollback, restore Postgres from the
pre-deploy backup (§5) — application rollbacks do not migrate data down.

Confirm which release served a given answer via its `versions.app_version` /
`versions.git_revision` before rolling back.

---

## 4. Re-index (new doc version / cache invalidation)

Indexing and retrieval caches are keyed by `doc_version` (content-addressed), so
a changed document is a **new version** and never collides with the old one.

```bash
# Ingest + index a new/updated document. A changed file yields a NEW doc_version;
# an unchanged file is an idempotent no-op.
docker compose ... exec backend python scripts/seed.py --doc /path/to/rhp.html

# Ingest/chunk only, skipping the vector index (e.g. offline tools):
docker compose ... exec backend python scripts/seed.py --skip-index
```

**Cache invalidation** is automatic: the artifact/retrieval caches
(`backend/app/core/cache.py`, M7.2) invalidate on a `doc_version` change, so a new
version never serves stale parses/embeddings/retrievals. To force a cold cache
(disk backend), stop the backend and clear its cache dir (defaults under `/tmp`
in the read-only prod container — recreated on restart):

```bash
docker compose ... restart backend
```

To re-index the SAME version from scratch (e.g. after an embedding-model change),
drop that version's points in Qdrant, then re-run the seed:

```bash
curl -X POST "http://localhost:6333/collections/rhp_chunks/points/delete" \
  -H 'content-type: application/json' \
  -d '{"filter":{"must":[{"key":"doc_version","match":{"value":"<doc_version>"}}]}}'
docker compose ... exec backend python scripts/seed.py --doc /path/to/rhp.html
```

---

## 5. Backup & restore

### 5.1 Postgres (documents, versions, chunks, provenance, entities, sessions, audit)

```bash
# Backup (timestamped, off the running container):
docker compose ... exec -T postgres \
  pg_dump -U postgres document_intelligence \
  > backups/pg_$(date +%Y%m%dT%H%M%S).sql

# Restore into a fresh DB:
docker compose ... exec -T postgres \
  psql -U postgres -d document_intelligence < backups/pg_<timestamp>.sql
```

Take a Postgres backup **before every deploy** so a rollback can restore state.

### 5.2 Qdrant (vector + sparse index)

Qdrant persists to the `qdrant_data` volume. Prefer a snapshot:

```bash
# Create a snapshot of the collection:
curl -X POST "http://localhost:6333/collections/rhp_chunks/snapshots"
# Snapshots live under the qdrant_data volume; copy them off-box for retention.
docker cp $(docker compose ... ps -q qdrant):/qdrant/snapshots ./backups/qdrant/
```

Qdrant is **reconstructable** from Postgres + the source documents by re-running
`scripts/seed.py`, so its snapshot is a fast-restore convenience, not the source
of truth. Postgres is authoritative.

### 5.3 Volume-level backup (both stores, cold)

```bash
docker compose ... stop backend frontend        # quiesce writers
docker run --rm -v infra_pg_data:/data -v "$PWD/backups:/b" alpine \
  tar czf /b/pg_data.tgz -C /data .
docker run --rm -v infra_qdrant_data:/data -v "$PWD/backups:/b" alpine \
  tar czf /b/qdrant_data.tgz -C /data .
docker compose ... start backend frontend
```

---

## 6. Incident response

General triage: `docker compose ... ps` (health), then
`docker compose ... logs -f backend` (structured JSON logs — the per-request
`request_trace` line carries request id, tool calls, citation coverage,
abstention, flagged-numeric, latency, and the `prompt_version` / `app_version`).

| Symptom | Likely cause | Fix |
|---|---|---|
| Backend container never becomes healthy; logs show a config `ValueError` | Required key missing (e.g. `ANTHROPIC_API_KEY`) or `AUTH_DEV_BYPASS=true` outside development | Set the key in `infra/.env.prod`; ensure `AUTH_DEV_BYPASS` is unset/false in prod. Re-`up -d`. |
| All API calls return `401` | Auth is on (by design); no/invalid bearer token | Mint/supply a valid token; auth cannot be silently disabled. See `backend/app/api/security.py`. |
| `403` on a document a user should see | Deny-by-default scope; principal lacks the `doc_id` grant | Grant the doc scope to the principal. Every allow/deny is in the audit log (`backend/app/core/audit.py`). |
| `/chat` returns `404 version_not_found` | Document not ingested/indexed for that version | Run `scripts/seed.py` for the document; confirm the `doc_version`. |
| Answers abstain far more than usual | Retrieval/parse regression; Qdrant down or empty | Check `/metrics` `rhp_abstention_rate`; verify Qdrant `readyz` and point count; re-seed. |
| `LowCitationCoverage` alert firing | Grounding layer emitting/allowing uncited claims | Page: inspect recent traces for `citation_coverage < 1.0`; review the grounding layer. Auditability regression — treat as critical. |
| `HighFlaggedNumericRate` alert | Unit/scale/table-extraction issues | Review flagged calls in traces; check parser QA and unit guards. |
| Backend healthy but `/chat` errors 5xx | Downstream (LLM/Qdrant/Postgres) unreachable | Check `logs backend` for the error type; verify dependency health; restart the affected service. |
| Qdrant unhealthy / OOM | Memory pressure | Check container limits in the prod overlay; increase `qdrant` memory limit; restart. |

Abstention ("I don't know") is a **valid, first-class output** — a moderate
abstention rate is healthy, not an incident.

---

## 7. Observability (dashboards & alerts)

Bring up with the `observability` profile (§1.3). Prometheus scrapes the
backend's `/metrics`; Grafana visualizes it.

- **Prometheus:** `http://localhost:9090` — config `infra/observability/prometheus.yml`,
  alert rules `infra/observability/alerts.yml`.
- **Grafana:** `http://localhost:3000` (admin password from
  `GRAFANA_ADMIN_PASSWORD`) — dashboard `infra/observability/grafana-dashboard.json`.

Key metrics (all aggregate — no document content or PII):

| Metric | Meaning | Watch for |
|---|---|---|
| `rhp_citation_coverage_rate` | Mean share of grounded claims that are cited | Should sit ~1.0; `< 0.95` pages (`LowCitationCoverage`). |
| `rhp_abstention_rate` | Share of requests that abstained | Spikes → retrieval/parse regression (`HighAbstentionRate` > 0.5). |
| `rhp_flagged_numeric_rate` | Share of requests hitting a numeric guard | `> 0.25` → unit/scale/table issues. |
| `rhp_requests_total` / `rhp_request_errors_total` | Throughput / errors | Error ratio `> 5%` pages (`BackendErrorsElevated`). |
| request latency | End-to-end per-request latency | Investigate sustained rises. |

Alert thresholds are kept in sync with `backend/app/core/alerting.py`
(`CITATION_COVERAGE_ALERT_THRESHOLD`) and asserted by the observability tests.

---

## 8. Routine operations quick-reference

```bash
# Tail structured logs (one request_trace line per API request):
docker compose ... logs -f backend

# Restart just the app tier (datastore volumes untouched):
docker compose ... up -d --build backend frontend

# Full stop (volumes preserved):
docker compose ... down
# Full teardown INCLUDING data volumes (destructive — data loss):
docker compose ... down -v

# Regression / smoke gates:
docker compose ... exec backend pytest -k e2e_smoke -q
docker compose ... exec backend pytest -q
```
