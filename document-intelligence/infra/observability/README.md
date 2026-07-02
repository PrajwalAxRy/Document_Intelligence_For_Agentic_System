# Observability (Milestone 7.1)

Runtime observability for the RHP Document Intelligence backend: structured
per-request traces, a scrapeable `/metrics` endpoint, Grafana dashboards, and
Prometheus alert rules.

## What emits what

- **Traces.** Every chat request runs inside `app.core.tracing.request_trace`,
  which emits one structured JSON log line (`event=request_trace`) via structlog
  with: `request_id`, `latency_ms`, retrieval hits (chunk ids), tool calls (name +
  provenance summary), token usage (when available), citation count + coverage,
  `abstained`, `flagged_numeric_count`, `budget_exceeded`. Ship these lines to your
  log aggregator (Loki/CloudWatch/etc.). They contain only ids, counts, and
  provenance references — no secrets, no raw document text, no PII.
- **Metrics.** The same signals are folded into a process-wide registry
  (`app.core.metrics`) and exposed at `GET /metrics` in Prometheus text-exposition
  format (hand-rolled — no client library, keeps CI hermetic). Key families:
  - `rhp_citation_coverage_rate` (gauge) — the citation-coverage rate
  - `rhp_abstention_rate` (gauge) — the abstention rate
  - `rhp_flagged_numeric_rate` (gauge) — the flagged-numeric rate
  - `rhp_requests_total`, `rhp_request_errors_total` (counters)
  - `rhp_request_latency_ms` (histogram)
  - `rhp_citation_coverage` summary (`_sum` / `_count`)

## Files

| File | Purpose |
|---|---|
| `prometheus.yml` | Scrape config targeting the backend `/metrics`; loads `alerts.yml`. |
| `alerts.yml` | Alerting rules. `LowCitationCoverage` is the DoD alert (fires when the coverage rate drops below 0.95). |
| `grafana-dashboard.json` | Dashboard: the three quality-rate stat panels + latency + request/error rate. Import via **Dashboards → Import**. |

## Wiring it up

### Docker (recommended)

The `observability` compose profile brings up Prometheus + Grafana next to the
backend:

```bash
cd infra
docker-compose --profile observability up
```

- Prometheus: http://localhost:9090 (scrapes `backend:8000/metrics`)
- Grafana: http://localhost:3000 (add a Prometheus datasource at
  `http://prometheus:9090`, then import `grafana-dashboard.json`)

### Local backend (Prometheus in Docker)

If the backend runs on the host, point the scrape target in `prometheus.yml` at
`host.docker.internal:8000` and run only Prometheus/Grafana.

## Alerting

`LowCitationCoverage` fires when `rhp_citation_coverage_rate < 0.95` for 5m. The
threshold is mirrored in `app.core.alerting.CITATION_COVERAGE_ALERT_THRESHOLD`
(unit-tested in `test_observability`) so the config and the code agree. Attach an
Alertmanager under `alerting.alertmanagers` in `prometheus.yml` to route pages.

## Verifying quickly

```bash
# Generate some traffic (chat requests), then:
curl -s localhost:8000/metrics | grep rhp_citation_coverage_rate
```
