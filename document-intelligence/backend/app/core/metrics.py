"""Process-wide metrics registry + Prometheus text exposition (Milestone 7.1).

The plan names three quality rates that must be observable on a dashboard:
**citation-coverage rate**, **abstention rate**, and **flagged-numeric rate** —
plus request throughput, error count, and latency. This module implements a
small, dependency-light in-memory registry for those signals and a hand-rolled
Prometheus text-exposition formatter (``# HELP`` / ``# TYPE`` lines) so the
``/metrics`` endpoint can be scraped without pulling in a heavy client library.
That keeps CI hermetic — no Prometheus, no exporter process required.

What is tracked
---------------
- ``rhp_requests_total`` (counter) — every request that completed a trace.
- ``rhp_request_errors_total`` (counter) — requests that errored.
- ``rhp_abstentions_total`` (counter) — requests whose answer abstained.
- ``rhp_flagged_numeric_requests_total`` (counter) — requests with >=1 flagged
  numeric (a refused calculation).
- ``rhp_retrieval_degraded_total`` (counter) — retrieval-tool calls that hit an
  infra outage (Qdrant/BM25 unavailable) and degraded to an empty result. This
  makes a masked backend outage observable, so an infra failure is not mistaken
  for a clean not-in-document abstention.
- ``rhp_citation_coverage_sum`` / ``rhp_citation_coverage_count`` — a summary of
  per-request citation coverage; the **rate** (mean) is derived as sum/count.
- ``rhp_request_latency_ms`` (histogram) — latency distribution + sum/count.

Derived rates (exposed as gauges for direct dashboarding)
--------------------------------------------------------
- ``rhp_citation_coverage_rate`` = coverage_sum / coverage_count
- ``rhp_abstention_rate`` = abstentions / requests
- ``rhp_flagged_numeric_rate`` = flagged_numeric_requests / requests

The registry is process-global (a module singleton) so the API, the agent path,
and the scrape endpoint all read/write the same counters. It is intentionally
resettable for tests.
"""

from __future__ import annotations

import threading

# Latency histogram buckets (milliseconds), Prometheus-style cumulative "le".
_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)


class MetricsRegistry:
    """A tiny, thread-safe in-memory metrics store with Prometheus exposition.

    Not a general-purpose client: it tracks exactly the signals Milestone 7.1
    names. All mutation goes through :meth:`record_request` so the counters stay
    mutually consistent (e.g. an abstention is always also a request).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets = _LATENCY_BUCKETS_MS
        self.reset()

    def reset(self) -> None:
        """Zero every counter/accumulator. Used between tests."""
        with self._lock:
            self.requests_total = 0
            self.request_errors_total = 0
            self.abstentions_total = 0
            self.flagged_numeric_requests_total = 0
            self.retrieval_degraded_total = 0
            self.coverage_sum = 0.0
            self.coverage_count = 0
            self.latency_sum_ms = 0.0
            self.latency_count = 0
            self._latency_bucket_counts: list[int] = [0] * len(self._buckets)

    def record_request(
        self,
        *,
        latency_ms: float,
        errored: bool,
        abstained: bool,
        citation_coverage: float,
        flagged_numeric: bool,
    ) -> None:
        """Fold one completed request into every counter.

        ``citation_coverage`` is the per-request coverage in [0, 1]; its running
        sum/count yield the coverage *rate* (mean). ``flagged_numeric`` is a
        per-request boolean (>=1 numeric was refused), matching the flagged-numeric
        *rate* definition (share of requests with a refusal).
        """
        with self._lock:
            self.requests_total += 1
            if errored:
                self.request_errors_total += 1
            if abstained:
                self.abstentions_total += 1
            if flagged_numeric:
                self.flagged_numeric_requests_total += 1
            self.coverage_sum += citation_coverage
            self.coverage_count += 1
            self.latency_sum_ms += latency_ms
            self.latency_count += 1
            for i, upper in enumerate(self._buckets):
                if latency_ms <= upper:
                    self._latency_bucket_counts[i] += 1

    def record_retrieval_degraded(self) -> None:
        """Record one retrieval-tool call that degraded due to an infra outage.

        Called when a retrieval tool (dense/BM25) catches a backend failure and
        returns an empty, non-crashing result. Surfacing it as a distinct counter
        keeps a masked outage observable instead of looking like a clean
        not-in-document abstention.
        """
        with self._lock:
            self.retrieval_degraded_total += 1

    # ── Derived rates ────────────────────────────────────────────────────────

    @property
    def citation_coverage_rate(self) -> float:
        with self._lock:
            if self.coverage_count == 0:
                return 0.0
            return self.coverage_sum / self.coverage_count

    @property
    def abstention_rate(self) -> float:
        with self._lock:
            if self.requests_total == 0:
                return 0.0
            return self.abstentions_total / self.requests_total

    @property
    def flagged_numeric_rate(self) -> float:
        with self._lock:
            if self.requests_total == 0:
                return 0.0
            return self.flagged_numeric_requests_total / self.requests_total

    # ── Prometheus text exposition ───────────────────────────────────────────

    def render_prometheus(self) -> str:
        """Render the registry as Prometheus text-exposition format (v0.0.4).

        Emits ``# HELP`` / ``# TYPE`` headers for each metric family plus the
        derived-rate gauges, so a scraper (or a human) reads the key quality rates
        directly. Cumulative histogram buckets include the mandatory ``+Inf``.
        """
        with self._lock:
            lines: list[str] = []

            def metric(name: str, mtype: str, help_text: str, value: float) -> None:
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} {mtype}")
                lines.append(f"{name} {_fmt(value)}")

            metric(
                "rhp_requests_total",
                "counter",
                "Total API requests that completed a trace.",
                self.requests_total,
            )
            metric(
                "rhp_request_errors_total",
                "counter",
                "Total requests that errored.",
                self.request_errors_total,
            )
            metric(
                "rhp_abstentions_total",
                "counter",
                "Total requests whose answer abstained (I don't know).",
                self.abstentions_total,
            )
            metric(
                "rhp_flagged_numeric_requests_total",
                "counter",
                "Total requests with at least one flagged (refused) numeric.",
                self.flagged_numeric_requests_total,
            )
            metric(
                "rhp_retrieval_degraded_total",
                "counter",
                "Total retrieval-tool calls that degraded due to a backend outage.",
                self.retrieval_degraded_total,
            )

            # Citation-coverage summary (sum/count) → mean is the coverage rate.
            lines.append(
                "# HELP rhp_citation_coverage Per-request citation coverage (fraction of "
                "grounded claims that are cited)."
            )
            lines.append("# TYPE rhp_citation_coverage summary")
            lines.append(f"rhp_citation_coverage_sum {_fmt(self.coverage_sum)}")
            lines.append(f"rhp_citation_coverage_count {_fmt(self.coverage_count)}")

            # Latency histogram.
            lines.append("# HELP rhp_request_latency_ms Request latency in milliseconds.")
            lines.append("# TYPE rhp_request_latency_ms histogram")
            for upper, count in zip(self._buckets, self._latency_bucket_counts, strict=True):
                lines.append(f'rhp_request_latency_ms_bucket{{le="{_fmt(upper)}"}} {count}')
            lines.append(f'rhp_request_latency_ms_bucket{{le="+Inf"}} {self.latency_count}')
            lines.append(f"rhp_request_latency_ms_sum {_fmt(self.latency_sum_ms)}")
            lines.append(f"rhp_request_latency_ms_count {self.latency_count}")

            # Derived-rate gauges (compute inline; we already hold the lock).
            cov_rate = self.coverage_sum / self.coverage_count if self.coverage_count else 0.0
            abst_rate = self.abstentions_total / self.requests_total if self.requests_total else 0.0
            flag_rate = (
                self.flagged_numeric_requests_total / self.requests_total
                if self.requests_total
                else 0.0
            )
            metric(
                "rhp_citation_coverage_rate",
                "gauge",
                "Mean citation coverage across requests (the citation-coverage rate).",
                cov_rate,
            )
            metric(
                "rhp_abstention_rate",
                "gauge",
                "Share of requests that abstained (the abstention rate).",
                abst_rate,
            )
            metric(
                "rhp_flagged_numeric_rate",
                "gauge",
                "Share of requests with a flagged numeric (the flagged-numeric rate).",
                flag_rate,
            )

            return "\n".join(lines) + "\n"


def _fmt(value: float) -> str:
    """Format a number for Prometheus: integers without a trailing ``.0``."""
    if isinstance(value, int) or float(value).is_integer():
        return str(int(value))
    return repr(float(value))


_REGISTRY = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    """Return the process-wide metrics registry (a singleton)."""
    return _REGISTRY


# Prometheus text-exposition content type (v0.0.4), for the /metrics endpoint.
PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


__all__ = [
    "MetricsRegistry",
    "get_metrics",
    "PROMETHEUS_CONTENT_TYPE",
]
