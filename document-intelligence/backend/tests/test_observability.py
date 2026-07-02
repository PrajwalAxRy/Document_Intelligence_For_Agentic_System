"""Tests for Milestone 7.1 — Logging, Tracing & Monitoring.

Run with ``pytest -k observability``. Fully hermetic: no live backend, no
Prometheus, no Grafana, no LLM. The chat path is driven through
:class:`fastapi.testclient.TestClient` with the agent runner injected via
``app.dependency_overrides``; the emitted trace is captured with structlog's
``capture_logs`` helper; the metrics registry is asserted directly and via the
``/metrics`` endpoint.

Coverage (maps to the milestone DoD):
- a chat request emits a full structured trace with every required field;
- ``GET /metrics`` returns 200 with the named quality metrics in Prometheus text;
- the metric rates move correctly across grounded vs abstained vs flagged-numeric;
- the citation-coverage alert condition fires below threshold and not above.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import get_agent_runner, get_document_store
from app.core.alerting import (
    CITATION_COVERAGE_ALERT_THRESHOLD,
    evaluate_citation_coverage_alert,
)
from app.core.metrics import MetricsRegistry, get_metrics
from app.core.redaction import REDACTED
from app.core.tracing import (
    RequestTrace,
    RetrievalHit,
    TracedToolCall,
    count_flagged_numerics,
    request_trace,
    trace_from_agent_answer,
)
from app.ingestion.service import ingest_document
from app.ingestion.store import InMemoryDocumentStore, StoredDocument
from app.models.agent import AgentAnswer, ToolCallRecord
from app.models.grounding import (
    Citation,
    GroundedAnswer,
    GroundedClaim,
    SourceClass,
)
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from tests.conftest import override_auth_admin

_SAMPLE_HTML = Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"

# ── Fixtures / builders ─────────────────────────────────────────────────────────


def _doc_citation() -> Citation:
    return Citation(
        chunk_id="chunk-abc",
        source_class=SourceClass.document,
        page_start=3,
        page_end=3,
        section="Financials",
        excerpt="Revenue grew 24% in FY23.",
    )


def _grounded_answer() -> AgentAnswer:
    doc = _doc_citation()
    grounded = GroundedAnswer(
        claims=[GroundedClaim(text="Revenue grew 24% in FY23.", citations=[doc])],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text="Revenue grew 24% in FY23.",
        grounded=grounded,
        citations=[doc],
        abstained=False,
        tool_calls=[
            ToolCallRecord(
                tool_name="search_bm25",
                provenance_summary="chunk-abc p.3",
                ok=True,
            ),
            ToolCallRecord(
                tool_name="calculate",
                provenance_summary="calc:24-19=5",
                ok=True,
            ),
        ],
        tool_calls_used=2,
    )


def _abstained_answer() -> AgentAnswer:
    grounded = GroundedAnswer(abstained=True, abstention_reason="no evidence")
    return AgentAnswer(
        question="q",
        answer_text=grounded.answer_text,
        grounded=grounded,
        citations=[],
        abstained=True,
        tool_calls=[ToolCallRecord(tool_name="search_semantic", provenance_summary="none")],
    )


def _flagged_numeric_answer() -> AgentAnswer:
    doc = _doc_citation()
    grounded = GroundedAnswer(
        claims=[GroundedClaim(text="Revenue grew 24% in FY23.", citations=[doc])],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text="Revenue grew 24% in FY23.",
        grounded=grounded,
        citations=[doc],
        abstained=False,
        tool_calls=[
            ToolCallRecord(
                tool_name="calculate",
                provenance_summary="calc:flagged:unit_mismatch",
                ok=False,
                error="cannot mix crore and lakh without scale",
            ),
        ],
        tool_calls_used=1,
    )


@pytest.fixture(autouse=True)
def _reset_metrics() -> None:
    """Every test starts from a zeroed registry (the registry is process-global)."""
    get_metrics().reset()


@pytest.fixture
def stored_sample() -> tuple[InMemoryDocumentStore, StoredDocument]:
    store = InMemoryDocumentStore()
    _, stored = ingest_document(_SAMPLE_HTML.read_bytes(), "tiger.html", store)
    return store, stored


def _client(store: InMemoryDocumentStore, answer: AgentAnswer) -> TestClient:
    app = create_app()
    override_auth_admin(app)
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_agent_runner] = lambda: (lambda q, s: answer)
    return TestClient(app)


# ── Trace fields present ──────────────────────────────────────────────────────


def test_observability_chat_emits_full_trace(
    stored_sample: tuple[InMemoryDocumentStore, StoredDocument],
) -> None:
    store, stored = stored_sample
    client = _client(store, _grounded_answer())

    with capture_logs() as logs:
        resp = client.post(
            "/chat", json={"question": "How did revenue change?", "doc_version": stored.doc_version}
        )
    assert resp.status_code == 200

    traces = [e for e in logs if e.get("event") == "request_trace"]
    assert len(traces) == 1
    trace = traces[0]
    # Every required field is present on the emitted trace line.
    for field in (
        "request_id",
        "endpoint",
        "latency_ms",
        "retrieval_hit_count",
        "tool_call_count",
        "tool_calls",
        "citation_count",
        "citation_coverage",
        "abstained",
        "flagged_numeric_count",
        "budget_exceeded",
    ):
        assert field in trace, f"missing trace field: {field}"

    assert trace["endpoint"] == "chat"
    assert trace["citation_count"] == 1
    assert trace["citation_coverage"] == pytest.approx(1.0)
    assert trace["abstained"] is False
    assert trace["flagged_numeric_count"] == 0
    assert trace["tool_call_count"] == 2
    # Provenance is retained on traced tool calls (not raw args/keys).
    tool_names = {tc["tool"] for tc in trace["tool_calls"]}
    assert tool_names == {"search_bm25", "calculate"}
    assert all("provenance" in tc for tc in trace["tool_calls"])


def test_observability_trace_context_manager_records_error() -> None:
    """A raising handler still emits the trace and marks it errored (once)."""
    get_metrics().reset()
    with pytest.raises(ValueError), request_trace("chat") as trace:
        trace_from_agent_answer(trace, _grounded_answer())
        raise ValueError("boom")
    metrics = get_metrics()
    assert metrics.requests_total == 1
    assert metrics.request_errors_total == 1


def test_observability_flagged_numeric_count_from_tool_trace() -> None:
    assert count_flagged_numerics(_flagged_numeric_answer()) == 1
    assert count_flagged_numerics(_grounded_answer()) == 0


def test_observability_trace_log_fields_are_scrubbed() -> None:
    """A would-be-secret / raw-text string in a trace field is scrubbed on emit.

    Defense-in-depth: even though a trace is designed to hold only ids/refs, a
    stray credential-shaped or over-long value in a tool provenance summary,
    chunk id, or error string must degrade to a redacted/truncated preview — not
    reach the log verbatim (mirrors AuditEvent.log_fields).
    """
    trace = RequestTrace(endpoint="chat")
    trace.tool_calls = [
        TracedToolCall(
            tool_name="calculate",
            provenance_summary="Authorization: Bearer tok-should-not-leak",
            ok=True,
        )
    ]
    trace.retrieval_hits = [RetrievalHit(chunk_id="api_key=secret-chunk-token")]
    trace.error = "boom sk-ABCDEFGH12345678 leaked"

    fields = trace.log_fields()

    prov = fields["tool_calls"][0]["provenance"]  # type: ignore[index]
    assert "tok-should-not-leak" not in prov
    assert REDACTED in prov
    assert "secret-chunk-token" not in fields["retrieval_chunks"][0]  # type: ignore[index]
    assert "sk-ABCDEFGH12345678" not in fields["error"]  # type: ignore[operator]


def test_observability_abstention_has_full_coverage() -> None:
    """Abstention is a valid output, not a coverage failure — coverage is 1.0."""
    trace = RequestTrace(endpoint="chat")
    trace_from_agent_answer(trace, _abstained_answer())
    assert trace.abstained is True
    assert trace.citation_coverage == pytest.approx(1.0)
    assert trace.citation_count == 0


# ── /metrics endpoint ─────────────────────────────────────────────────────────


def test_observability_metrics_endpoint_exposes_named_metrics(
    stored_sample: tuple[InMemoryDocumentStore, StoredDocument],
) -> None:
    store, stored = stored_sample
    client = _client(store, _grounded_answer())
    # Drive one request so the counters are non-empty.
    client.post("/chat", json={"question": "q", "doc_version": stored.doc_version})

    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    body = resp.text
    for name in (
        "rhp_citation_coverage_rate",
        "rhp_abstention_rate",
        "rhp_flagged_numeric_rate",
        "rhp_requests_total",
        "rhp_request_errors_total",
        "rhp_request_latency_ms_bucket",
    ):
        assert name in body, f"missing metric: {name}"
    # HELP/TYPE headers present (valid exposition format).
    assert "# HELP rhp_citation_coverage_rate" in body
    assert "# TYPE rhp_citation_coverage_rate gauge" in body
    assert 'rhp_request_latency_ms_bucket{le="+Inf"}' in body


# ── Rates move correctly ──────────────────────────────────────────────────────


def test_observability_rates_update_across_outcomes() -> None:
    reg = MetricsRegistry()
    # 1 grounded (coverage 1.0), 1 abstention (coverage 1.0), 1 flagged-numeric
    # grounded (coverage 1.0). Abstention rate = 1/3; flagged rate = 1/3.
    reg.record_request(
        latency_ms=10.0,
        errored=False,
        abstained=False,
        citation_coverage=1.0,
        flagged_numeric=False,
    )
    reg.record_request(
        latency_ms=20.0, errored=False, abstained=True, citation_coverage=1.0, flagged_numeric=False
    )
    reg.record_request(
        latency_ms=30.0, errored=False, abstained=False, citation_coverage=1.0, flagged_numeric=True
    )

    assert reg.requests_total == 3
    assert reg.abstention_rate == pytest.approx(1 / 3)
    assert reg.flagged_numeric_rate == pytest.approx(1 / 3)
    assert reg.citation_coverage_rate == pytest.approx(1.0)

    # A partially-cited answer drops the coverage rate.
    reg.record_request(
        latency_ms=15.0,
        errored=False,
        abstained=False,
        citation_coverage=0.5,
        flagged_numeric=False,
    )
    assert reg.citation_coverage_rate == pytest.approx((1.0 + 1.0 + 1.0 + 0.5) / 4)


def test_observability_empty_registry_rates_are_zero() -> None:
    reg = MetricsRegistry()
    assert reg.citation_coverage_rate == 0.0
    assert reg.abstention_rate == 0.0
    assert reg.flagged_numeric_rate == 0.0


# ── Alert threshold logic ─────────────────────────────────────────────────────


def test_observability_citation_coverage_alert_fires_below_threshold() -> None:
    low = evaluate_citation_coverage_alert(0.80)
    assert low.firing is True
    assert low.name == "LowCitationCoverage"
    assert low.threshold == CITATION_COVERAGE_ALERT_THRESHOLD

    high = evaluate_citation_coverage_alert(1.0)
    assert high.firing is False

    # Exactly at threshold does not fire (strictly-less-than semantics, matching
    # the Prometheus `<` expression).
    at = evaluate_citation_coverage_alert(CITATION_COVERAGE_ALERT_THRESHOLD)
    assert at.firing is False


def test_observability_alert_rule_threshold_matches_code() -> None:
    """The Prometheus rule file and the Python threshold must agree.

    Parsed as raw text (no PyYAML dependency): assert the LowCitationCoverage
    rule and its threshold expression are present with the exact number the code
    uses, so config and code cannot silently drift.
    """
    rules_path = Path(__file__).resolve().parents[2] / "infra" / "observability" / "alerts.yml"
    text = rules_path.read_text(encoding="utf-8")
    assert "alert: LowCitationCoverage" in text
    expected_expr = f"rhp_citation_coverage_rate < {CITATION_COVERAGE_ALERT_THRESHOLD}"
    assert expected_expr in text
