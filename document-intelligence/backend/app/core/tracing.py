"""Per-request tracing for the analyst API (Milestone 7.1).

Every chat/agent request should be auditable after the fact: what was retrieved,
which tools ran (with provenance), how many claims were cited, whether the answer
abstained, whether any numeric was flagged, token usage, and end-to-end latency.
This module records that as a single structured (JSON) log line — built on the
existing structlog config (:mod:`app.core.logging`) — and updates the process
metrics registry (:mod:`app.core.metrics`) so the same signals feed dashboards.

Design
------
- :class:`RequestTrace` is the auditable record. It carries only ids, counts, and
  resolvable provenance references (chunk ids, tool provenance summaries, URLs) —
  **never** raw API keys, secrets, or PII. That keeps the trace log safe to ship
  to a log aggregator.
- :func:`request_trace` is a context manager that stamps the request id and
  timing, yields the trace for the handler to populate, and on exit emits the
  structured log line and records the request into the metrics registry — once,
  even on error.
- :func:`trace_from_agent_answer` populates a trace from an
  :class:`~app.models.agent.AgentAnswer` so the chat path stays a one-liner.

The current active trace is threaded via a :class:`contextvars.ContextVar` so
deeply-nested code (e.g. a tool) can annotate the trace without plumbing it
through every signature; the API handler is the normal populator.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.core.redaction import scrub
from app.core.versioning import VersionManifest

if TYPE_CHECKING:
    from app.models.agent import AgentAnswer

log = get_logger("app.trace")

# The flagged-numeric signal: a calculate/table tool that refused because a
# numeric guard fired records this provenance prefix (see app.reasoning.tools).
_FLAGGED_CALC_PREFIX = "calc:flagged:"
_CALC_TOOLS = frozenset({"calculate", "calculate_from_table"})


class RetrievalHit(BaseModel):
    """A compact, provenance-bearing record of one retrieved chunk.

    Only the resolvable pointer (chunk id + page/section) and score are kept — not
    the chunk text — so the trace stays small and free of document content.
    """

    chunk_id: str
    page_start: int | None = None
    section: str | None = None
    score: float | None = None
    source: str | None = None


class TracedToolCall(BaseModel):
    """One tool invocation as it appears in the trace (provenance retained)."""

    tool_name: str
    provenance_summary: str = ""
    ok: bool = True


class RequestTrace(BaseModel):
    """The auditable record of one API request.

    Populate the mutable fields during the request; :func:`request_trace` stamps
    ``request_id`` / timing and emits it. Contains only ids, counts, and
    provenance references — no secrets, no raw document text, no PII.
    """

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    endpoint: str = ""
    started_at: float = 0.0
    ended_at: float = 0.0
    latency_ms: float = 0.0

    retrieval_hits: list[RetrievalHit] = Field(default_factory=list)
    tool_calls: list[TracedToolCall] = Field(default_factory=list)

    tokens_in: int | None = None
    tokens_out: int | None = None

    citation_count: int = 0
    citation_coverage: float = 0.0
    abstained: bool = False
    flagged_numeric_count: int = 0
    budget_exceeded: bool = False
    # True when a retrieval tool degraded (Qdrant/BM25 outage) during the run. An
    # abstention with this set is a degraded outcome, NOT a confident not-in-doc
    # answer — the distinction must survive into the auditable trace.
    retrieval_degraded: bool = False
    # True when the LLM tier degraded (tool-call / compose raised an outage) and the
    # run fell back to abstention. The analogue of retrieval_degraded for the LLM
    # tier: an abstention with this set means "the LLM could not run", NOT "the
    # document lacks the answer".
    llm_degraded: bool = False

    # The pinned models/parser/prompt/app version behind the answer (Milestone
    # 7.5). Recording it on the trace makes the reproducibility stamp part of the
    # auditable request record, not just the response body.
    version_manifest: VersionManifest | None = None

    error: str | None = None

    @property
    def retrieval_hit_count(self) -> int:
        return len(self.retrieval_hits)

    @property
    def tool_call_count(self) -> int:
        return len(self.tool_calls)

    def log_fields(self) -> dict[str, object]:
        """Flatten the trace into structlog kwargs (counts + provenance refs).

        Every string field that could carry model- or attacker-influenced text —
        chunk ids, tool provenance summaries, and error strings — is routed
        through :func:`app.core.redaction.scrub` before it leaves this process,
        mirroring :meth:`app.core.audit.AuditEvent.log_fields`. The trace is
        *designed* to hold only ids/counts/refs, but scrubbing is the
        defense-in-depth that degrades a stray secret or raw-text field to a
        fingerprint/preview rather than a confidentiality breach.
        """
        return {
            "request_id": scrub(self.request_id),
            "endpoint": scrub(self.endpoint),
            "latency_ms": round(self.latency_ms, 2),
            "retrieval_hit_count": self.retrieval_hit_count,
            "retrieval_chunks": [scrub(h.chunk_id) for h in self.retrieval_hits],
            "tool_call_count": self.tool_call_count,
            "tool_calls": [
                {"tool": scrub(t.tool_name), "provenance": scrub(t.provenance_summary), "ok": t.ok}
                for t in self.tool_calls
            ],
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "citation_count": self.citation_count,
            "citation_coverage": round(self.citation_coverage, 4),
            "abstained": self.abstained,
            "flagged_numeric_count": self.flagged_numeric_count,
            "budget_exceeded": self.budget_exceeded,
            "retrieval_degraded": self.retrieval_degraded,
            "llm_degraded": self.llm_degraded,
            "prompt_version": (
                scrub(self.version_manifest.prompt_version) if self.version_manifest else None
            ),
            "app_version": (
                scrub(self.version_manifest.app_version) if self.version_manifest else None
            ),
            "error": scrub(self.error) if self.error is not None else None,
        }


# Current-request trace, so nested code can annotate without plumbing it through.
_CURRENT_TRACE: ContextVar[RequestTrace | None] = ContextVar("current_trace", default=None)


def current_trace() -> RequestTrace | None:
    """Return the trace for the in-flight request, if any."""
    return _CURRENT_TRACE.get()


@contextmanager
def request_trace(endpoint: str) -> Iterator[RequestTrace]:
    """Scope a request: stamp id/timing, emit one trace log line, record metrics.

    Yields a fresh :class:`RequestTrace` bound as the current trace. The handler
    populates it (directly or via :func:`trace_from_agent_answer`); on exit the
    trace is logged as one JSON line and folded into the metrics registry exactly
    once, even if the handler raised.
    """
    trace = RequestTrace(endpoint=endpoint)
    trace.started_at = time.perf_counter()
    token = _CURRENT_TRACE.set(trace)
    error: BaseException | None = None
    try:
        yield trace
    except BaseException as exc:  # noqa: BLE001 - re-raised after recording
        error = exc
        trace.error = type(exc).__name__
        raise
    finally:
        trace.ended_at = time.perf_counter()
        trace.latency_ms = (trace.ended_at - trace.started_at) * 1000.0
        _CURRENT_TRACE.reset(token)
        _emit(trace, failed=error is not None)


def _emit(trace: RequestTrace, *, failed: bool) -> None:
    """Emit the structured trace line and update the metrics registry."""
    log.info("request_trace", **trace.log_fields())
    metrics = get_metrics()
    metrics.record_request(
        latency_ms=trace.latency_ms,
        errored=failed or trace.error is not None,
        abstained=trace.abstained,
        citation_coverage=trace.citation_coverage,
        flagged_numeric=trace.flagged_numeric_count > 0,
    )


def count_flagged_numerics(answer: AgentAnswer) -> int:
    """Count numeric-guard refusals in an agent turn from its tool-call trace.

    A flagged numeric is a ``calculate`` / ``calculate_from_table`` call that the
    numeric-fidelity layer refused (guard fired) — surfaced as ``ok=False`` with a
    ``calc:flagged:`` provenance prefix (see :mod:`app.reasoning.tools`). This is
    the auditable count of arithmetic the system declined to free-hand.
    """
    count = 0
    for tc in answer.tool_calls:
        refused_calc = tc.tool_name in _CALC_TOOLS and not tc.ok
        if refused_calc or tc.provenance_summary.startswith(_FLAGGED_CALC_PREFIX):
            count += 1
    return count


def trace_from_agent_answer(
    trace: RequestTrace,
    answer: AgentAnswer,
    *,
    retrieval_hits: list[RetrievalHit] | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
) -> RequestTrace:
    """Populate ``trace`` from a completed :class:`AgentAnswer`.

    Fills tool calls (with provenance), citation count + coverage, abstention,
    flagged-numeric count, and budget-exceeded. ``retrieval_hits`` may be supplied
    by the caller (the agent does not currently expose its raw hit set on the
    answer); when omitted the trace records the tool calls, which carry the same
    resolvable provenance.
    """
    trace.tool_calls = [
        TracedToolCall(
            tool_name=tc.tool_name,
            provenance_summary=tc.provenance_summary,
            ok=tc.ok,
        )
        for tc in answer.tool_calls
    ]
    if retrieval_hits is not None:
        trace.retrieval_hits = retrieval_hits
    trace.citation_count = len(answer.citations)
    trace.citation_coverage = _citation_coverage(answer)
    trace.abstained = answer.abstained
    trace.flagged_numeric_count = count_flagged_numerics(answer)
    trace.budget_exceeded = answer.budget_exceeded
    trace.retrieval_degraded = answer.retrieval_degraded
    trace.llm_degraded = answer.llm_degraded
    trace.version_manifest = answer.version_manifest
    trace.tokens_in = tokens_in
    trace.tokens_out = tokens_out
    return trace


def _citation_coverage(answer: AgentAnswer) -> float:
    """Fraction of the answer's grounded claims that carry a citation.

    An abstention is a valid outcome, not a coverage failure: it has no claims to
    cite, so coverage is defined as 1.0 (nothing was asserted uncited). For a
    substantive answer, coverage is the share of grounded claims that resolved to
    at least one citation. The grounding layer already drops uncited claims, so a
    healthy answer sits at 1.0; a value below 1.0 signals an auditing regression.
    """
    grounded = answer.grounded
    if answer.abstained:
        return 1.0
    claims = grounded.claims
    if not claims:
        return 1.0
    cited = sum(1 for c in claims if c.citations)
    return cited / len(claims)


__all__ = [
    "RetrievalHit",
    "TracedToolCall",
    "RequestTrace",
    "request_trace",
    "current_trace",
    "trace_from_agent_answer",
    "count_flagged_numerics",
]
