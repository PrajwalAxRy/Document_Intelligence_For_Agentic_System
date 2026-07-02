"""Pydantic v2 request/response models for the FastAPI service (Milestone 5.1).

These are the HTTP contract for the four analyst-facing endpoints (ingest,
summary, chat, source-resolution) plus the structured error envelope. They are
deliberately thin projections over the internal domain models
(:mod:`app.models.document`, :mod:`app.models.grounding`,
:mod:`app.models.summaries`) so the API surface stays stable even as internals
evolve.

Contract invariants surfaced here (mirroring the system's non-negotiables):
- **Every chat citation carries resolvable provenance and a source_class**
  (document vs web) — see :class:`ChatCitation`.
- **Abstention is a first-class output** — :attr:`ChatResponse.abstained`.
- **Web facts are a distinct class** — :attr:`ChatResponse.source_classes` lists
  which classes contributed, so a client can render web facts distinctly and
  never let them masquerade as document facts.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.models.grounding import SourceClass

# ── Ingest ────────────────────────────────────────────────────────────────────


class IngestRequest(BaseModel):
    """Ingest by reference to a server-visible path (alternative to file upload).

    Used when the document already lives on the server (e.g. the in-repo sample
    doc) rather than being uploaded. Exactly one of file-upload or this body is
    provided per request.
    """

    path: str = Field(description="Server-visible path to the document to ingest.")


class IngestResponse(BaseModel):
    """Result of a successful ingest."""

    doc_id: str = Field(description="Stable logical document id.")
    doc_version: str = Field(description="Content-addressed version (same bytes → same version).")
    filename: str
    parser: str = Field(description="Parser that produced the parsed document.")
    total_pages: int
    idempotent_hit: bool = Field(
        default=False,
        description="True when these exact bytes were already ingested (no re-parse).",
    )


# ── Summary ───────────────────────────────────────────────────────────────────


class SummaryClaim(BaseModel):
    """A single cited claim within an executive summary (provenance projection)."""

    text: str
    page: int | None = None
    section: str | None = None
    excerpt: str | None = None


class SummarySection(BaseModel):
    title: str
    text: str
    cited_claims: list[SummaryClaim] = Field(default_factory=list)
    source_node_ids: list[str] = Field(default_factory=list)


class SummaryResponse(BaseModel):
    """The executive summary for a document version."""

    doc_version: str
    text: str
    sections: list[SummarySection] = Field(default_factory=list)
    cited_claims: list[SummaryClaim] = Field(default_factory=list)
    citation_coverage: float = Field(ge=0.0, le=1.0)


# ── Chat ──────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    """A single analyst question scoped to one document version."""

    question: str = Field(min_length=1, description="The analyst's question.")
    doc_version: str = Field(description="Version the question is scoped to.")


class ChatCitation(BaseModel):
    """A resolvable citation on a chat answer.

    Carries its ``source_class`` (document vs web) and resolvable provenance:
    page/section/bbox/excerpt for document facts, a URL for web facts. This is the
    audit anchor — every substantive claim in an answer traces back through one of
    these.
    """

    chunk_id: str
    source_class: SourceClass
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    section_path: str | None = None
    bbox: list[float] | None = None
    excerpt: str | None = None
    url: str | None = None


class ChatResponse(BaseModel):
    """A grounded, cited answer to one question — or a first-class abstention."""

    question: str
    answer: str
    abstained: bool = Field(
        description="True when the evidence did not support a grounded answer (I don't know)."
    )
    citations: list[ChatCitation] = Field(default_factory=list)
    source_classes: list[SourceClass] = Field(
        default_factory=list,
        description="Distinct source classes that contributed citations (document/web).",
    )
    tool_calls_used: int = 0
    budget_exceeded: bool = False


# ── Sessions (multi-turn chat, Milestone 5.2) ───────────────────────────────────


class CreateSessionRequest(BaseModel):
    """Open a new chat session bound to one document version.

    The session is scoped to ``doc_version`` for its entire life: every turn is
    answered against this version, and its history never leaks into a session
    bound to another version.
    """

    doc_version: str = Field(description="Version this session is bound to (hard scope).")


class SessionResponse(BaseModel):
    """A conversation session's metadata."""

    conversation_id: str
    doc_version: str
    turn_count: int = 0


class SessionMessage(BaseModel):
    """One persisted turn projected to the wire (role, content, citations)."""

    role: str
    content: str
    abstained: bool = False
    citations: list[ChatCitation] = Field(default_factory=list)
    source_classes: list[SourceClass] = Field(default_factory=list)


class SessionHistoryResponse(BaseModel):
    """The full ordered turn log for a session."""

    conversation_id: str
    doc_version: str
    messages: list[SessionMessage] = Field(default_factory=list)


class SessionChatRequest(BaseModel):
    """A follow-up question within an existing session (scope is the session's)."""

    question: str = Field(min_length=1, description="The analyst's question.")


# ── Source resolution ─────────────────────────────────────────────────────────


class SourceResponse(BaseModel):
    """Resolved provenance for a citation reference.

    A document ref resolves to page/section/bbox/excerpt; a web ref resolves to a
    URL. This backs the citation viewer: click a citation → see its exact source.
    """

    ref: str
    source_class: SourceClass
    doc_version: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    section_path: str | None = None
    bbox: list[float] | None = None
    excerpt: str | None = None
    url: str | None = None


# ── Errors ────────────────────────────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """Structured error envelope returned by every non-2xx response."""

    error: str = Field(description="Short machine-readable error code/type.")
    detail: str = Field(description="Human-readable explanation.")
    status_code: int


__all__ = [
    "IngestRequest",
    "IngestResponse",
    "SummaryClaim",
    "SummarySection",
    "SummaryResponse",
    "ChatRequest",
    "ChatCitation",
    "ChatResponse",
    "CreateSessionRequest",
    "SessionResponse",
    "SessionMessage",
    "SessionHistoryResponse",
    "SessionChatRequest",
    "SourceResponse",
    "ErrorResponse",
]
