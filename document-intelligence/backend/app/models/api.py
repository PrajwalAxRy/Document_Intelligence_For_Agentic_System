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

from app.core.versioning import VersionManifest, build_version_manifest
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
    versions: VersionManifest = Field(
        default_factory=build_version_manifest,
        description=(
            "Pinned models/parser/prompt/app version that produced this answer "
            "(Milestone 7.5) — the reproducibility/audit stamp."
        ),
    )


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


# ── Human-in-the-loop review (Milestone 7.4) ────────────────────────────────────


class ReviewSpanModel(BaseModel):
    """An inline, resolvable source span on a review item (one-click verify).

    Mirrors a citation's provenance so a reviewer can jump from the queued item
    straight to the exact page/section/bbox (or URL for a web fact). ``source_class``
    keeps web-sourced spans a visibly distinct class.
    """

    chunk_id: str | None = None
    source_class: str = "document"
    page: int | None = None
    section: str | None = None
    excerpt: str | None = None
    bbox: list[float] | None = None
    url: str | None = None


class EnqueueReviewRequest(BaseModel):
    """Route an answer/summary into the review queue.

    The body is the answer as it would be shown to an analyst: the originating
    question/context, the answer text, and the citations' source spans (so the
    reviewer can verify it). ``category`` is optional — omitted, it is inferred
    best-effort at enqueue and can be corrected on decision.
    """

    question: str = Field(
        min_length=1, description="Originating question or summary title/context."
    )
    answer: str = Field(min_length=1, description="The answer/summary text to review.")
    kind: str = Field(default="answer", description="'answer' or 'summary'.")
    spans: list[ReviewSpanModel] = Field(default_factory=list)
    category: str | None = Field(default=None, description="Optional golden category override.")
    abstained: bool = False
    doc_version: str | None = None


class ReviewItemResponse(BaseModel):
    """A review item projected to the wire, WITH inline source spans.

    The spans are always included so a reviewer client can render one-click
    verification links against the source without a second round-trip.
    """

    id: str
    kind: str
    question: str
    answer: str
    spans: list[ReviewSpanModel] = Field(default_factory=list)
    category: str
    abstained: bool = False
    doc_version: str | None = None
    status: str
    reviewer_id: str | None = None
    decision: str | None = None
    rationale: str | None = None
    edited_answer: str | None = None
    edited_spans: list[ReviewSpanModel] | None = None


class ReviewQueueResponse(BaseModel):
    """The review queue: items with inline source spans for verification."""

    items: list[ReviewItemResponse] = Field(default_factory=list)


class ReviewDecisionRequest(BaseModel):
    """A reviewer's decision on a queued item.

    On ``edit`` the ``edited_answer`` (and optionally ``edited_spans``) supersede
    the original for the golden-set label. ``category`` optionally corrects the
    inferred golden category. ``rationale`` records why an edit/rejection was made.
    """

    decision: str = Field(description="'approve', 'edit', or 'reject'.")
    edited_answer: str | None = None
    edited_spans: list[ReviewSpanModel] | None = None
    category: str | None = None
    rationale: str | None = None


class ReviewDecisionResponse(BaseModel):
    """Outcome of a decision: the updated item + the appended golden label (if any)."""

    item: ReviewItemResponse
    golden_item_id: str | None = Field(
        default=None,
        description="Id of the golden label appended on approve/edit (null on reject).",
    )
    golden_appended: bool = False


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
    "ReviewSpanModel",
    "EnqueueReviewRequest",
    "ReviewItemResponse",
    "ReviewQueueResponse",
    "ReviewDecisionRequest",
    "ReviewDecisionResponse",
    "ErrorResponse",
]
