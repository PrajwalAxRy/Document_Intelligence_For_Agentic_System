"""Pydantic models for the human-in-the-loop review workflow (Milestone 7.4).

High-stakes answers and published summaries are routed through analyst review
before they are trusted, and — crucially — a reviewer's approved/edited answer
plus its source spans become a NEW golden-set label, closing the loop from
production back into the eval set that gates every quality decision.

These types capture the auditable contract of one review:

- :class:`ReviewDecision` — the reviewer's verdict (approve / edit / reject).
- :class:`ReviewStatus` — the lifecycle state of a queued item.
- :class:`ReviewSpan` — an inline, resolvable source span attached to the item so
  the reviewer can one-click verify the answer against the source (page / section
  / bbox / excerpt / url). It mirrors the citation provenance the answer carried.
- :class:`ReviewItem` — one item under review: the answer/summary text, its
  originating question/context, the citations' source spans, the lifecycle
  status, reviewer id, timestamps, and (on an edit) the edited answer + spans and
  the reviewer's rationale.

Every field is an id / ref / enum / analyst-authored text — never a bearer token
and never raw *document* text beyond the short cited excerpts the answer already
surfaced.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field

from app.models.eval import QuestionCategory


class ReviewDecision(StrEnum):
    """The reviewer's verdict on a queued item.

    - ``approve`` — the answer is correct as-is; accept it verbatim.
    - ``edit`` — the answer needed correction; accept the reviewer's edited
      answer + spans instead of the original.
    - ``reject`` — the answer is unacceptable; discard it. A rejected item never
      contributes a golden-set label.
    """

    approve = "approve"
    edit = "edit"
    reject = "reject"


class ReviewStatus(StrEnum):
    """Lifecycle state of a review item."""

    pending = "pending"
    approved = "approved"
    edited = "edited"
    rejected = "rejected"


class ReviewKind(StrEnum):
    """What is under review: a chat answer or a published summary."""

    answer = "answer"
    summary = "summary"


class ReviewSpan(BaseModel):
    """An inline, resolvable source span for one-click verification.

    Carries the same provenance a :class:`~app.models.grounding.Citation` /
    :class:`~app.models.eval.SourceSpan` does so the reviewer can jump straight
    from the queued item to the exact page/section/bbox (or URL for a web fact).
    ``source_class`` keeps web-sourced spans a visibly distinct class.
    """

    chunk_id: str | None = None
    source_class: str = "document"
    page: int | None = None
    section: str | None = None
    excerpt: str | None = None
    bbox: list[float] | None = None
    url: str | None = None


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ReviewItem(BaseModel):
    """One answer/summary queued for human review.

    Immutable identity (``id``) plus mutable lifecycle fields the service updates
    when a decision is applied. On an ``edit`` decision the reviewer's
    ``edited_answer`` / ``edited_spans`` supersede the original for the purpose of
    the golden-set append; on ``approve`` the original stands.
    """

    id: str = Field(default_factory=lambda: f"rev-{uuid4().hex[:12]}")
    kind: ReviewKind = ReviewKind.answer
    question: str = Field(
        ...,
        min_length=1,
        description="The originating question (chat) or a title/context (summary).",
    )
    answer: str = Field(..., min_length=1, description="The answer/summary text under review.")
    spans: list[ReviewSpan] = Field(
        default_factory=list,
        description="Inline source spans (from the answer's citations) for verification.",
    )
    category: QuestionCategory = Field(
        default=QuestionCategory.factual,
        description="Best-effort golden category, inferred at enqueue, overridable on edit.",
    )
    abstained: bool = False
    doc_version: str | None = None

    status: ReviewStatus = ReviewStatus.pending
    reviewer_id: str | None = None
    decision: ReviewDecision | None = None
    rationale: str | None = Field(
        default=None, description="Reviewer's note explaining an edit or rejection."
    )
    edited_answer: str | None = None
    edited_spans: list[ReviewSpan] | None = None

    created_at: datetime = Field(default_factory=_utcnow)
    decided_at: datetime | None = None

    @property
    def final_answer(self) -> str:
        """The answer that should become the golden label: edited if present, else original."""
        return self.edited_answer if self.edited_answer is not None else self.answer

    @property
    def final_spans(self) -> list[ReviewSpan]:
        """The spans that should back the golden label: edited if present, else original."""
        return self.edited_spans if self.edited_spans is not None else self.spans


__all__ = [
    "ReviewDecision",
    "ReviewStatus",
    "ReviewKind",
    "ReviewSpan",
    "ReviewItem",
]
