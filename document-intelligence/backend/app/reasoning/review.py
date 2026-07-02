"""Human-in-the-loop review store, service, and golden-set append (Milestone 7.4).

High-stakes answers and published summaries are routed here for analyst review.
The value of this milestone is the *loop*: when a reviewer approves or edits an
answer, the (possibly edited) answer plus its source spans become a NEW golden-set
label. The eval golden set gates every quality decision in the system, so a
reviewer's correction feeds directly back into the harness that measures the next
model / retrieval / parser change.

Two swappable pieces:

- :class:`ReviewStore` — a Protocol for review-item persistence, with an
  in-memory default (:class:`InMemoryReviewStore`). A Postgres-backed store (a
  ``review_items`` table keyed by id, indexed by status) is the infra-dependent
  swap, identical in shape to the audit/document store swaps.
- :class:`GoldenAppendTarget` — where approved/edited labels are appended. The
  default (:class:`JsonFileGoldenAppendTarget`) writes to a SEPARATE reviewed
  golden file (``reviewed_appends.json`` by default) so ``seed_v0.2.json`` — the
  signed-off seed set — is never mutated. Every append is validated through
  :class:`~app.models.eval.GoldenSet` / :class:`~app.models.eval.GoldenItem`
  before it is persisted; a label that does not validate is refused rather than
  corrupting the target.

:class:`ReviewService` ties them together: enqueue, list, fetch, and apply a
decision (approve / edit / reject). Applying an approve/edit converts the reviewed
item into a :class:`GoldenItem` and appends it; a reject never appends.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from app.core.logging import get_logger
from app.models.eval import GoldenItem, GoldenSet, QuestionCategory, SourceSpan
from app.models.review import (
    ReviewDecision,
    ReviewItem,
    ReviewSpan,
    ReviewStatus,
)

log = get_logger("app.review")


# ── Review-item persistence ─────────────────────────────────────────────────────


@runtime_checkable
class ReviewStore(Protocol):
    """Contract for review-item persistence (swappable: in-memory ↔ Postgres)."""

    def add(self, item: ReviewItem) -> None:
        """Persist a newly enqueued item."""
        ...

    def get(self, item_id: str) -> ReviewItem | None:
        """Fetch one item by id, or ``None`` if unknown."""
        ...

    def update(self, item: ReviewItem) -> None:
        """Persist an updated item (decision applied)."""
        ...

    def list(self, *, status: ReviewStatus | None = None) -> list[ReviewItem]:
        """Return items, optionally filtered by status (oldest-first)."""
        ...


class InMemoryReviewStore:
    """Thread-safe, in-process :class:`ReviewStore` for dev / tests.

    Backed by a dict under a lock, preserving insertion order for stable queue
    listing. Not durable across restarts; a Postgres-backed store is the
    infra-dependent follow-up (a single dependency-override away, like the
    document / conversation / audit stores).
    """

    def __init__(self) -> None:
        self._items: dict[str, ReviewItem] = {}
        self._lock = threading.RLock()

    def add(self, item: ReviewItem) -> None:
        with self._lock:
            self._items[item.id] = item

    def get(self, item_id: str) -> ReviewItem | None:
        with self._lock:
            return self._items.get(item_id)

    def update(self, item: ReviewItem) -> None:
        with self._lock:
            self._items[item.id] = item

    def list(self, *, status: ReviewStatus | None = None) -> list[ReviewItem]:
        with self._lock:
            items = list(self._items.values())
        if status is not None:
            items = [i for i in items if i.status == status]
        return items


# ── Golden-set append target ─────────────────────────────────────────────────────


@runtime_checkable
class GoldenAppendTarget(Protocol):
    """Contract for appending a reviewer-approved label to a golden set."""

    def append(self, item: GoldenItem) -> None:
        """Validate and persist one new golden label."""
        ...

    def load(self) -> GoldenSet:
        """Return the current reviewed golden set (empty if none yet)."""
        ...


class JsonFileGoldenAppendTarget:
    """Append reviewed labels to a SEPARATE JSON golden file (never the seed set).

    The file holds a full :class:`GoldenSet` document. On the first append the
    file is created with the given ``version`` / ``source_document``; subsequent
    appends load, extend, re-validate, and rewrite it. Duplicate ids are rejected
    by :class:`GoldenSet` validation, so a repeated append cannot silently
    overwrite an existing label.

    The write is atomic (temp file + replace) so a crash mid-write cannot leave a
    truncated, invalid golden file.
    """

    def __init__(
        self,
        path: Path,
        *,
        version: str = "reviewed-0.1.0",
        source_document: str = "reviewed_appends",
    ) -> None:
        self._path = Path(path)
        self._version = version
        self._source_document = source_document
        self._lock = threading.RLock()

    def load(self) -> GoldenSet:
        if not self._path.exists():
            return GoldenSet(
                version=self._version,
                source_document=self._source_document,
                items=[],
            )
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        return GoldenSet.model_validate(raw)

    def append(self, item: GoldenItem) -> None:
        with self._lock:
            current = self.load()
            # Re-validate the WHOLE set with the new item so duplicate-id and
            # per-item invariants are enforced before anything is written.
            updated = GoldenSet(
                version=current.version,
                source_document=current.source_document,
                items=[*current.items, item],
            )
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(updated.model_dump(mode="json"), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self._path)
        log.info("golden_append", item_id=item.id, target=str(self._path))


# ── Enqueue inputs ──────────────────────────────────────────────────────────────


def review_item_from_answer(
    question: str,
    answer_text: str,
    spans: list[ReviewSpan],
    *,
    abstained: bool = False,
    doc_version: str | None = None,
    category: QuestionCategory | None = None,
) -> ReviewItem:
    """Build a pending :class:`ReviewItem` for a chat answer.

    ``category`` is a best-effort golden category inferred from the answer when the
    caller does not supply one (see :func:`infer_category`). The reviewer can
    correct it on an edit.
    """
    return ReviewItem(
        question=question,
        answer=answer_text,
        spans=list(spans),
        abstained=abstained,
        doc_version=doc_version,
        category=category or infer_category(spans=spans, abstained=abstained),
    )


def infer_category(*, spans: list[ReviewSpan], abstained: bool) -> QuestionCategory:
    """Best-effort golden category for a reviewed answer.

    - An abstention maps to ``not_in_doc`` (the expected-abstention golden slice).
    - Any span whose excerpt/section looks table/numeric maps to ``table``.
    - Multiple distinct source pages/sections suggest cross-section ``synthesis``.
    - Otherwise ``factual`` (single-hop fact lookup).

    This is a starting label, not a final judgement — a reviewer overrides it via
    the decision when they know better.
    """
    if abstained or not spans:
        return QuestionCategory.not_in_doc
    distinct_pages = {s.page for s in spans if s.page is not None}
    if len(distinct_pages) > 1:
        return QuestionCategory.synthesis
    joined = " ".join((s.excerpt or "") + " " + (s.section or "") for s in spans).lower()
    numeric_markers = ("%", "crore", "lakh", "revenue", "profit", "ratio", "₹", "table")
    if any(marker in joined for marker in numeric_markers):
        return QuestionCategory.table
    return QuestionCategory.factual


# ── Service ─────────────────────────────────────────────────────────────────────


class ReviewService:
    """Orchestrates the review lifecycle and the golden-set feedback loop.

    On :meth:`decide` with ``approve`` or ``edit`` the (possibly edited) answer +
    spans are converted to a :class:`GoldenItem` and appended to the golden
    target; a ``reject`` updates status only and never appends. The append is the
    key value of the milestone: a reviewer's correction becomes a new eval label.
    """

    def __init__(self, store: ReviewStore, golden_target: GoldenAppendTarget) -> None:
        self._store = store
        self._golden = golden_target

    def enqueue(self, item: ReviewItem) -> ReviewItem:
        """Add an item to the review queue in ``pending`` state."""
        self._store.add(item)
        return item

    def get(self, item_id: str) -> ReviewItem | None:
        return self._store.get(item_id)

    def list_queue(self, *, status: ReviewStatus | None = None) -> list[ReviewItem]:
        return self._store.list(status=status)

    def decide(
        self,
        item_id: str,
        *,
        decision: ReviewDecision,
        reviewer_id: str,
        edited_answer: str | None = None,
        edited_spans: list[ReviewSpan] | None = None,
        category: QuestionCategory | None = None,
        rationale: str | None = None,
    ) -> tuple[ReviewItem, GoldenItem | None]:
        """Apply a reviewer's decision; append a golden label on approve/edit.

        Returns the updated item and the appended :class:`GoldenItem` (``None`` on
        reject). Raises :class:`KeyError` if the item is unknown and
        :class:`ValueError` if the item was already decided (decisions are
        one-shot) or an edit omits its edited answer.
        """
        item = self._store.get(item_id)
        if item is None:
            raise KeyError(item_id)
        if item.status != ReviewStatus.pending:
            raise ValueError(f"Review item {item_id!r} already decided ({item.status}).")

        if decision == ReviewDecision.edit:
            if edited_answer is None or not edited_answer.strip():
                raise ValueError("An 'edit' decision requires a non-empty edited_answer.")
            item.edited_answer = edited_answer
            # An explicit edited_spans (even empty) supersedes the originals; None
            # means "keep the original spans".
            if edited_spans is not None:
                item.edited_spans = list(edited_spans)
            item.status = ReviewStatus.edited
        elif decision == ReviewDecision.approve:
            item.status = ReviewStatus.approved
        else:  # reject
            item.status = ReviewStatus.rejected

        if category is not None:
            item.category = category
        item.decision = decision
        item.reviewer_id = reviewer_id
        item.rationale = rationale
        item.decided_at = datetime.now(UTC)
        self._store.update(item)

        if decision == ReviewDecision.reject:
            return item, None

        golden = self._to_golden_item(item)
        self._golden.append(golden)
        return item, golden

    def _to_golden_item(self, item: ReviewItem) -> GoldenItem:
        """Convert an approved/edited review item into a validated golden label.

        The expected answer is the reviewer's FINAL answer (edited if present); the
        source spans are the final spans, converted to golden :class:`SourceSpan`s
        (dropping web-only spans that carry no page — the golden schema is
        document-grounded). Category is the item's (possibly reviewer-corrected)
        category; ``not_in_doc`` labels legitimately carry no spans.
        """
        spans = _to_source_spans(item.final_spans)
        category = item.category
        # Guard the golden invariant: a non-abstention label must carry >=1 span.
        # If a reviewer approved a document answer whose spans didn't survive
        # conversion, we do not fabricate — we record it as not_in_doc would be
        # wrong, so we require spans and let validation reject an inconsistent edit.
        return GoldenItem(
            id=f"reviewed-{item.id}",
            question=item.question,
            category=category,
            expected_answer=item.final_answer,
            source_spans=spans,
            notes=(
                f"Auto-appended from HITL review {item.id} "
                f"(decision={item.decision}, reviewer={item.reviewer_id})."
            ),
        )


def _to_source_spans(spans: list[ReviewSpan]) -> list[SourceSpan]:
    """Convert inline review spans to golden :class:`SourceSpan`s.

    Only spans with a resolvable page become golden source spans (the golden
    schema is 1-based page-anchored). Web-only spans carry no page and are omitted
    here — web facts are a distinct source class and are not part of the
    document-grounded golden set.
    """
    out: list[SourceSpan] = []
    for s in spans:
        if s.page is None:
            continue
        out.append(
            SourceSpan(
                page=s.page,
                section=s.section,
                excerpt=s.excerpt,
                bbox=s.bbox,
            )
        )
    return out


__all__ = [
    "ReviewStore",
    "InMemoryReviewStore",
    "GoldenAppendTarget",
    "JsonFileGoldenAppendTarget",
    "ReviewService",
    "review_item_from_answer",
    "infer_category",
]
