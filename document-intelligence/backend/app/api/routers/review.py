"""Human-in-the-loop review endpoints (Milestone 7.4).

Routes high-stakes answers / published summaries through analyst review, and
feeds approved/edited answers back into the golden set:

- ``POST /review`` — enqueue an answer/summary for review (returns the queued
  item, inline source spans included).
- ``GET /review`` — list the review queue, each item WITH its inline source spans
  for one-click verification against the source.
- ``GET /review/{id}`` — fetch one queued item (inline spans included).
- ``POST /review/{id}/decision`` — approve / edit / reject. On approve/edit the
  (possibly edited) answer + spans become a NEW golden-set label appended to the
  reviewed golden target; on reject nothing is appended.

Every route is reviewer-role authorized (deny-by-default; admins always pass) and
every decision is audited via the M7.3 audit store (who / what / when / outcome).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_golden_target, get_review_store
from app.api.errors import APIError
from app.api.security import CurrentPrincipal, authorize_role, get_audit_store
from app.core.audit import AuditAction, AuditStore
from app.core.config import Settings, get_settings
from app.models.api import (
    EnqueueReviewRequest,
    ReviewDecisionRequest,
    ReviewDecisionResponse,
    ReviewItemResponse,
    ReviewQueueResponse,
    ReviewSpanModel,
)
from app.models.eval import QuestionCategory
from app.models.review import (
    ReviewDecision,
    ReviewItem,
    ReviewKind,
    ReviewSpan,
    ReviewStatus,
)
from app.reasoning.review import (
    GoldenAppendTarget,
    ReviewService,
    ReviewStore,
    infer_category,
)

router = APIRouter(tags=["review"], prefix="/review")


def _service(store: ReviewStore, golden: GoldenAppendTarget) -> ReviewService:
    return ReviewService(store, golden)


@router.post("", response_model=ReviewItemResponse)
async def enqueue_review(
    request: EnqueueReviewRequest,
    principal: CurrentPrincipal,
    store: Annotated[ReviewStore, Depends(get_review_store)],
    golden: Annotated[GoldenAppendTarget, Depends(get_golden_target)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReviewItemResponse:
    """Route an answer/summary into the review queue (reviewer-role only)."""
    authorize_role(
        principal,
        settings.reviewer_role,
        audit=audit,
        endpoint="/review",
        action=AuditAction.review_enqueue,
    )
    spans = [_to_review_span(s) for s in request.spans]
    # An explicit category wins; otherwise infer a best-effort golden category.
    category = (
        _require_category(request.category)
        if request.category is not None
        else infer_category(spans=spans, abstained=request.abstained)
    )
    item = ReviewItem(
        kind=_parse_kind(request.kind),
        question=request.question,
        answer=request.answer,
        spans=spans,
        category=category,
        abstained=request.abstained,
        doc_version=request.doc_version,
    )
    _service(store, golden).enqueue(item)
    return _item_response(item)


@router.get("", response_model=ReviewQueueResponse)
async def list_review_queue(
    principal: CurrentPrincipal,
    store: Annotated[ReviewStore, Depends(get_review_store)],
    golden: Annotated[GoldenAppendTarget, Depends(get_golden_target)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
    settings: Annotated[Settings, Depends(get_settings)],
    status: str | None = None,
) -> ReviewQueueResponse:
    """List the review queue with inline source spans (reviewer-role only)."""
    authorize_role(
        principal,
        settings.reviewer_role,
        audit=audit,
        endpoint="/review",
        action=AuditAction.review_list,
    )
    status_filter = _parse_status(status) if status is not None else None
    items = _service(store, golden).list_queue(status=status_filter)
    return ReviewQueueResponse(items=[_item_response(i) for i in items])


@router.get("/{item_id}", response_model=ReviewItemResponse)
async def get_review_item(
    item_id: str,
    principal: CurrentPrincipal,
    store: Annotated[ReviewStore, Depends(get_review_store)],
    golden: Annotated[GoldenAppendTarget, Depends(get_golden_target)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReviewItemResponse:
    """Fetch one queued item with inline source spans (reviewer-role only)."""
    authorize_role(
        principal,
        settings.reviewer_role,
        audit=audit,
        endpoint=f"/review/{item_id}",
        action=AuditAction.review_view,
    )
    item = _service(store, golden).get(item_id)
    if item is None:
        raise APIError(404, "review_item_not_found", f"No review item with id {item_id!r}.")
    return _item_response(item)


@router.post("/{item_id}/decision", response_model=ReviewDecisionResponse)
async def decide_review_item(
    item_id: str,
    request: ReviewDecisionRequest,
    principal: CurrentPrincipal,
    store: Annotated[ReviewStore, Depends(get_review_store)],
    golden: Annotated[GoldenAppendTarget, Depends(get_golden_target)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ReviewDecisionResponse:
    """Approve / edit / reject a queued item; append a golden label on approve/edit.

    Reviewer-role authorized and audited. On approve/edit the (possibly edited)
    answer + source spans are appended to the reviewed golden set — the review
    loop's core value — and the appended label's id is returned; on reject nothing
    is appended.
    """
    authorize_role(
        principal,
        settings.reviewer_role,
        audit=audit,
        endpoint=f"/review/{item_id}/decision",
        action=AuditAction.review_decision,
    )
    decision = _parse_decision(request.decision)
    service = _service(store, golden)
    try:
        item, appended = service.decide(
            item_id,
            decision=decision,
            reviewer_id=principal.principal_id,
            edited_answer=request.edited_answer,
            edited_spans=(
                [_to_review_span(s) for s in request.edited_spans]
                if request.edited_spans is not None
                else None
            ),
            category=(
                _require_category(request.category) if request.category is not None else None
            ),
            rationale=request.rationale,
        )
    except KeyError:
        raise APIError(
            404, "review_item_not_found", f"No review item with id {item_id!r}."
        ) from None
    except ValueError as exc:
        raise APIError(409, "review_conflict", str(exc)) from exc

    return ReviewDecisionResponse(
        item=_item_response(item),
        golden_item_id=appended.id if appended is not None else None,
        golden_appended=appended is not None,
    )


# ── Parsing / projection helpers ────────────────────────────────────────────────


def _parse_kind(value: str) -> ReviewKind:
    try:
        return ReviewKind(value)
    except ValueError:
        raise APIError(422, "invalid_kind", f"Unknown review kind {value!r}.") from None


def _parse_status(value: str) -> ReviewStatus:
    try:
        return ReviewStatus(value)
    except ValueError:
        raise APIError(422, "invalid_status", f"Unknown review status {value!r}.") from None


def _parse_decision(value: str) -> ReviewDecision:
    try:
        return ReviewDecision(value)
    except ValueError:
        raise APIError(422, "invalid_decision", f"Unknown review decision {value!r}.") from None


def _require_category(value: str) -> QuestionCategory:
    try:
        return QuestionCategory(value)
    except ValueError:
        raise APIError(422, "invalid_category", f"Unknown question category {value!r}.") from None


def _to_review_span(s: ReviewSpanModel) -> ReviewSpan:
    return ReviewSpan(
        chunk_id=s.chunk_id,
        source_class=s.source_class,
        page=s.page,
        section=s.section,
        excerpt=s.excerpt,
        bbox=s.bbox,
        url=s.url,
    )


def _span_model(s: ReviewSpan) -> ReviewSpanModel:
    return ReviewSpanModel(
        chunk_id=s.chunk_id,
        source_class=s.source_class,
        page=s.page,
        section=s.section,
        excerpt=s.excerpt,
        bbox=s.bbox,
        url=s.url,
    )


def _item_response(item: ReviewItem) -> ReviewItemResponse:
    return ReviewItemResponse(
        id=item.id,
        kind=item.kind.value,
        question=item.question,
        answer=item.answer,
        spans=[_span_model(s) for s in item.spans],
        category=item.category.value,
        abstained=item.abstained,
        doc_version=item.doc_version,
        status=item.status.value,
        reviewer_id=item.reviewer_id,
        decision=item.decision.value if item.decision is not None else None,
        rationale=item.rationale,
        edited_answer=item.edited_answer,
        edited_spans=(
            [_span_model(s) for s in item.edited_spans] if item.edited_spans is not None else None
        ),
    )


__all__ = ["router"]
