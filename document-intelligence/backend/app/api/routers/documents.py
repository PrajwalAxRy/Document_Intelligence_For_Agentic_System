"""Document ingest + summary endpoints (Milestone 5.1).

``POST /documents`` accepts either a multipart file upload or a JSON body
referencing a server-visible path, runs the minimal-but-real ingestion path
(:mod:`app.ingestion.service`), and returns the content-addressed version and
page count. Re-ingesting identical bytes is idempotent and returns the same
version.

``GET /documents/{doc_id}/summary`` returns the executive summary for a
document's latest version, or a clear 409 when the document has not been
summarized yet (summaries are produced by a later pipeline stage).
"""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import (
    SummaryBuilder,
    get_document_store,
    get_summary_builder,
)
from app.api.errors import APIError
from app.api.security import CurrentPrincipal, authorize_document, get_audit_store
from app.core.audit import AuditAction, AuditStore
from app.ingestion.service import _content_version, ingest_document
from app.ingestion.store import DocumentStore
from app.models.api import (
    IngestRequest,
    IngestResponse,
    SummaryClaim,
    SummaryResponse,
    SummarySection,
)
from app.models.summaries import ExecutiveSummary

router = APIRouter(tags=["documents"])


@router.post("/documents", response_model=IngestResponse)
async def ingest(
    request: Request,
    principal: CurrentPrincipal,
    store: Annotated[DocumentStore, Depends(get_document_store)],
) -> IngestResponse:
    """Ingest a document by multipart file upload or a JSON path reference.

    Branching on the request content-type lets one endpoint accept both an
    uploaded file (``multipart/form-data`` with a ``file`` part) and a
    server-visible path (JSON body ``{"path": ...}``) without FastAPI forcing a
    single body style.
    """
    raw, filename = await _read_input(request)

    # Detect an idempotent hit by checking existence before the service call that
    # would otherwise create the version.
    idempotent_hit = store.exists(_content_version(raw))

    try:
        _, stored = ingest_document(raw, filename, store)
    except ValueError as exc:
        raise APIError(400, "invalid_document", str(exc)) from exc

    return IngestResponse(
        doc_id=stored.doc_id,
        doc_version=stored.doc_version,
        filename=stored.filename,
        parser=stored.parser,
        total_pages=stored.total_pages,
        idempotent_hit=idempotent_hit,
    )


async def _read_input(request: Request) -> tuple[bytes, str]:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            raise APIError(400, "no_input", "Multipart request is missing a 'file' part.")
        raw = await upload.read()
        return raw, upload.filename or "upload"

    body_bytes = await request.body()
    if not body_bytes:
        raise APIError(400, "no_input", "Provide either a file upload or a JSON body with a path.")
    try:
        payload = json.loads(body_bytes)
        parsed = IngestRequest.model_validate(payload)
    except (json.JSONDecodeError, ValueError) as exc:
        raise APIError(400, "no_input", f"Invalid ingest body: {exc}") from exc
    try:
        with open(parsed.path, "rb") as fh:  # noqa: PTH123 - stdlib open is fine here
            raw = fh.read()
    except OSError as exc:
        raise APIError(400, "unreadable_path", f"Cannot read {parsed.path!r}: {exc}") from exc
    filename = parsed.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    return raw, filename


@router.get("/documents/{doc_id}/summary", response_model=SummaryResponse)
async def get_summary(
    doc_id: str,
    principal: CurrentPrincipal,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    builder: Annotated[SummaryBuilder, Depends(get_summary_builder)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
) -> SummaryResponse:
    """Return the executive summary for a document's latest version.

    Enforces per-document scope: a principal without ``doc_id`` in scope is
    refused with 403 (audited) before any summary is built or leaked.
    """
    # Resolve first so the audit record carries the concrete doc_version, but
    # authorize BEFORE revealing existence: an out-of-scope caller gets 403
    # whether or not the document exists (deny-by-default, no existence leak).
    stored = store.get_latest(doc_id)
    authorize_document(
        principal,
        doc_id,
        audit=audit,
        endpoint=f"/documents/{doc_id}/summary",
        action=AuditAction.view_summary,
        doc_version=stored.doc_version if stored is not None else None,
    )

    if stored is None:
        raise APIError(404, "document_not_found", f"No document with id {doc_id!r}.")

    summary = builder(stored)
    if summary is None:
        raise APIError(
            409,
            "not_summarized",
            f"Document {doc_id!r} has been ingested but not yet summarized.",
        )
    return _to_summary_response(summary)


def _to_summary_response(summary: ExecutiveSummary) -> SummaryResponse:
    return SummaryResponse(
        doc_version=summary.doc_version,
        text=summary.text,
        sections=[
            SummarySection(
                title=s.title,
                text=s.text,
                cited_claims=[_claim(c) for c in s.cited_claims],
                source_node_ids=list(s.source_node_ids),
            )
            for s in summary.sections
        ],
        cited_claims=[_claim(c) for c in summary.cited_claims],
        citation_coverage=summary.citation_coverage,
    )


def _claim(c: object) -> SummaryClaim:
    return SummaryClaim(
        text=getattr(c, "text", ""),
        page=getattr(c, "page", None),
        section=getattr(c, "section", None),
        excerpt=getattr(c, "excerpt", None),
    )


__all__ = ["router"]
