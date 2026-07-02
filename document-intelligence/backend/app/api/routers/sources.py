"""Source-resolution endpoint (Milestone 5.1).

``GET /sources/{ref}`` turns a citation reference into resolvable provenance —
the backend of the citation viewer. Document refs (chunk ids) resolve to
page/section/bbox/excerpt; web refs (``web-*``) resolve to the web source class
(URL supplied by the client-held citation, since web provenance is not stored
document-side). A ref that resolves to nothing is a clear 404.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import (
    CitationResolver,
    chunks_for,
    get_citation_resolver,
    get_document_store,
)
from app.api.errors import APIError
from app.api.security import (
    CurrentPrincipal,
    ScopedDocumentStore,
    get_audit_store,
)
from app.core.audit import AuditAction, AuditEvent, AuditOutcome, AuditStore, emit_audit
from app.ingestion.store import DocumentStore
from app.models.api import SourceResponse
from app.models.grounding import SourceClass

router = APIRouter(tags=["sources"])


@router.get("/sources/{ref}", response_model=SourceResponse)
async def resolve_source(
    ref: str,
    principal: CurrentPrincipal,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    resolver: Annotated[CitationResolver, Depends(get_citation_resolver)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
) -> SourceResponse:
    """Resolve a citation ref to its provenance, scoped to the principal.

    Per-document scope is enforced here too: a document ref (chunk id) only
    resolves if the chunk belongs to a document in the principal's scope. Refs
    outside scope resolve to a 404 (not a 403) so an out-of-scope document's
    existence cannot be probed by ref-guessing — the outcome is audited either
    way. Web refs carry no document provenance and are always resolvable.
    """
    if ref.startswith("web-"):
        # Web citations carry their URL on the answer's citation object, not in
        # the document store. We surface the class so the viewer renders it as a
        # distinct web source rather than a (non-existent) document location.
        _audit_source(audit, principal, ref, AuditOutcome.allowed, doc_id=None)
        return SourceResponse(ref=ref, source_class=SourceClass.web)

    # Restrict resolution to the documents the principal may access, so a ref for
    # an out-of-scope document never resolves and its provenance never leaks.
    scoped = ScopedDocumentStore(store, principal)
    owning_doc_id = _owning_doc_id(scoped, ref)

    citation = resolver(ref, scoped)
    if citation is None:
        _audit_source(audit, principal, ref, AuditOutcome.denied, doc_id=owning_doc_id)
        raise APIError(404, "source_not_found", f"No source resolves for ref {ref!r}.")

    _audit_source(audit, principal, ref, AuditOutcome.allowed, doc_id=owning_doc_id)
    return SourceResponse(
        ref=ref,
        source_class=citation.source_class,
        doc_version=None,
        page_start=citation.page_start,
        page_end=citation.page_end,
        section=citation.section,
        section_path=citation.section_path,
        bbox=citation.bbox,
        excerpt=citation.excerpt,
        url=citation.url,
    )


def _owning_doc_id(scoped: ScopedDocumentStore, ref: str) -> str | None:
    """Return the doc_id owning ``ref`` among in-scope documents, if resolvable.

    Only used to enrich the audit record (which document the ref belonged to).
    The scan is over the already-scope-filtered store, so it never reveals an
    out-of-scope document.
    """
    for stored in scoped.iter_scoped():
        for chunk in chunks_for(stored):
            if chunk.chunk_id == ref:
                return stored.doc_id
    return None


def _audit_source(
    audit: AuditStore,
    principal: CurrentPrincipal,
    ref: str,
    outcome: AuditOutcome,
    *,
    doc_id: str | None,
) -> None:
    emit_audit(
        audit,
        AuditEvent(
            principal_id=principal.principal_id,
            endpoint=f"/sources/{ref}",
            action=AuditAction.resolve_source,
            outcome=outcome,
            doc_id=doc_id,
            source_ref=ref,
            reason=None if outcome == AuditOutcome.allowed else "unresolved_or_out_of_scope",
        ),
    )


__all__ = ["router"]
