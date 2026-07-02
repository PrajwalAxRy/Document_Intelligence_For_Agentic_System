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
    get_citation_resolver,
    get_document_store,
)
from app.api.errors import APIError
from app.ingestion.store import DocumentStore
from app.models.api import SourceResponse
from app.models.grounding import SourceClass

router = APIRouter(tags=["sources"])


@router.get("/sources/{ref}", response_model=SourceResponse)
async def resolve_source(
    ref: str,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    resolver: Annotated[CitationResolver, Depends(get_citation_resolver)],
) -> SourceResponse:
    """Resolve a citation ref to its provenance."""
    if ref.startswith("web-"):
        # Web citations carry their URL on the answer's citation object, not in
        # the document store. We surface the class so the viewer renders it as a
        # distinct web source rather than a (non-existent) document location.
        return SourceResponse(ref=ref, source_class=SourceClass.web)

    citation = resolver(ref, store)
    if citation is None:
        raise APIError(404, "source_not_found", f"No source resolves for ref {ref!r}.")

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


__all__ = ["router"]
