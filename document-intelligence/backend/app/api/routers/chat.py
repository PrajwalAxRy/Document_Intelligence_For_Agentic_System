"""Chat endpoint (Milestone 5.1).

``POST /chat`` answers one analyst question scoped to a document version via the
Part B agent (:mod:`app.reasoning.agent`). The response is a grounded, cited
answer object: a citations array where every citation carries resolvable
provenance and a ``source_class`` (document vs web), plus a first-class
``abstained`` flag. Web-sourced citations stay a distinct class and never
masquerade as document facts.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import AgentRunner, get_agent_runner, get_document_store
from app.api.errors import APIError
from app.api.security import CurrentPrincipal, authorize_document, get_audit_store
from app.core.audit import AuditAction, AuditStore
from app.core.tracing import request_trace, trace_from_agent_answer
from app.ingestion.store import DocumentStore
from app.models.agent import AgentAnswer
from app.models.api import ChatCitation, ChatRequest, ChatResponse
from app.models.grounding import Citation

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    principal: CurrentPrincipal,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    runner: Annotated[AgentRunner, Depends(get_agent_runner)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
) -> ChatResponse:
    """Answer a question about a document version with grounded, cited output.

    Enforces per-document scope: the request's ``doc_version`` is resolved to its
    logical ``doc_id`` and checked against the principal's scope (deny-by-default,
    audited) before the agent runs — so a caller cannot query a document outside
    their grant, and cannot probe existence of an out-of-scope version.

    Wrapped in a :func:`request_trace` so each request emits one structured trace
    log line (retrieval/tool provenance, citation coverage, abstention,
    flagged-numeric, latency) and folds its quality signals into the metrics
    registry that backs ``/metrics``.
    """
    with request_trace("chat") as trace:
        stored = store.get_by_version(request.doc_version)
        if stored is None:
            raise APIError(
                404,
                "version_not_found",
                f"No ingested document version {request.doc_version!r}.",
            )

        authorize_document(
            principal,
            stored.doc_id,
            audit=audit,
            endpoint="/chat",
            action=AuditAction.chat,
            doc_version=stored.doc_version,
        )

        answer = runner(request.question, stored)
        trace_from_agent_answer(trace, answer)
        return _to_chat_response(request.question, answer)


def _to_chat_response(question: str, answer: AgentAnswer) -> ChatResponse:
    citations = [_citation(c) for c in answer.citations]
    source_classes = sorted({c.source_class for c in answer.citations}, key=lambda s: s.value)
    return ChatResponse(
        question=question,
        answer=answer.answer_text,
        abstained=answer.abstained,
        citations=citations,
        source_classes=source_classes,
        tool_calls_used=answer.tool_calls_used,
        budget_exceeded=answer.budget_exceeded,
        versions=answer.version_manifest,
    )


def _citation(c: Citation) -> ChatCitation:
    return ChatCitation(
        chunk_id=c.chunk_id,
        source_class=c.source_class,
        page_start=c.page_start,
        page_end=c.page_end,
        section=c.section,
        section_path=c.section_path,
        bbox=c.bbox,
        excerpt=c.excerpt,
        url=c.url,
    )


__all__ = ["router"]
