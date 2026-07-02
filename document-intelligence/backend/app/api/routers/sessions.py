"""Multi-turn conversation + streaming endpoints (Milestone 5.2).

Builds on the stateless M5.1 ``POST /chat`` with a session layer:

- ``POST /sessions`` — open a session bound to a document version (hard scope).
- ``GET /sessions/{id}`` — session metadata (scope, turn count).
- ``GET /sessions/{id}/history`` — the ordered turn log, citations included.
- ``POST /sessions/{id}/chat`` — a multi-turn turn: prior history is handed to
  the agent so turn N can reference turns 1..N-1, and both the user turn and the
  grounded assistant turn are persisted.
- ``POST /sessions/{id}/chat/stream`` — the same turn, streamed as SSE:
  incremental ``token`` events, one terminal ``final`` event carrying the
  citations payload (each with ``source_class``) plus the first-class
  ``abstained`` flag, then a ``done`` sentinel. The assembled turn is persisted
  after the stream completes.

Every assistant turn is scoped to the session's ``doc_version``; abstention stays
a first-class outcome (streamed with an empty citation set, never fabricated).
Web-sourced citations remain a distinct ``source_class`` throughout.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from starlette.responses import StreamingResponse

from app.api.dependencies import (
    SessionAgentRunner,
    get_conversation_store,
    get_document_store,
    get_session_agent_runner,
)
from app.api.errors import APIError
from app.conversation.store import ConversationStore
from app.conversation.streaming import sse_events
from app.ingestion.store import DocumentStore, StoredDocument
from app.models.agent import AgentAnswer
from app.models.api import (
    ChatCitation,
    ChatResponse,
    CreateSessionRequest,
    SessionChatRequest,
    SessionHistoryResponse,
    SessionMessage,
    SessionResponse,
)
from app.models.conversation import Conversation, Message, MessageRole
from app.models.grounding import Citation

router = APIRouter(tags=["sessions"])


@router.post("/sessions", response_model=SessionResponse)
async def create_session(
    request: CreateSessionRequest,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
) -> SessionResponse:
    """Open a chat session bound to an ingested document version."""
    if store.get_by_version(request.doc_version) is None:
        raise APIError(
            404,
            "version_not_found",
            f"No ingested document version {request.doc_version!r}.",
        )
    conversation = conversations.create(request.doc_version)
    return _session_response(conversation)


@router.get("/sessions/{conversation_id}", response_model=SessionResponse)
async def get_session(
    conversation_id: str,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
) -> SessionResponse:
    """Return a session's metadata (scope + turn count)."""
    conversation = _require_session(conversations, conversation_id)
    return _session_response(conversation)


@router.get("/sessions/{conversation_id}/history", response_model=SessionHistoryResponse)
async def get_history(
    conversation_id: str,
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
) -> SessionHistoryResponse:
    """Return the ordered turn log for a session."""
    conversation = _require_session(conversations, conversation_id)
    return SessionHistoryResponse(
        conversation_id=conversation.conversation_id,
        doc_version=conversation.doc_version,
        messages=[_session_message(m) for m in conversation.messages],
    )


@router.post("/sessions/{conversation_id}/chat", response_model=ChatResponse)
async def session_chat(
    conversation_id: str,
    request: SessionChatRequest,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    runner: Annotated[SessionAgentRunner, Depends(get_session_agent_runner)],
) -> ChatResponse:
    """Answer a follow-up within a session, retaining and persisting context."""
    conversation, stored = _resolve_turn(conversations, store, conversation_id)
    answer = _run_turn(conversations, conversation, stored, request.question, runner)
    return _to_chat_response(request.question, answer)


@router.post("/sessions/{conversation_id}/chat/stream")
async def session_chat_stream(
    conversation_id: str,
    request: SessionChatRequest,
    store: Annotated[DocumentStore, Depends(get_document_store)],
    conversations: Annotated[ConversationStore, Depends(get_conversation_store)],
    runner: Annotated[SessionAgentRunner, Depends(get_session_agent_runner)],
) -> StreamingResponse:
    """Answer a follow-up as a streamed SSE response, then persist the turn.

    The agent produces the grounded answer up front (history-aware); we then emit
    it as incremental ``token`` events followed by a terminal ``final`` event
    (citations + abstention) and a ``done`` sentinel. The turn is persisted before
    the response body is returned, so a consumer that reads history immediately
    after the stream sees the completed turn.
    """
    conversation, stored = _resolve_turn(conversations, store, conversation_id)
    # Compute + persist the turn up front so the answer is deterministic and
    # history is consistent; then stream the already-grounded answer.
    answer = _run_turn(conversations, conversation, stored, request.question, runner)
    return StreamingResponse(
        sse_events(answer),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Shared turn logic ───────────────────────────────────────────────────────────


def _resolve_turn(
    conversations: ConversationStore,
    store: DocumentStore,
    conversation_id: str,
) -> tuple[Conversation, StoredDocument]:
    """Load the session and its scoped document version, or raise a structured error."""
    conversation = _require_session(conversations, conversation_id)
    stored = store.get_by_version(conversation.doc_version)
    if stored is None:
        # The version the session is bound to is no longer resolvable.
        raise APIError(
            404,
            "version_not_found",
            f"Session {conversation_id!r} is bound to version "
            f"{conversation.doc_version!r}, which is no longer available.",
        )
    return conversation, stored


def _run_turn(
    conversations: ConversationStore,
    conversation: Conversation,
    stored: StoredDocument,
    question: str,
    runner: SessionAgentRunner,
) -> AgentAnswer:
    """Persist the user turn, run the history-aware agent, persist the answer turn.

    The prior history is captured BEFORE the current user turn is appended, so the
    agent receives turns 1..N-1 as context for turn N (never the just-asked
    question echoed back).
    """
    prior_history = list(conversation.messages)
    conversations.append(
        conversation.conversation_id,
        Message(role=MessageRole.user, content=question),
    )
    answer = runner(question, stored, prior_history)
    conversations.append(
        conversation.conversation_id,
        Message(
            role=MessageRole.assistant,
            content=answer.answer_text,
            citations=[] if answer.abstained else list(answer.citations),
            abstained=answer.abstained,
        ),
    )
    return answer


def _require_session(conversations: ConversationStore, conversation_id: str) -> Conversation:
    conversation = conversations.get(conversation_id)
    if conversation is None:
        raise APIError(404, "session_not_found", f"No session with id {conversation_id!r}.")
    return conversation


# ── Projections ─────────────────────────────────────────────────────────────────


def _session_response(conversation: Conversation) -> SessionResponse:
    return SessionResponse(
        conversation_id=conversation.conversation_id,
        doc_version=conversation.doc_version,
        turn_count=conversation.turn_count,
    )


def _session_message(message: Message) -> SessionMessage:
    return SessionMessage(
        role=message.role.value,
        content=message.content,
        abstained=message.abstained,
        citations=[_chat_citation(c) for c in message.citations],
        source_classes=message.source_classes,
    )


def _to_chat_response(question: str, answer: AgentAnswer) -> ChatResponse:
    citations = [_chat_citation(c) for c in answer.citations]
    source_classes = sorted({c.source_class for c in answer.citations}, key=lambda s: s.value)
    return ChatResponse(
        question=question,
        answer=answer.answer_text,
        abstained=answer.abstained,
        citations=citations,
        source_classes=source_classes,
        tool_calls_used=answer.tool_calls_used,
        budget_exceeded=answer.budget_exceeded,
    )


def _chat_citation(c: Citation) -> ChatCitation:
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
