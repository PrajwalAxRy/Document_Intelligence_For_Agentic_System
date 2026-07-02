"""Pydantic v2 models for multi-turn chat conversations (Milestone 5.2).

A conversation is a persisted, ordered sequence of turns scoped to exactly one
document version. Scoping is a hard invariant: a session bound to
``doc_version`` A can only ever chat about A — its messages never leak into a
session bound to B. This mirrors the audit posture of the rest of the system:
every turn (and every citation on it) is traceable to a source document version.

- :class:`MessageRole` — who authored a turn (analyst ``user`` vs the ``assistant``).
- :class:`Message` — one turn: role, content, the citations the assistant
  attached (empty for user turns and for abstentions), an ``abstained`` flag so
  abstention stays a first-class, inspectable outcome in history, and a
  UTC timestamp.
- :class:`Conversation` — the session record: a stable id, its ``doc_version``
  scope, created/updated timestamps, and the ordered message list.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from app.models.grounding import Citation, SourceClass


def _utcnow() -> datetime:
    """UTC now — a module-level helper so tests can monkeypatch a fixed clock."""
    return datetime.now(UTC)


class MessageRole(StrEnum):
    """Author of a conversation turn."""

    user = "user"
    assistant = "assistant"


class Message(BaseModel):
    """A single turn in a conversation.

    Assistant turns carry the grounded answer's citations (each with its
    ``source_class`` so web facts stay a distinct class) and an ``abstained``
    flag. User turns carry neither. ``timestamp`` is UTC.
    """

    role: MessageRole
    content: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = Field(
        default=False,
        description="True when the assistant abstained on this turn (I don't know).",
    )
    timestamp: datetime = Field(default_factory=_utcnow)

    @property
    def source_classes(self) -> list[SourceClass]:
        """Distinct source classes among this turn's citations (document/web)."""
        return sorted({c.source_class for c in self.citations}, key=lambda s: s.value)


class Conversation(BaseModel):
    """A multi-turn chat session scoped to one document version.

    ``doc_version`` is the scope: the session may only ever be answered against
    this version, and its history is never visible to a session bound to another
    version. ``messages`` is the ordered turn log; ``updated_at`` advances on
    every appended turn.
    """

    conversation_id: str
    doc_version: str = Field(description="Version this session is bound to (hard scope).")
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
    messages: list[Message] = Field(default_factory=list)

    @property
    def turn_count(self) -> int:
        """Number of turns (user + assistant messages) recorded so far."""
        return len(self.messages)


__all__ = ["MessageRole", "Message", "Conversation"]
