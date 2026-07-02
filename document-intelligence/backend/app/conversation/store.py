"""Conversation store interface + a thread-safe in-memory default (Milestone 5.2).

Multi-turn chat persists sessions through a :class:`ConversationStore`, exactly
mirroring the :class:`~app.ingestion.store.DocumentStore` pattern. Only an
in-memory implementation ships here; a **Postgres-backed store** (a
``conversations`` / ``messages`` schema keyed by ``conversation_id`` with the
``doc_version`` scope column) is the infra-dependent follow-up — deliberately OUT
of scope for this milestone because it needs a live database. The interface makes
that swap a single dependency-override, like the parser / reranker / LLM / doc
providers.

Invariants enforced here:

- **Per-session document scoping.** A conversation is created bound to one
  ``doc_version`` and is never re-pointed: :meth:`ConversationStore.create` fixes
  the scope, and callers always answer a turn against the session's own bound
  version (see the sessions router). A session bound to version A can therefore
  never accumulate turns about version B.
- **Ordered, append-only history.** Turns are appended in order and read back in
  order; ``updated_at`` advances on every append.
"""

from __future__ import annotations

import threading
import uuid
from typing import Protocol, runtime_checkable

from app.models.conversation import Conversation, Message


@runtime_checkable
class ConversationStore(Protocol):
    """Contract for conversation persistence (swappable: in-memory ↔ Postgres)."""

    def create(self, doc_version: str) -> Conversation:
        """Create and persist a new session bound to ``doc_version``."""
        ...

    def get(self, conversation_id: str) -> Conversation | None:
        """Return the session by id, if any."""
        ...

    def append(self, conversation_id: str, message: Message) -> Conversation:
        """Append one turn to a session and return the updated conversation."""
        ...

    def history(self, conversation_id: str) -> list[Message]:
        """Return the ordered turn log for a session (empty for a new session)."""
        ...


class InMemoryConversationStore:
    """Thread-safe, in-process :class:`ConversationStore` for dev / tests.

    Backed by a dict under a lock. Sufficient for the single-process API and the
    hermetic test suite; not durable across restarts (that is the Postgres
    store's job — the infra-dependent follow-up).
    """

    def __init__(self) -> None:
        self._by_id: dict[str, Conversation] = {}
        self._lock = threading.RLock()

    def create(self, doc_version: str) -> Conversation:
        conversation = Conversation(
            conversation_id=f"conv-{uuid.uuid4().hex}",
            doc_version=doc_version,
        )
        with self._lock:
            self._by_id[conversation.conversation_id] = conversation
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            return self._by_id.get(conversation_id)

    def append(self, conversation_id: str, message: Message) -> Conversation:
        with self._lock:
            conversation = self._by_id.get(conversation_id)
            if conversation is None:
                raise KeyError(conversation_id)
            conversation.messages.append(message)
            from app.models.conversation import _utcnow

            conversation.updated_at = _utcnow()
            return conversation

    def history(self, conversation_id: str) -> list[Message]:
        with self._lock:
            conversation = self._by_id.get(conversation_id)
            if conversation is None:
                raise KeyError(conversation_id)
            return list(conversation.messages)


__all__ = [
    "ConversationStore",
    "InMemoryConversationStore",
]
