"""Access audit log (Milestone 7.3).

Every access to a confidential RHP — allowed or denied — is recorded here: WHO
(principal id), WHAT (endpoint, action, document id/version, source ref), WHEN
(UTC timestamp), and the OUTCOME (allowed / denied, with a machine reason).

Two sinks receive every event:

- a **structured log line** (built on the existing structlog config,
  :mod:`app.core.logging`) so events flow to a log aggregator; and
- a queryable :class:`AuditStore` (in-memory default; a Postgres-backed store is
  the documented, infra-dependent swap — see :class:`InMemoryAuditStore`).

Records carry only ids, refs, and enum values — never a bearer token, never raw
document text. Values are defensively scrubbed via
:func:`app.core.redaction.scrub` before logging, so a mistake degrades to a
fingerprint/preview rather than a confidentiality breach.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.core.redaction import scrub

log = get_logger("app.audit")


class AuditOutcome(StrEnum):
    """The disposition of an access attempt."""

    allowed = "allowed"
    denied = "denied"


class AuditAction(StrEnum):
    """The high-level action a request performed (or attempted)."""

    view_summary = "view_summary"
    chat = "chat"
    session_create = "session_create"
    session_chat = "session_chat"
    resolve_source = "resolve_source"
    authenticate = "authenticate"
    review_enqueue = "review_enqueue"
    review_list = "review_list"
    review_view = "review_view"
    review_decision = "review_decision"


def _utcnow() -> datetime:
    return datetime.now(UTC)


class AuditEvent(BaseModel):
    """One immutable audit record: who did what to which document, when, outcome.

    Contains only ids/refs/enums — no credential material, no raw document text.
    The ``reason`` is a short machine label (e.g. ``"out_of_scope"``), not free
    document content.
    """

    timestamp: datetime = Field(default_factory=_utcnow)
    principal_id: str
    endpoint: str
    action: AuditAction
    outcome: AuditOutcome
    doc_id: str | None = None
    doc_version: str | None = None
    source_ref: str | None = None
    reason: str | None = None

    def log_fields(self) -> dict[str, object]:
        """Flatten into scrubbed structlog kwargs (ids/refs/enums only)."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "principal_id": scrub(self.principal_id),
            "endpoint": scrub(self.endpoint),
            "action": self.action.value,
            "outcome": self.outcome.value,
            "doc_id": scrub(self.doc_id) if self.doc_id else None,
            "doc_version": scrub(self.doc_version) if self.doc_version else None,
            "source_ref": scrub(self.source_ref) if self.source_ref else None,
            "reason": scrub(self.reason) if self.reason else None,
        }


@runtime_checkable
class AuditStore(Protocol):
    """Contract for audit persistence (swappable: in-memory ↔ Postgres)."""

    def record(self, event: AuditEvent) -> None:
        """Persist one audit event."""
        ...

    def query(
        self,
        *,
        principal_id: str | None = None,
        doc_id: str | None = None,
        outcome: AuditOutcome | None = None,
    ) -> list[AuditEvent]:
        """Return recorded events, optionally filtered (newest-last order)."""
        ...


class InMemoryAuditStore:
    """Thread-safe, in-process :class:`AuditStore` for dev / tests.

    Backed by a list under a lock. Sufficient for the single-process API and the
    hermetic test suite; not durable across restarts. A Postgres-backed store (an
    append-only ``audit_events`` table indexed by principal + doc + timestamp) is
    the infra-dependent follow-up and is a single dependency-override away, like
    the document / conversation stores.
    """

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.RLock()

    def record(self, event: AuditEvent) -> None:
        with self._lock:
            self._events.append(event)

    def query(
        self,
        *,
        principal_id: str | None = None,
        doc_id: str | None = None,
        outcome: AuditOutcome | None = None,
    ) -> list[AuditEvent]:
        with self._lock:
            events: Iterable[AuditEvent] = list(self._events)
        return [
            e
            for e in events
            if (principal_id is None or e.principal_id == principal_id)
            and (doc_id is None or e.doc_id == doc_id)
            and (outcome is None or e.outcome == outcome)
        ]


def emit_audit(store: AuditStore, event: AuditEvent) -> None:
    """Record an event to BOTH sinks: the queryable store and the structured log.

    This is the single choke point every access path calls, so no allowed/denied
    access can be made without leaving an auditable trail.
    """
    store.record(event)
    log.info("audit", **event.log_fields())


__all__ = [
    "AuditOutcome",
    "AuditAction",
    "AuditEvent",
    "AuditStore",
    "InMemoryAuditStore",
    "emit_audit",
]
