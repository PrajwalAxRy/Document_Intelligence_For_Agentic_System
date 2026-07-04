"""Document store interface + a thread-safe in-memory default (Milestone 5.1).

The API layer persists and resolves document versions through a
:class:`DocumentStore`. Only an in-memory implementation ships here; a
Postgres-backed store (documents / versions / provenance tables per the planned
schema) is the infra-dependent follow-up — deliberately OUT of scope for this
milestone because it needs a live database. The interface makes that swap a
single dependency-override, exactly like the parser / reranker / LLM providers.

A stored version bundles the raw bytes, the parsed document, and (optionally) a
pre-computed summary store, all keyed by a content-addressed ``doc_version`` so
ingestion is idempotent: identical bytes always resolve to the same version.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from app.models.document import ParsedDocument
from app.models.parse_qa import ParseQAReport
from app.models.summaries import ExecutiveSummary, HierarchicalSummaryStore


@dataclass
class StoredDocument:
    """One persisted document version and its derived artifacts.

    ``summary_store`` / ``executive_summary`` are populated by later pipeline
    stages (Milestone 2.4 / 4.3); when absent, the summary endpoint reports that
    the document has not been summarized yet rather than fabricating one.

    ``parse_qa_report`` is the mandatory Parse QA gate verdict (Milestone 1.4),
    attached at ingest before indexing. ``needs_review`` mirrors the report's
    disposition (gate failure and/or any flagged page) as a top-level flag so
    downstream stages / the review queue can gate on it without re-deriving it.

    ``indexable`` is the HARD ingest→index gate: it is ``False`` when the Parse QA
    gate hard-failed under the block-on-fail policy, and the indexing entrypoint
    (:func:`app.indexing.qdrant.guard_indexable`) REFUSES to index chunks from a
    version so marked. This is what makes the gate actually block indexing rather
    than block only by accident. ``needs_review`` (warnings) does NOT clear
    ``indexable``: a page flagged for human review is still indexable; only a hard
    gate failure is not.
    """

    doc_id: str
    doc_version: str
    filename: str
    parser: str
    total_pages: int
    raw: bytes
    parsed: ParsedDocument
    parse_qa_report: ParseQAReport | None = None
    needs_review: bool = False
    indexable: bool = True
    summary_store: HierarchicalSummaryStore | None = None
    executive_summary: ExecutiveSummary | None = None
    metadata: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class DocumentStore(Protocol):
    """Contract for document persistence (swappable: in-memory ↔ Postgres)."""

    def get_by_version(self, doc_version: str) -> StoredDocument | None:
        """Return the stored document for a content-addressed version, if any."""
        ...

    def get_latest(self, doc_id: str) -> StoredDocument | None:
        """Return the most recently ingested version of a logical document."""
        ...

    def put(self, stored: StoredDocument) -> None:
        """Persist (or overwrite) a document version."""
        ...

    def exists(self, doc_version: str) -> bool:
        """Whether a version has already been ingested (idempotency check)."""
        ...

    def iter_all(self) -> list[StoredDocument]:
        """Enumerate every stored version.

        Part of the contract so scope-restricting / resolution paths can list
        candidate versions without reaching into a concrete store's private state.
        A conforming store MUST implement this; a Postgres store would back it with
        a query (and callers should prefer a keyed lookup where one exists rather
        than a full scan).
        """
        ...


class InMemoryDocumentStore:
    """Thread-safe, in-process :class:`DocumentStore` for dev / tests.

    Backed by plain dicts under a lock. Sufficient for the single-process API and
    the hermetic test suite; not durable across restarts (that is the Postgres
    store's job — the infra-dependent follow-up).
    """

    def __init__(self) -> None:
        self._by_version: dict[str, StoredDocument] = {}
        # doc_id → ordered list of versions (append order == ingest order).
        self._versions_by_doc: dict[str, list[str]] = {}
        self._lock = threading.RLock()

    def get_by_version(self, doc_version: str) -> StoredDocument | None:
        with self._lock:
            return self._by_version.get(doc_version)

    def get_latest(self, doc_id: str) -> StoredDocument | None:
        with self._lock:
            versions = self._versions_by_doc.get(doc_id)
            if not versions:
                return None
            return self._by_version.get(versions[-1])

    def put(self, stored: StoredDocument) -> None:
        with self._lock:
            self._by_version[stored.doc_version] = stored
            versions = self._versions_by_doc.setdefault(stored.doc_id, [])
            if stored.doc_version not in versions:
                versions.append(stored.doc_version)

    def exists(self, doc_version: str) -> bool:
        with self._lock:
            return doc_version in self._by_version

    def iter_all(self) -> list[StoredDocument]:
        with self._lock:
            return list(self._by_version.values())


__all__ = ["StoredDocument", "DocumentStore", "InMemoryDocumentStore"]
