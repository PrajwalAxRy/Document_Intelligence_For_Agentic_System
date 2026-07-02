"""FastAPI dependency-injection wiring (Milestone 5.1).

Every external handle the routers need — the document store, the agent runner,
the summary builder, and the citation resolver — is provided through a FastAPI
dependency so tests can swap in fakes via ``app.dependency_overrides`` with no
network, no Qdrant, and no LLM calls.

The default providers assemble the real (offline) implementations: an in-memory
document store shared for the app's lifetime, the real agent/summarizer entry
points, and a citation resolver that reconstructs chunk provenance from a stored
:class:`~app.ingestion.store.StoredDocument` on demand.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from app.ingestion.store import DocumentStore, InMemoryDocumentStore, StoredDocument
from app.models.agent import AgentAnswer
from app.models.chunks import Chunk
from app.models.grounding import Citation, SourceClass
from app.models.summaries import ExecutiveSummary


@lru_cache(maxsize=1)
def _default_store() -> InMemoryDocumentStore:
    """Process-wide in-memory store (single instance per app process)."""
    return InMemoryDocumentStore()


# Per-version chunk cache: chunk ids are non-deterministic across chunking runs,
# so a citation ref is only resolvable if every consumer (agent context + source
# resolver + callers) chunks a version exactly once and shares the result. This
# cache is that single source of truth for a process; a Postgres store would
# instead persist chunks and resolve a ref by id directly.
_CHUNK_CACHE: dict[str, list[Chunk]] = {}


def chunks_for(stored: StoredDocument) -> list[Chunk]:
    """Return the (cached) chunks for a stored version — stable ids per process.

    The first call chunks the parsed document (structure tree → chunker) and
    caches the result keyed by ``doc_version``; later calls reuse it so a chunk
    id issued in one request resolves in another.
    """
    cached = _CHUNK_CACHE.get(stored.doc_version)
    if cached is not None:
        return cached
    from app.chunking.chunker import chunk_document
    from app.structure.tree import build_tree

    tree = build_tree(stored.parsed)
    chunks, _ = chunk_document(stored.parsed, tree)
    _CHUNK_CACHE[stored.doc_version] = chunks
    return chunks


def get_document_store() -> DocumentStore:
    """Provide the document store. Overridden in tests with a fake."""
    return _default_store()


# ── Agent runner (kept behind a callable so tests patch/override it) ───────────

AgentRunner = Callable[[str, StoredDocument], AgentAnswer]


def _default_agent_runner(question: str, stored: StoredDocument) -> AgentAnswer:
    """Run the real Part B agent against a stored document version.

    Builds a minimal :class:`~app.reasoning.tools.ToolContext` from the stored
    parsed document. Retrieval indexes (Qdrant / BM25) are infra-dependent and
    are attached by the indexing pipeline in a full deployment; when absent the
    agent's tools degrade gracefully (empty results → grounded abstention) rather
    than crashing. The LLM is reached only through the wrapper, so tests override
    this runner entirely and never hit a network.
    """
    from app.core.config import get_settings
    from app.reasoning.agent import run_agent
    from app.reasoning.tools import ToolContext, get_web_search_provider
    from app.structure.tree import build_tree

    settings = get_settings()
    tables = {t.table_id: t for t in stored.parsed.all_tables()}
    tree = build_tree(stored.parsed)
    ctx = ToolContext(
        doc_version=stored.doc_version,
        settings=settings,
        tree=tree,
        tables=tables,
        document=stored.parsed,
        web_provider=get_web_search_provider(settings),
    )
    return run_agent(question, ctx)


def get_agent_runner() -> AgentRunner:
    """Provide the agent runner. Overridden in tests with a mocked runner."""
    return _default_agent_runner


# ── Summary builder ────────────────────────────────────────────────────────────

SummaryBuilder = Callable[[StoredDocument], ExecutiveSummary | None]


def _default_summary_builder(stored: StoredDocument) -> ExecutiveSummary | None:
    """Return the executive summary for a stored version, if one can be produced.

    Prefers a pre-computed :class:`ExecutiveSummary`; otherwise builds one from a
    stored :class:`HierarchicalSummaryStore` (Milestone 2.4 output). If neither
    exists the document has not been summarized yet and ``None`` is returned — the
    router turns that into a clear 409, never a fabricated summary.
    """
    if stored.executive_summary is not None:
        return stored.executive_summary
    if stored.summary_store is not None:
        from app.reasoning.summarizer import build_executive_summary

        return build_executive_summary(stored.summary_store)
    return None


def get_summary_builder() -> SummaryBuilder:
    """Provide the summary builder. Overridden in tests."""
    return _default_summary_builder


# ── Citation resolver ──────────────────────────────────────────────────────────

CitationResolver = Callable[[str, DocumentStore], Citation | None]


def _default_citation_resolver(ref: str, store: DocumentStore) -> Citation | None:
    """Resolve a citation ref to provenance across all stored versions.

    Document refs are chunk ids: we reconstruct each stored version's chunks
    (structure tree → chunker) and match on ``chunk_id``, returning the chunk's
    page/section/bbox provenance. Web refs (``web-*``) carry no document
    provenance and resolve to ``None`` here — the router handles them as the web
    source class. Reconstruction is deterministic given the same stored bytes.
    """
    if ref.startswith("web-"):
        return None

    # Scan all known versions the resolver can reach, using the shared per-version
    # chunk cache so ids match what was issued elsewhere. A Postgres store would
    # resolve the chunk directly by id in one query instead of scanning.
    for stored in _iter_stored(store):
        for chunk in chunks_for(stored):
            if chunk.chunk_id == ref:
                md = chunk.metadata
                return Citation(
                    chunk_id=chunk.chunk_id,
                    source_class=SourceClass.document,
                    page_start=md.page_start,
                    page_end=md.page_end,
                    section=md.section,
                    section_path=md.section_path,
                    bbox=md.bbox,
                    excerpt=chunk.text[:400],
                )
    return None


def _iter_stored(store: DocumentStore) -> list[StoredDocument]:
    """Best-effort enumeration of stored documents for chunk resolution.

    Uses the in-memory store's internal map when available; a real store would
    instead resolve a chunk by id directly and never enumerate.
    """
    if isinstance(store, InMemoryDocumentStore):
        return list(store._by_version.values())  # noqa: SLF001 - resolver <-> store coupling
    return []


def get_citation_resolver() -> CitationResolver:
    """Provide the citation resolver. Overridden in tests."""
    return _default_citation_resolver


__all__ = [
    "AgentRunner",
    "SummaryBuilder",
    "CitationResolver",
    "get_document_store",
    "get_agent_runner",
    "get_summary_builder",
    "get_citation_resolver",
]
