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

from app.conversation.store import ConversationStore, InMemoryConversationStore
from app.ingestion.store import DocumentStore, InMemoryDocumentStore, StoredDocument
from app.models.agent import AgentAnswer
from app.models.chunks import Chunk
from app.models.conversation import Message
from app.models.grounding import Citation, SourceClass
from app.models.summaries import ExecutiveSummary
from app.reasoning.review import GoldenAppendTarget, ReviewStore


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


@lru_cache(maxsize=1)
def _default_conversation_store() -> InMemoryConversationStore:
    """Process-wide in-memory conversation store (single instance per app process).

    A Postgres-backed store is the infra-dependent follow-up; swapping it is a
    single ``dependency_overrides[get_conversation_store]`` change — see
    :mod:`app.conversation.store`.
    """
    return InMemoryConversationStore()


def get_conversation_store() -> ConversationStore:
    """Provide the conversation store. Overridden in tests with a fake."""
    return _default_conversation_store()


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


# ── Session (multi-turn) agent runner ──────────────────────────────────────────
#
# A session runner additionally receives the prior-turn history so turn N can
# reference turns 1..N-1. It is a distinct callable from the stateless
# ``AgentRunner`` so the M5.1 ``/chat`` contract is untouched. Tests override it
# with a mock to assert the agent was invoked WITH prior history.

SessionAgentRunner = Callable[[str, StoredDocument, list[Message]], AgentAnswer]

_HISTORY_TURN_LIMIT = 12  # cap folded history to bound prompt size


def _render_history(history: list[Message]) -> str:
    """Render prior turns into a compact transcript prefix for the agent.

    Only the most recent turns (up to a cap) are folded in, oldest-first, so the
    agent can resolve references like "it" / "that number" to earlier turns while
    the prompt stays bounded. Assistant abstentions are rendered faithfully so the
    model does not treat an "I don't know" as an answer.
    """
    recent = history[-_HISTORY_TURN_LIMIT:]
    lines: list[str] = []
    for msg in recent:
        speaker = "Analyst" if msg.role.value == "user" else "Assistant"
        lines.append(f"{speaker}: {msg.content.strip()}")
    return "\n".join(lines)


def _default_session_agent_runner(
    question: str, stored: StoredDocument, history: list[Message]
) -> AgentAnswer:
    """Run the Part B agent with prior conversation context folded in.

    Builds the same real :class:`ToolContext` as the stateless runner, then
    prefixes a compact transcript of prior turns to the current question so the
    agent can answer follow-ups. Grounding/citation enforcement is unchanged: the
    answer is still scoped to ``stored.doc_version`` and every surviving claim is
    cited or dropped. The LLM is reached only through the wrapper, so tests
    override this runner and never hit a network.
    """
    if not history:
        return _default_agent_runner(question, stored)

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
    contextual_question = (
        "Prior conversation (for reference resolution only; still answer strictly "
        "from the document):\n"
        f"{_render_history(history)}\n\n"
        f"Current question: {question}"
    )
    return run_agent(contextual_question, ctx)


def get_session_agent_runner() -> SessionAgentRunner:
    """Provide the session (history-aware) agent runner. Overridden in tests."""
    return _default_session_agent_runner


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

    A scope-restricting wrapper (:class:`~app.api.security.ScopedDocumentStore`)
    exposes ``iter_scoped()`` and MUST be honoured so an out-of-scope document is
    never scanned during ref resolution. Otherwise uses the in-memory store's
    internal map; a real store would resolve a chunk by id directly and never
    enumerate.
    """
    iter_scoped = getattr(store, "iter_scoped", None)
    if callable(iter_scoped):
        return list(iter_scoped())
    if isinstance(store, InMemoryDocumentStore):
        return list(store._by_version.values())  # noqa: SLF001 - resolver <-> store coupling
    return []


def get_citation_resolver() -> CitationResolver:
    """Provide the citation resolver. Overridden in tests."""
    return _default_citation_resolver


# ── Human-in-the-loop review (Milestone 7.4) ────────────────────────────────────
#
# The review store holds queued items; the golden target is where approved/edited
# labels are appended. Both are process-wide singletons (like the document /
# conversation / audit stores) and are overridden in tests with an in-memory store
# and a tmp-path golden target so the suite never mutates the committed golden
# file. A Postgres-backed review store and golden target are the infra swaps.


@lru_cache(maxsize=1)
def _default_review_store() -> ReviewStore:
    from app.reasoning.review import InMemoryReviewStore

    return InMemoryReviewStore()


def get_review_store() -> ReviewStore:
    """Provide the review-item store. Overridden in tests with an in-memory store."""
    return _default_review_store()


@lru_cache(maxsize=1)
def _default_golden_target() -> GoldenAppendTarget:
    from pathlib import Path

    from app.core.config import get_settings
    from app.reasoning.review import JsonFileGoldenAppendTarget

    settings = get_settings()
    return JsonFileGoldenAppendTarget(Path(settings.reviewed_golden_path))


def get_golden_target() -> GoldenAppendTarget:
    """Provide the golden-append target. Overridden in tests with a tmp-path target."""
    return _default_golden_target()


__all__ = [
    "AgentRunner",
    "SessionAgentRunner",
    "SummaryBuilder",
    "CitationResolver",
    "get_document_store",
    "get_conversation_store",
    "get_agent_runner",
    "get_session_agent_runner",
    "get_summary_builder",
    "get_citation_resolver",
    "get_review_store",
    "get_golden_target",
]
