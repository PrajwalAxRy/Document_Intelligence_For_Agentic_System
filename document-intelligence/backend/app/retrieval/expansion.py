"""Result expansion — parent section, whole table, and cross-reference following (Milestone 3.5).

Expansion rules:
  Parent:    If a result is a paragraph/footnote, also include sibling chunks from its
             parent section that are NOT already in the result set.
  Table:     If a result's node_id maps to a table chunk, return the canonical
             full-table SearchResult instead of (or in addition to) the row hit.
  Cross-ref: Follow ReferenceEdge entries from the result's node_id to fetch the
             target chunk (e.g. "See Note 24" → Note 24 chunk).

HyDE is deliberately NOT implemented here — it is kept behind a feature flag
(hyde_enabled in config) and guarded by an assertion below.
"""

from __future__ import annotations

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.chunks import Chunk, ChunkType
from app.models.retrieval import SearchResult
from app.models.structure import DocumentTree

log = get_logger(__name__)


class HydeEnabledError(RuntimeError):
    """Raised when the non-negotiable HyDE-off guard finds HyDE enabled.

    A dedicated exception (not a bare ``assert``) so the guard holds even under
    ``python -O``, where ``assert`` statements are stripped. HyDE staying OFF by
    default is an architecture non-negotiable, so its guard must never be optimised
    away.
    """


def assert_hyde_off(settings: Settings | None = None) -> None:
    """Raise :class:`HydeEnabledError` if HyDE has been accidentally enabled.

    Uses an explicit ``raise`` rather than ``assert`` so the guard survives
    ``python -O`` (assert-stripping); the HyDE-off default is a non-negotiable.
    """
    cfg = settings or get_settings()
    if cfg.hyde_enabled:
        raise HydeEnabledError(
            "HyDE must remain OFF by default (hyde_enabled=False). "
            "It consistently underperforms on financial documents with exact tokens. "
            "Enable only behind a named eval toggle after validation."
        )


def expand_results(
    results: list[SearchResult],
    chunk_map: dict[str, Chunk],
    *,
    tree: DocumentTree | None = None,
    top_k: int = 10,
) -> list[SearchResult]:
    """Apply parent, table, and cross-reference expansion to a result list.

    Args:
        results: Ranked results from dense+BM25+RRF (or reranker).
        chunk_map: Maps chunk_id → Chunk for all indexed chunks.
        tree: The DocumentTree for the document (enables xref expansion).
        top_k: Maximum number of results to return after expansion.

    Returns:
        Expanded list (deduplicated, source preserved or set to 'expanded').
        Input ordering is preserved; expanded chunks are appended after their
        triggering result, then the combined list is truncated to top_k.
    """
    # Deduplicate input while preserving order
    seen: set[str] = set()
    deduped: list[SearchResult] = []
    for r in results:
        if r.chunk_id not in seen:
            seen.add(r.chunk_id)
            deduped.append(r)

    expanded: list[SearchResult] = list(deduped)

    for result in deduped:
        chunk = chunk_map.get(result.chunk_id)
        if chunk is None:
            continue

        # Table expansion: if we matched text near a table, fetch the full table chunk
        _expand_table(chunk, chunk_map, seen, expanded)

        # Parent expansion: siblings from the same parent section (no tree needed)
        _expand_parent(chunk, chunk_map, seen, expanded)

        if tree is not None:
            # Cross-reference following: "See Note N" edges
            _expand_xref(chunk, tree, chunk_map, seen, expanded)

    return expanded[:top_k]


# ── Internal helpers ──────────────────────────────────────────────────────────


def _make_expanded(chunk: Chunk, score: float = 0.0) -> SearchResult:
    return SearchResult.from_chunk(chunk, score=score, source="expanded")


def _expand_table(
    chunk: Chunk,
    chunk_map: dict[str, Chunk],
    seen: set[str],
    out: list[SearchResult],
) -> None:
    """If the chunk references a table_id, find and add the table chunk."""
    if chunk.metadata.content_type == ChunkType.table:
        return  # already a table chunk
    table_id = chunk.metadata.table_id
    if not table_id:
        return
    for cid, c in chunk_map.items():
        if cid not in seen and c.metadata.table_id == table_id and c.is_table:
            seen.add(cid)
            out.append(_make_expanded(c))
            return


def _expand_parent(
    chunk: Chunk,
    chunk_map: dict[str, Chunk],
    seen: set[str],
    out: list[SearchResult],
) -> None:
    """Add sibling chunks (same parent node_id) not yet in the result set."""
    node_id = chunk.metadata.node_id
    parent_id = chunk.metadata.parent_node_id
    if not parent_id or not node_id:
        return

    for cid, c in chunk_map.items():
        if cid in seen:
            continue
        if c.metadata.parent_node_id == parent_id and c.metadata.node_id != node_id:
            seen.add(cid)
            out.append(_make_expanded(c))


def _expand_xref(
    chunk: Chunk,
    tree: DocumentTree,
    chunk_map: dict[str, Chunk],
    seen: set[str],
    out: list[SearchResult],
) -> None:
    """Follow outgoing reference edges and add the target chunks."""
    node_id = chunk.metadata.node_id
    if not node_id:
        return

    for edge in tree.outgoing_edges(node_id):
        target_node = tree.get_node(edge.target_id)
        if target_node is None:
            continue
        # Find a chunk whose node_id matches the target
        for cid, c in chunk_map.items():
            if cid in seen:
                continue
            if c.metadata.node_id == edge.target_id:
                seen.add(cid)
                out.append(_make_expanded(c))
                break
