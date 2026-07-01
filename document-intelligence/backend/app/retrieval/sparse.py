"""BM25 (sparse) search over an in-memory BM25Index (Milestone 3.2).

The BM25Index must be built from the indexed chunks before calling bm25_search().
Typically the index is built once after indexing and stored alongside the chunks.
"""

from __future__ import annotations

from app.core.logging import get_logger
from app.indexing.bm25 import BM25Index
from app.models.chunks import Chunk
from app.models.retrieval import SearchResult

log = get_logger(__name__)


def build_bm25_index(chunks: list[Chunk]) -> BM25Index:
    """Build a BM25Index from a list of Chunk objects."""
    corpus = [(c.chunk_id, c.text) for c in chunks]
    idx = BM25Index()
    idx.build(corpus)
    return idx


def bm25_search(
    query: str,
    index: BM25Index,
    chunk_map: dict[str, Chunk],
    *,
    top_k: int = 20,
) -> list[SearchResult]:
    """Search using BM25 and return SearchResult objects with provenance.

    Args:
        query: The search query string.
        index: Pre-built BM25Index.
        chunk_map: Maps chunk_id → Chunk (for metadata lookup).
        top_k: Number of results to return.
    """
    scored = index.search(query, top_k=top_k)

    results: list[SearchResult] = []
    for rank, (chunk_id, score) in enumerate(scored, start=1):
        chunk = chunk_map.get(chunk_id)
        if chunk is None:
            continue
        results.append(
            SearchResult.from_chunk(chunk, score=score, source="bm25").model_copy(
                update={"rank": rank}
            )
        )

    log.debug("bm25_search", query_len=len(query), hits=len(results))
    return results
