"""Main retrieve() entrypoint — hybrid dense+BM25 → RRF → rerank → expand (Milestone 3.3–3.5).

Usage
-----
    from app.retrieval.retriever import retrieve

    results = retrieve(
        query="What is the promoter shareholding?",
        doc_version="v1",
        chunk_map=chunk_map,  # chunk_id → Chunk
        bm25_index=bm25_index,
        top_k=10,
    )

The function is pure-Python above the Qdrant boundary, making it straightforward
to unit-test with a mocked Qdrant client.
"""

from __future__ import annotations

from qdrant_client import QdrantClient

from app.core.cache_integration import cached_retrieve
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.bm25 import BM25Index
from app.models.chunks import Chunk
from app.models.retrieval import SearchResult
from app.models.structure import DocumentTree
from app.retrieval.dense import dense_search
from app.retrieval.expansion import assert_hyde_off, expand_results
from app.retrieval.reranker import Reranker, get_default_reranker
from app.retrieval.rrf import rrf_fuse
from app.retrieval.sparse import bm25_search

log = get_logger(__name__)

_CANDIDATE_MULTIPLIER = 3  # fetch N*top_k candidates before reranking


def retrieve(
    query: str,
    doc_version: str,
    *,
    chunk_map: dict[str, Chunk],
    bm25_index: BM25Index,
    top_k: int = 10,
    rerank: bool | None = None,
    expand: bool = True,
    tree: DocumentTree | None = None,
    settings: Settings | None = None,
    qdrant_client: QdrantClient | None = None,
    reranker: Reranker | None = None,
) -> list[SearchResult]:
    """Hybrid retrieval: dense + BM25 → RRF → optional rerank → optional expansion.

    Args:
        query: Natural-language question or keyword string.
        doc_version: Which indexed document version to search.
        chunk_map: Dict mapping chunk_id → Chunk (for BM25 search + expansion).
        bm25_index: Pre-built BM25Index for the same document version.
        top_k: Final number of results to return.
        rerank: Override config-level reranker_enabled flag.  None = use config.
        expand: Whether to apply parent/table/xref expansion after reranking.
        tree: DocumentTree (enables parent + xref expansion).
        settings: Optional Settings override.
        qdrant_client: Optional pre-built QdrantClient (for testing).
        reranker: Optional Reranker override (for testing / swapping provider).

    Returns:
        Ranked list of SearchResult objects with full provenance.
    """
    cfg = settings or get_settings()
    assert_hyde_off(cfg)

    use_rerank = cfg.reranker_enabled if rerank is None else rerank

    # Retrieval-result cache (Milestone 7.2): keyed by
    # (doc_version, normalized query, top_k, rerank, expand). Scope = doc_version
    # so invalidate_doc_version(v) drops exactly this version's cached results and
    # a new version never serves stale hits. No-op when cache_enabled is False.
    def _compute() -> list[SearchResult]:
        return _retrieve_uncached(
            query,
            doc_version,
            chunk_map=chunk_map,
            bm25_index=bm25_index,
            top_k=top_k,
            use_rerank=use_rerank,
            expand=expand,
            tree=tree,
            cfg=cfg,
            qdrant_client=qdrant_client,
            reranker=reranker,
        )

    result = cached_retrieve(
        query,
        doc_version,
        top_k=top_k,
        rerank=use_rerank,
        expand=expand,
        compute=_compute,
        settings=cfg,
    )
    # cached_retrieve returns object; the compute path is fully typed above.
    return result  # type: ignore[return-value]


def _retrieve_uncached(
    query: str,
    doc_version: str,
    *,
    chunk_map: dict[str, Chunk],
    bm25_index: BM25Index,
    top_k: int,
    use_rerank: bool,
    expand: bool,
    tree: DocumentTree | None,
    cfg: Settings,
    qdrant_client: QdrantClient | None,
    reranker: Reranker | None,
) -> list[SearchResult]:
    """The uncached hybrid retrieval body (dense+BM25 → RRF → rerank → expand)."""
    candidates = top_k * _CANDIDATE_MULTIPLIER

    # ── 1. Dense search ────────────────────────────────────────────────────────
    try:
        dense_results = dense_search(
            query,
            doc_version,
            top_k=candidates,
            settings=cfg,
            client=qdrant_client,
        )
    except Exception as exc:
        log.warning("dense_search_failed", error=str(exc))
        dense_results = []

    # ── 2. BM25 sparse search ──────────────────────────────────────────────────
    sparse_results = bm25_search(query, bm25_index, chunk_map, top_k=candidates)

    # ── 3. RRF fusion ─────────────────────────────────────────────────────────
    fused = rrf_fuse([dense_results, sparse_results], top_k=candidates)

    # ── 4. Cross-encoder reranking ─────────────────────────────────────────────
    if use_rerank and fused:
        _reranker = reranker or get_default_reranker(cfg)
        try:
            fused = _reranker.rerank(query, fused, top_n=top_k)
        except Exception as exc:
            log.warning("rerank_failed", error=str(exc))
            fused = fused[:top_k]
    else:
        fused = fused[:top_k]

    # ── 5. Expansion ─────────────────────────────────────────────────────────
    if expand and fused:
        fused = expand_results(fused, chunk_map, tree=tree, top_k=top_k)

    log.info(
        "retrieve_done",
        query_len=len(query),
        doc_version=doc_version,
        dense_hits=len(dense_results),
        sparse_hits=len(sparse_results),
        final=len(fused),
        reranked=use_rerank,
        expanded=expand,
    )
    return fused
