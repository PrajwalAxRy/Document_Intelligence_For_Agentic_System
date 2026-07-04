"""Tests for Milestones 3.3–3.5 — hybrid retrieval, RRF, reranker, and expansion."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from app.models.chunks import Chunk, ChunkMetadata, ChunkType
from app.models.retrieval import SearchResult
from app.retrieval.expansion import HydeEnabledError, assert_hyde_off, expand_results
from app.retrieval.reranker import (
    CohereReranker,
    Reranker,
    get_default_reranker,
    resolve_reranker_by_name,
)
from app.retrieval.rrf import rrf_fuse
from app.retrieval.sparse import build_bm25_index

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _chunk(
    chunk_id: str,
    text: str,
    page: int = 1,
    node_id: str | None = None,
    parent_id: str | None = None,
    content_type: ChunkType = ChunkType.text,
    table_id: str | None = None,
) -> Chunk:
    meta = ChunkMetadata(
        doc_id="doc-001",
        doc_version="v1",
        parser="mistral",
        page_start=page,
        page_end=page,
        content_type=content_type,
        node_id=node_id,
        parent_node_id=parent_id,
        table_id=table_id,
    )
    return Chunk(chunk_id=chunk_id, text=text, metadata=meta)


def _result(chunk: Chunk, score: float, source: str = "dense", rank: int = 1) -> SearchResult:
    return SearchResult.from_chunk(chunk, score=score, source=source).model_copy(
        update={"rank": rank}
    )


def _sample_chunks() -> list[Chunk]:
    return [
        _chunk("c1", "promoter holds 60 percent stake", page=1),
        _chunk("c2", "revenue grew by 20 percent in FY2024", page=2),
        _chunk("c3", "interest rate risk is a major concern", page=3),
        _chunk("c4", "net profit after tax was 160 crore", page=4),
        _chunk("c5", "the company has ISIN INE123456789 on NSE", page=5),
    ]


# ── RRF fusion tests ──────────────────────────────────────────────────────────


def test_rrf_fuse_combines_two_lists() -> None:
    chunks = _sample_chunks()
    dense_list = [_result(chunks[0], 0.9, "dense", 1), _result(chunks[1], 0.8, "dense", 2)]
    sparse_list = [_result(chunks[1], 5.0, "bm25", 1), _result(chunks[2], 4.0, "bm25", 2)]

    fused = rrf_fuse([dense_list, sparse_list], top_k=5)

    chunk_ids = [r.chunk_id for r in fused]
    # c1 (dense rank 1) and c2 (dense rank 2 + sparse rank 1) should both appear
    assert "c1" in chunk_ids
    assert "c2" in chunk_ids
    assert "c3" in chunk_ids


def test_rrf_fuse_labels_source_hybrid() -> None:
    chunks = _sample_chunks()
    dense_list = [_result(chunks[0], 0.9, "dense", 1)]
    fused = rrf_fuse([dense_list], top_k=3)
    assert all(r.source == "hybrid" for r in fused)


def test_rrf_fuse_deduplicates() -> None:
    """A chunk present in both lists must appear exactly once."""
    chunks = _sample_chunks()
    dense_list = [_result(chunks[0], 0.9, "dense", 1)]
    sparse_list = [_result(chunks[0], 5.0, "bm25", 1)]

    fused = rrf_fuse([dense_list, sparse_list])
    ids = [r.chunk_id for r in fused]
    assert ids.count("c1") == 1


def test_rrf_fuse_top_k_respected() -> None:
    chunks = _sample_chunks()
    lists = [[_result(c, 1.0, "dense", i + 1) for i, c in enumerate(chunks)]]
    fused = rrf_fuse(lists, top_k=3)
    assert len(fused) <= 3


def test_rrf_fuse_empty_input() -> None:
    assert rrf_fuse([]) == []


def test_rrf_fuse_double_appearance_boosts_score() -> None:
    """A chunk in both lists should score higher than one in only one list."""
    chunks = _sample_chunks()
    shared = _result(chunks[0], 0.9, "dense", 1)
    only_dense = _result(chunks[1], 0.9, "dense", 2)

    dense_list = [shared, only_dense]
    sparse_list = [_result(chunks[0], 5.0, "bm25", 1)]

    fused = rrf_fuse([dense_list, sparse_list], top_k=3)
    ids = [r.chunk_id for r in fused]
    assert ids[0] == "c1"  # shared chunk should rank first


# ── retrieve() integration (BM25 only, Qdrant mocked) ────────────────────────


def test_retrieve_returns_results() -> None:
    from app.retrieval.retriever import retrieve

    chunks = _sample_chunks()
    chunk_map = {c.chunk_id: c for c in chunks}
    bm25_index = build_bm25_index(chunks)

    with patch("app.retrieval.retriever.dense_search", return_value=[]):
        results = retrieve(
            "promoter stake",
            "v1",
            chunk_map=chunk_map,
            bm25_index=bm25_index,
            top_k=3,
            rerank=False,
            expand=False,
        )

    assert len(results) > 0
    assert results[0].chunk_id == "c1"  # BM25 should rank promoter chunk first


def test_retrieve_dense_failure_falls_back_to_bm25() -> None:
    from app.retrieval.retriever import retrieve

    chunks = _sample_chunks()
    chunk_map = {c.chunk_id: c for c in chunks}
    bm25_index = build_bm25_index(chunks)

    with patch("app.retrieval.retriever.dense_search", side_effect=RuntimeError("Qdrant down")):
        results = retrieve(
            "revenue FY2024",
            "v1",
            chunk_map=chunk_map,
            bm25_index=bm25_index,
            top_k=5,
            rerank=False,
            expand=False,
        )

    assert len(results) > 0
    assert all(r.source in ("bm25", "hybrid", "expanded") for r in results)


def test_retrieve_hybrid_beats_sparse_alone() -> None:
    """When dense is available, hybrid RRF score should include dense contribution."""
    from app.retrieval.retriever import retrieve

    chunks = _sample_chunks()
    chunk_map = {c.chunk_id: c for c in chunks}
    bm25_index = build_bm25_index(chunks)

    # Dense returns c2 as top hit
    dense_result = _result(chunks[1], 0.95, "dense", 1)

    with patch("app.retrieval.retriever.dense_search", return_value=[dense_result]):
        results = retrieve(
            "revenue",
            "v1",
            chunk_map=chunk_map,
            bm25_index=bm25_index,
            top_k=5,
            rerank=False,
            expand=False,
        )

    ids = [r.chunk_id for r in results]
    # c2 appears in both dense and BM25 → should rank high
    assert "c2" in ids


def test_retrieve_reranker_called_when_enabled() -> None:
    from app.retrieval.retriever import retrieve

    chunks = _sample_chunks()
    chunk_map = {c.chunk_id: c for c in chunks}
    bm25_index = build_bm25_index(chunks)

    mock_reranker = MagicMock(spec=Reranker)
    mock_reranker.rerank.return_value = [_result(chunks[0], 0.99, "reranked", 1)]

    with patch("app.retrieval.retriever.dense_search", return_value=[]):
        results = retrieve(
            "promoter",
            "v1",
            chunk_map=chunk_map,
            bm25_index=bm25_index,
            top_k=5,
            rerank=True,
            expand=False,
            reranker=mock_reranker,
        )

    mock_reranker.rerank.assert_called_once()
    assert results[0].source == "reranked"


def test_retrieve_provenance_present() -> None:
    from app.retrieval.retriever import retrieve

    chunks = _sample_chunks()
    chunk_map = {c.chunk_id: c for c in chunks}
    bm25_index = build_bm25_index(chunks)

    with patch("app.retrieval.retriever.dense_search", return_value=[]):
        results = retrieve(
            "ISIN INE123456789",
            "v1",
            chunk_map=chunk_map,
            bm25_index=bm25_index,
            top_k=5,
            rerank=False,
            expand=False,
        )

    for r in results:
        assert r.metadata.page_start >= 1
        assert r.metadata.doc_id == "doc-001"


# ── Reranker tests ────────────────────────────────────────────────────────────


def test_cohere_reranker_protocol() -> None:
    """CohereReranker must satisfy the Reranker protocol."""
    assert isinstance(CohereReranker.__new__(CohereReranker), Reranker)


def test_cohere_reranker_reorders_results() -> None:
    chunks = _sample_chunks()
    input_results = [
        _result(chunks[0], 0.5, "hybrid", 1),
        _result(chunks[1], 0.4, "hybrid", 2),
    ]

    mock_hit_0 = MagicMock()
    mock_hit_0.index = 1
    mock_hit_0.relevance_score = 0.95

    mock_hit_1 = MagicMock()
    mock_hit_1.index = 0
    mock_hit_1.relevance_score = 0.60

    mock_response = MagicMock()
    mock_response.results = [mock_hit_0, mock_hit_1]

    with patch("cohere.Client") as mock_cohere:
        mock_cohere.return_value.rerank.return_value = mock_response
        reranker = CohereReranker.__new__(CohereReranker)
        reranker._cfg = MagicMock(cohere_api_key="test", cohere_rerank_model="rerank-english-v3.0")
        out = reranker.rerank("test query", input_results, top_n=2)

    assert out[0].chunk_id == "c2"  # index=1 → chunks[1]
    assert out[0].source == "reranked"
    assert out[0].score == pytest.approx(0.95)


def test_cohere_reranker_empty_input() -> None:
    reranker = CohereReranker.__new__(CohereReranker)
    reranker._cfg = MagicMock(cohere_api_key="test", cohere_rerank_model="m")
    out = reranker.rerank("query", [], top_n=5)
    assert out == []


def test_resolve_reranker_by_name_cohere() -> None:
    """The 'cohere' name resolves to the Cohere adapter (default provider)."""
    cfg = MagicMock(reranker_provider="cohere", cohere_api_key="test", cohere_rerank_model="m")
    assert isinstance(resolve_reranker_by_name("cohere", cfg), CohereReranker)


def test_resolve_reranker_by_name_unknown_raises() -> None:
    """An unknown/unimplemented reranker name is refused loudly, not silently defaulted."""
    with pytest.raises(ValueError, match="unknown/unimplemented"):
        resolve_reranker_by_name("not-a-reranker", MagicMock(reranker_provider="not-a-reranker"))


def test_get_default_reranker_routes_through_config() -> None:
    """get_default_reranker selects by reranker_provider name (default 'cohere')."""
    cfg = MagicMock(reranker_provider="cohere", cohere_api_key="test", cohere_rerank_model="m")
    assert isinstance(get_default_reranker(cfg), CohereReranker)


# ── Expansion tests ───────────────────────────────────────────────────────────


def test_expand_table_chunk_added() -> None:
    """A text chunk referencing table_id should pull in the full table chunk."""
    text_chunk = _chunk("c1", "see table below", table_id="tbl-001")
    table_chunk = _chunk(
        "c_tbl", "Revenue | PAT\n1000 | 120", table_id="tbl-001", content_type=ChunkType.table
    )
    chunk_map = {"c1": text_chunk, "c_tbl": table_chunk}
    results = [_result(text_chunk, 0.9)]

    expanded = expand_results(results, chunk_map, top_k=10)
    ids = [r.chunk_id for r in expanded]
    assert "c_tbl" in ids


def test_expand_parent_siblings_added() -> None:
    """A result's sibling chunks (same parent_node_id) should be added."""
    c1 = _chunk("c1", "paragraph one", parent_id="p_node", node_id="n1")
    c2 = _chunk("c2", "paragraph two", parent_id="p_node", node_id="n2")
    chunk_map = {"c1": c1, "c2": c2}
    results = [_result(c1, 0.9)]

    expanded = expand_results(results, chunk_map, top_k=10)
    ids = [r.chunk_id for r in expanded]
    assert "c2" in ids


def test_expand_top_k_respected() -> None:
    chunks = [_chunk(f"c{i}", f"text {i}", parent_id="p") for i in range(10)]
    chunk_map = {c.chunk_id: c for c in chunks}
    results = [_result(chunks[0], 0.9)]

    expanded = expand_results(results, chunk_map, top_k=3)
    assert len(expanded) <= 3


def test_expand_deduplicates_input() -> None:
    """Duplicate chunk_ids in the input result list must be deduplicated."""
    c1 = _chunk("c1", "first chunk", parent_id="p", node_id="n1")
    chunk_map = {"c1": c1}
    results = [_result(c1, 0.9), _result(c1, 0.8)]  # duplicate input

    expanded = expand_results(results, chunk_map, top_k=10)
    ids = [r.chunk_id for r in expanded]
    assert ids.count("c1") == 1


def test_hyde_off_by_default() -> None:
    """assert_hyde_off must pass when hyde_enabled=False (the default)."""
    mock_cfg = MagicMock()
    mock_cfg.hyde_enabled = False
    assert_hyde_off(mock_cfg)  # should not raise


def test_hyde_on_raises() -> None:
    """assert_hyde_off must raise HydeEnabledError when hyde_enabled=True.

    An explicit exception (not a bare assert) so the guard survives ``python -O``,
    where asserts are stripped — HyDE-off is a non-negotiable.
    """
    mock_cfg = MagicMock()
    mock_cfg.hyde_enabled = True
    with pytest.raises(HydeEnabledError, match="HyDE must remain OFF"):
        assert_hyde_off(mock_cfg)
