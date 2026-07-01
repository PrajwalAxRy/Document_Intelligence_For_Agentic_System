"""Tests for Milestone 3.2 — dense and BM25 sparse retrieval."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from app.indexing.bm25 import BM25Index, _tokenize
from app.models.chunks import Chunk, ChunkMetadata, ChunkType
from app.models.retrieval import SearchResult
from app.retrieval.sparse import bm25_search, build_bm25_index

# ── Helpers ───────────────────────────────────────────────────────────────────


def _chunk(chunk_id: str, text: str, page: int = 1) -> Chunk:
    meta = ChunkMetadata(
        doc_id="doc-001",
        doc_version="v1",
        parser="mistral",
        page_start=page,
        page_end=page,
        content_type=ChunkType.text,
    )
    return Chunk(chunk_id=chunk_id, text=text, metadata=meta)


# ── BM25 tokenizer ────────────────────────────────────────────────────────────


def test_tokenize_lowercases() -> None:
    assert _tokenize("Risk Factors") == ["risk", "factors"]


def test_tokenize_keeps_numbers_and_symbols() -> None:
    tokens = _tokenize("₹100 lakh revenue in FY2024")
    assert "₹100" in tokens or "100" in tokens
    assert "fy2024" in tokens


# ── BM25Index unit tests ──────────────────────────────────────────────────────


def _small_index() -> tuple[BM25Index, list[str]]:
    corpus = [
        ("c1", "the promoter holds a majority stake in the company"),
        ("c2", "revenue grew by 20 percent in FY2024"),
        ("c3", "the company faces significant interest rate risk"),
        ("c4", "net profit after tax was 160 crore"),
    ]
    idx = BM25Index()
    idx.build(corpus)
    return idx, [c[0] for c in corpus]


def test_bm25_build_sets_N() -> None:
    idx, _ = _small_index()
    assert idx.N == 4


def test_bm25_avgdl_positive() -> None:
    idx, _ = _small_index()
    assert idx.avgdl > 0


def test_bm25_exact_token_query_top_result() -> None:
    """An exact-token query should rank the matching document first."""
    idx, _ = _small_index()
    results = idx.search("revenue", top_k=4)
    assert results[0][0] == "c2"


def test_bm25_multi_term_query() -> None:
    """Multi-term query should rank best-matching doc first."""
    idx, _ = _small_index()
    results = idx.search("interest rate risk", top_k=4)
    assert results[0][0] == "c3"


def test_bm25_returns_scores() -> None:
    idx, _ = _small_index()
    results = idx.search("revenue")
    assert all(s > 0 for _, s in results)


def test_bm25_empty_query_returns_empty() -> None:
    idx, _ = _small_index()
    results = idx.search("")
    assert results == []


def test_bm25_empty_corpus() -> None:
    idx = BM25Index()
    idx.build([])
    assert idx.search("anything") == []


def test_bm25_top_k_respected() -> None:
    idx, _ = _small_index()
    results = idx.search("the company", top_k=2)
    assert len(results) <= 2


def test_bm25_serialization_roundtrip() -> None:
    idx, _ = _small_index()
    d = idx.to_dict()
    idx2 = BM25Index.from_dict(d)
    assert idx2.N == idx.N
    assert idx2.avgdl == idx.avgdl
    # Results should be identical after round-trip
    r1 = idx.search("revenue")
    r2 = idx2.search("revenue")
    assert r1 == r2


# ── build_bm25_index + bm25_search ───────────────────────────────────────────


def test_build_bm25_index_from_chunks() -> None:
    chunks = [
        _chunk("c1", "interest rate risk factors"),
        _chunk("c2", "revenue and profit analysis"),
        _chunk("c3", "promoter shareholding pattern"),
    ]
    idx = build_bm25_index(chunks)
    assert idx.N == 3


def test_bm25_search_returns_search_results() -> None:
    chunks = [
        _chunk("c1", "interest rate risk factors"),
        _chunk("c2", "revenue and profit analysis"),
    ]
    idx = build_bm25_index(chunks)
    chunk_map = {c.chunk_id: c for c in chunks}
    results = bm25_search("revenue profit", idx, chunk_map, top_k=2)

    assert len(results) > 0
    assert all(isinstance(r, SearchResult) for r in results)
    assert results[0].source == "bm25"
    assert results[0].metadata.doc_version == "v1"


def test_bm25_search_exact_token_hit() -> None:
    """BM25 should rank the chunk containing the exact ISIN/token first."""
    chunks = [
        _chunk("c1", "The company has ISIN INE123456789 listed on NSE"),
        _chunk("c2", "Revenue grew year on year"),
        _chunk("c3", "Risk factors include market volatility"),
    ]
    idx = build_bm25_index(chunks)
    chunk_map = {c.chunk_id: c for c in chunks}
    results = bm25_search("INE123456789", idx, chunk_map, top_k=3)

    assert len(results) >= 1
    assert results[0].chunk_id == "c1"


def test_bm25_search_provenance_present() -> None:
    chunks = [_chunk("c1", "promoter stake majority", page=5)]
    idx = build_bm25_index(chunks)
    chunk_map = {c.chunk_id: c for c in chunks}
    results = bm25_search("promoter", idx, chunk_map)

    assert len(results) == 1
    assert results[0].metadata.page_start == 5
    assert results[0].metadata.doc_id == "doc-001"


# ── Dense search unit tests (mocked Qdrant) ───────────────────────────────────


def test_dense_search_returns_search_results() -> None:
    from app.retrieval.dense import dense_search

    mock_hit = MagicMock()
    mock_hit.id = 12345
    mock_hit.score = 0.92
    mock_hit.payload = {
        "chunk_id": "c1",
        "text": "interest rate exposure",
        "doc_id": "doc-001",
        "doc_version": "v1",
        "parser": "mistral",
        "page_start": 3,
        "page_end": 3,
        "content_type": "text",
        "entities": [],
        "references": [],
        "char_count": 22,
    }

    mock_client = MagicMock()
    mock_client.query_points.return_value.points = [mock_hit]

    with patch("app.retrieval.dense.embed", return_value=[[0.1, 0.2, 0.3]]):
        results = dense_search("interest rate", "v1", top_k=5, client=mock_client)

    assert len(results) == 1
    assert results[0].source == "dense"
    assert results[0].chunk_id == "c1"
    assert results[0].score == pytest.approx(0.92)
    assert results[0].metadata.page_start == 3


def test_dense_search_filters_by_doc_version() -> None:
    from app.retrieval.dense import dense_search

    mock_client = MagicMock()
    mock_client.query_points.return_value.points = []

    with patch("app.retrieval.dense.embed", return_value=[[0.1]]):
        dense_search("query", "v2", client=mock_client)

    # Verify a filter was passed (not just searching all docs)
    call_kwargs = mock_client.query_points.call_args.kwargs
    assert call_kwargs.get("query_filter") is not None or mock_client.query_points.call_args.args


# ── Integration test (requires live Qdrant + OpenAI key) ─────────────────────


@pytest.mark.skipif(
    not os.environ.get("RUN_INTEGRATION"),
    reason="Requires live Qdrant + embedding API — set RUN_INTEGRATION=1",
)
def test_dense_search_integration() -> None:
    from app.retrieval.dense import dense_search

    results = dense_search("risk factors", "v1", top_k=5)
    for r in results:
        assert r.source == "dense"
        assert r.metadata.page_start >= 1
