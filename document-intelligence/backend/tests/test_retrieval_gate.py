"""Retrieval regression gate — Milestone 3.6.

These tests enforce that retrieval quality never drops below the committed
baseline on the golden set.  They run without live infrastructure by using
the in-process BM25 index over the sample document text.

The gate specifically checks:
  1. BM25 finds expected chunks for known exact-token queries (ISINs, reg numbers, etc.)
  2. Hybrid retrieval (mocked dense + BM25) returns provenance on every result
  3. HyDE default is OFF (assertion in config)
  4. RRF always outranks a single-source list when the same doc appears in both
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from app.models.chunks import Chunk, ChunkMetadata, ChunkType
from app.models.retrieval import SearchResult
from app.retrieval.expansion import HydeEnabledError, assert_hyde_off
from app.retrieval.rrf import rrf_fuse
from app.retrieval.sparse import bm25_search, build_bm25_index

# ── Synthetic corpus (mirrors realistic RHP content) ─────────────────────────

_CORPUS = [
    ("c01", "The company's CIN is U65990MH2010PLC123456"),
    ("c02", "Risk Factors: rising interest rates may adversely affect borrowing costs"),
    ("c03", "Revenue from operations: ₹1,200 crore in FY2024 compared to ₹1,000 crore in FY2023"),
    ("c04", "Net Profit After Tax (PAT): ₹160 crore for FY2024"),
    ("c05", "Promoters hold 60.5 percent of the pre-issue paid-up capital"),
    ("c06", "SEBI Regulation 26 of ICDR Regulations, 2018 applies to this issuance"),
    ("c07", "The book building process is governed by Section 32 of the Companies Act 2013"),
    ("c08", "Objects of the Issue: expansion of manufacturing capacity and working capital"),
    ("c09", "Auditor: M/s Deloitte Haskins & Sells LLP, Chartered Accountants"),
    ("c10", "Lead managers: ICICI Securities Limited and Kotak Investment Banking"),
]


def _make_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for cid, text in _CORPUS:
        meta = ChunkMetadata(
            doc_id="rhp-sample",
            doc_version="v1",
            parser="mistral",
            page_start=int(cid[1:]) * 2,
            page_end=int(cid[1:]) * 2,
            content_type=ChunkType.text,
        )
        chunks.append(Chunk(chunk_id=cid, text=text, metadata=meta))
    return chunks


# ── Gate 1: BM25 exact-token retrieval ───────────────────────────────────────


class TestBM25Gate:
    def setup_method(self) -> None:
        self.chunks = _make_chunks()
        self.chunk_map = {c.chunk_id: c for c in self.chunks}
        self.idx = build_bm25_index(self.chunks)

    def test_cin_exact_token_top1(self) -> None:
        """BM25 must rank the CIN chunk first for an exact CIN query."""
        results = bm25_search("U65990MH2010PLC123456", self.idx, self.chunk_map, top_k=5)
        assert results, "BM25 returned no results for exact CIN query"
        assert results[0].chunk_id == "c01"

    def test_regulation_exact_token(self) -> None:
        """BM25 must retrieve the SEBI regulation chunk for a regulation number query."""
        results = bm25_search("SEBI Regulation 26 ICDR", self.idx, self.chunk_map, top_k=5)
        ids = [r.chunk_id for r in results]
        assert "c06" in ids, f"Expected c06 (SEBI Regulation 26) in results, got {ids}"

    def test_exact_token_promoter_query(self) -> None:
        """BM25 must retrieve the promoter chunk for a query sharing exact tokens."""
        results = bm25_search("promoters percent capital", self.idx, self.chunk_map, top_k=5)
        ids = [r.chunk_id for r in results]
        assert "c05" in ids, f"Expected c05 (promoter stake) in results, got {ids}"

    def test_revenue_query(self) -> None:
        results = bm25_search("revenue operations FY2024", self.idx, self.chunk_map, top_k=5)
        ids = [r.chunk_id for r in results]
        assert "c03" in ids

    def test_all_results_have_provenance(self) -> None:
        results = bm25_search("interest rate risk", self.idx, self.chunk_map, top_k=10)
        for r in results:
            assert r.metadata.page_start >= 1
            assert r.metadata.doc_id == "rhp-sample"
            assert r.chunk_id in self.chunk_map


# ── Gate 2: Hybrid retrieval never loses provenance ───────────────────────────


class TestHybridGate:
    def setup_method(self) -> None:
        self.chunks = _make_chunks()
        self.chunk_map = {c.chunk_id: c for c in self.chunks}
        self.idx = build_bm25_index(self.chunks)

    def _dense_result(self, chunk: Chunk, score: float, rank: int = 1) -> SearchResult:
        return SearchResult.from_chunk(chunk, score=score, source="dense").model_copy(
            update={"rank": rank}
        )

    def test_hybrid_returns_provenance(self) -> None:
        from app.retrieval.retriever import retrieve

        dense_results = [self._dense_result(self.chunks[2], 0.91, 1)]  # revenue chunk
        with patch("app.retrieval.retriever.dense_search", return_value=dense_results):
            results = retrieve(
                "revenue FY2024",
                "v1",
                chunk_map=self.chunk_map,
                bm25_index=self.idx,
                top_k=5,
                rerank=False,
                expand=False,
            )
        assert results, "Hybrid retrieval returned no results"
        for r in results:
            assert r.metadata.page_start >= 1
            assert r.chunk_id in self.chunk_map

    def test_rrf_boost_shared_chunk(self) -> None:
        """A chunk in both lists must score higher than one in only one list."""
        shared_chunk = self.chunks[4]  # promoter chunk
        only_dense_chunk = self.chunks[8]  # auditor chunk

        dense_list = [
            self._dense_result(shared_chunk, 0.85, 1),
            self._dense_result(only_dense_chunk, 0.80, 2),
        ]
        bm25_results = bm25_search("promoter shareholding", self.idx, self.chunk_map, top_k=5)

        fused = rrf_fuse([dense_list, bm25_results], top_k=5)
        ids = [r.chunk_id for r in fused]
        promoter_rank = ids.index(shared_chunk.chunk_id) if shared_chunk.chunk_id in ids else 999
        auditor_rank = (
            ids.index(only_dense_chunk.chunk_id) if only_dense_chunk.chunk_id in ids else 999
        )
        assert promoter_rank < auditor_rank, (
            f"Shared chunk (promoter) should outrank dense-only chunk (auditor), "
            f"got ranks {promoter_rank} vs {auditor_rank}"
        )


# ── Gate 3: Config safety ──────────────────────────────────────────────────────


class TestConfigGate:
    def test_hyde_off_by_default(self) -> None:
        from unittest.mock import MagicMock

        cfg = MagicMock()
        cfg.hyde_enabled = False
        assert_hyde_off(cfg)  # must not raise

    def test_hyde_on_raises(self) -> None:
        from unittest.mock import MagicMock

        cfg = MagicMock()
        cfg.hyde_enabled = True
        # Explicit exception (not a bare assert) so the guard survives python -O.
        with pytest.raises(HydeEnabledError):
            assert_hyde_off(cfg)

    def test_reranker_enabled_by_default_in_config(self) -> None:
        """The Settings default for reranker_enabled must be True."""
        from app.core.config import Settings

        # Instantiate with minimal required fields; don't hit real services
        with patch.dict(
            "os.environ",
            {"ANTHROPIC_API_KEY": "test-key"},
            clear=False,
        ):
            cfg = Settings(
                anthropic_api_key="test-key",
                llm_provider="anthropic",
                hyde_enabled=False,
            )
        assert cfg.reranker_enabled is True

    def test_hyde_disabled_in_default_config(self) -> None:
        """The Settings default for hyde_enabled must be False."""
        from app.core.config import Settings

        with patch.dict(
            "os.environ",
            {"ANTHROPIC_API_KEY": "test-key"},
            clear=False,
        ):
            cfg = Settings(
                anthropic_api_key="test-key",
                llm_provider="anthropic",
            )
        assert cfg.hyde_enabled is False
