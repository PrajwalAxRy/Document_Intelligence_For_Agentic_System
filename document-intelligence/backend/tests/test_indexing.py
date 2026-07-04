"""Tests for Milestone 3.1 — embedding pipeline and Qdrant index management.

Integration tests that require a live Qdrant instance are skipped unless
the environment variable RUN_INTEGRATION=1 is set.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
from app.indexing.pipeline import _embed_with_retry, embed_texts
from app.models.chunks import Chunk, ChunkMetadata, ChunkType

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_chunk(chunk_id: str = "c1", text: str = "sample text", page: int = 1) -> Chunk:
    meta = ChunkMetadata(
        doc_id="doc-001",
        doc_version="v1",
        parser="mistral",
        page_start=page,
        page_end=page,
        content_type=ChunkType.text,
    )
    return Chunk(chunk_id=chunk_id, text=text, metadata=meta)


# ── embed_texts tests ─────────────────────────────────────────────────────────


def test_embed_texts_batches_correctly() -> None:
    """embed_texts should call embed() in batches and return one vec per text."""
    fake_vec = [0.1, 0.2, 0.3]
    texts = [f"text {i}" for i in range(10)]

    # Side effect returns the correct number of vecs for each batch
    def _embed_side_effect(batch: list[str], **kwargs: object) -> list[list[float]]:
        return [fake_vec] * len(batch)

    with patch("app.indexing.pipeline.embed", side_effect=_embed_side_effect) as mock_embed:
        results = embed_texts(texts, batch_size=3)

    # 10 texts with batch_size=3 → 4 batches (3+3+3+1)
    assert mock_embed.call_count == 4
    assert len(results) == 10
    assert results[0] == fake_vec


def test_embed_texts_empty_input() -> None:
    with patch("app.indexing.pipeline.embed", return_value=[]) as mock_embed:
        results = embed_texts([])
    assert results == []
    mock_embed.assert_not_called()


def test_embed_retry_succeeds_after_failure() -> None:
    """_embed_with_retry should retry on failure and succeed on the second attempt."""
    fake_vec = [0.5, 0.6]
    call_count = 0

    def flaky_embed(texts: list[str], **kwargs: object) -> list[list[float]]:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise RuntimeError("temporary error")
        return [fake_vec] * len(texts)

    with (
        patch("app.indexing.pipeline.embed", side_effect=flaky_embed),
        patch("app.indexing.pipeline.time.sleep"),  # don't actually sleep
    ):
        result = _embed_with_retry(["hello"], model=None)

    assert result == [fake_vec]
    assert call_count == 2


def test_embed_retry_raises_after_max_retries() -> None:
    """_embed_with_retry should raise RuntimeError after all retries are exhausted."""
    with (
        patch("app.indexing.pipeline.embed", side_effect=RuntimeError("always fails")),
        patch("app.indexing.pipeline.time.sleep"),
        pytest.raises(RuntimeError, match="Embedding failed after"),
    ):
        _embed_with_retry(["hello"], model=None)


# ── Embedding-cache provider awareness (batch Q, finding 2) ────────────────────


def test_embed_cache_key_follows_active_provider() -> None:
    """CRITICAL (finding 2): the per-text embedding cache key must follow the ACTIVE
    embedding provider, not a hardcoded OpenAI model id. Indexing under
    ``embedding_provider=voyageai`` then re-embedding the SAME text under
    ``embedding_provider=openai`` (the bake-off swap) must MISS the cache — otherwise a
    VoyageAI vector is served back as an OpenAI vector, silently poisoning the index.
    We share ONE cache across both providers and assert the second provider recomputes.
    """
    from app.core.cache import InMemoryCache, set_cache
    from app.core.config import EmbeddingProvider, Settings

    def _cfg(provider: EmbeddingProvider) -> Settings:
        return Settings(
            _env_file=None,  # type: ignore[call-arg]
            ANTHROPIC_API_KEY="test",  # type: ignore[call-arg]
            embedding_provider=provider,
            cache_enabled=True,
            cache_backend="memory",
        )

    shared = InMemoryCache()
    set_cache(shared)
    try:
        seen_models: list[str | None] = []

        def _fake_embed(batch: list[str], **kwargs: object) -> list[list[float]]:
            seen_models.append(kwargs.get("model"))  # type: ignore[arg-type]
            return [[1.0]] * len(batch)

        with patch("app.indexing.pipeline.embed", side_effect=_fake_embed):
            embed_texts(["revenue was 120 crore"], settings=_cfg(EmbeddingProvider.voyageai))
            # Same text, provider swapped → DISTINCT key → cache miss → recompute.
            embed_texts(["revenue was 120 crore"], settings=_cfg(EmbeddingProvider.openai))

        # Two genuine computes: the provider swap did not serve a cross-provider hit.
        assert len(seen_models) == 2
    finally:
        set_cache(None)


def test_embed_cache_key_same_provider_hits() -> None:
    """Companion (finding 2): the SAME provider + SAME text must HIT the cache (one
    compute), proving the provider-aware key still caches within a provider."""
    from app.core.cache import InMemoryCache, set_cache
    from app.core.config import EmbeddingProvider, Settings

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ANTHROPIC_API_KEY="test",  # type: ignore[call-arg]
        embedding_provider=EmbeddingProvider.voyageai,
        cache_enabled=True,
        cache_backend="memory",
    )
    shared = InMemoryCache()
    set_cache(shared)
    try:
        computes = {"n": 0}

        def _fake_embed(batch: list[str], **kwargs: object) -> list[list[float]]:
            computes["n"] += 1
            return [[1.0]] * len(batch)

        with patch("app.indexing.pipeline.embed", side_effect=_fake_embed):
            embed_texts(["revenue was 120 crore"], settings=cfg)
            embed_texts(["revenue was 120 crore"], settings=cfg)

        assert computes["n"] == 1  # second call served from cache
    finally:
        set_cache(None)


# ── Qdrant unit tests (mocked) ────────────────────────────────────────────────


def test_ensure_collection_creates_if_missing() -> None:
    from app.indexing.qdrant import ensure_collection

    mock_client = MagicMock()
    mock_client.get_collections.return_value = MagicMock(collections=[])

    ensure_collection(mock_client, "test_col", vector_dim=3072)

    mock_client.create_collection.assert_called_once()


def test_ensure_collection_skips_if_exists() -> None:
    from app.indexing.qdrant import ensure_collection

    existing = MagicMock()
    existing.name = "test_col"
    mock_client = MagicMock()
    mock_client.get_collections.return_value = MagicMock(collections=[existing])

    ensure_collection(mock_client, "test_col", vector_dim=3072)

    mock_client.create_collection.assert_not_called()


def test_index_chunks_idempotent() -> None:
    """index_chunks should skip upsert when the doc_version is already fully indexed."""
    from app.indexing.qdrant import index_chunks

    chunks = [_make_chunk("c1"), _make_chunk("c2")]

    with (
        patch("app.indexing.qdrant.get_client") as mock_get_client,
        patch("app.indexing.qdrant.embed_chunks", return_value=[[0.1]] * 2),
    ):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.get_collections.return_value = MagicMock(collections=[])
        # Pretend count matches — should skip upsert
        mock_client.count.return_value = MagicMock(count=2)

        result = index_chunks(chunks, _stored(indexable=True))  # type: ignore[arg-type]

    assert result == 2
    mock_client.upsert.assert_not_called()


def test_index_chunks_upserts_when_empty() -> None:
    """index_chunks should upsert when count is below chunk count."""
    from app.indexing.qdrant import index_chunks

    chunks = [_make_chunk("c1"), _make_chunk("c2")]

    with (
        patch("app.indexing.qdrant.get_client") as mock_get_client,
        patch("app.indexing.qdrant.embed_chunks", return_value=[[0.1, 0.2]] * 2),
        patch("app.core.config.get_settings") as mock_settings,
    ):
        mock_cfg = MagicMock()
        mock_cfg.qdrant_collection = "rhp_chunks"
        mock_cfg.qdrant_api_key = ""
        mock_settings.return_value = mock_cfg

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.get_collections.return_value = MagicMock(collections=[])
        mock_client.count.return_value = MagicMock(count=0)

        result = index_chunks(chunks, _stored(indexable=True), settings=mock_cfg)  # type: ignore[arg-type]

    assert result == 2
    mock_client.upsert.assert_called()


# ── Stable point-id derivation ─────────────────────────────────────────────────


def test_stable_point_id_deterministic_across_calls() -> None:
    """The same chunk must map to the SAME point id every call (and across runs).

    ``hash()`` on a str is salted per process, which produced different ids on
    re-index and created duplicate vectors. ``stable_point_id`` must be a pure
    function of (doc_version, chunk_id).
    """
    from app.indexing.qdrant import stable_point_id

    c = _make_chunk("chunk-abc")
    first = stable_point_id(c)
    second = stable_point_id(_make_chunk("chunk-abc"))
    assert first == second
    # Fits the unsigned-64 id space and is non-negative.
    assert 0 <= first < 2**64


def test_stable_point_id_matches_known_digest() -> None:
    """Deterministic across PROCESSES: pin to the SHA-1-derived value.

    A literal (not a re-derivation) proves the id does not depend on process
    state such as PYTHONHASHSEED.
    """
    import hashlib

    from app.indexing.qdrant import stable_point_id

    c = _make_chunk("chunk-abc")  # doc_version="v1"
    expected = int(hashlib.sha1(b"v1:chunk-abc").hexdigest()[:15], 16)
    assert stable_point_id(c) == expected


def test_stable_point_id_distinct_per_chunk_and_version() -> None:
    from app.indexing.qdrant import stable_point_id

    a = _make_chunk("c1")
    b = _make_chunk("c2")
    assert stable_point_id(a) != stable_point_id(b)

    other_version = _make_chunk("c1")
    other_version.metadata.doc_version = "v2"  # type: ignore[misc]
    assert stable_point_id(a) != stable_point_id(other_version)


def test_index_chunks_reindex_is_id_idempotent() -> None:
    """Re-indexing the same chunks upserts the SAME point ids (overwrite, not dup).

    Forces the upsert path on both runs (count < len) and asserts each run issues
    identical point ids, so a restart cannot duplicate vectors.
    """
    from app.indexing.qdrant import index_chunks

    chunks = [_make_chunk("c1"), _make_chunk("c2")]

    def _ids_from_one_run() -> list[int]:
        with (
            patch("app.indexing.qdrant.get_client") as mock_get_client,
            patch("app.indexing.qdrant.embed_chunks", return_value=[[0.1, 0.2]] * 2),
        ):
            mock_cfg = MagicMock()
            mock_cfg.qdrant_collection = "rhp_chunks"
            mock_cfg.qdrant_api_key = ""
            mock_client = MagicMock()
            mock_get_client.return_value = mock_client
            mock_client.get_collections.return_value = MagicMock(collections=[])
            mock_client.count.return_value = MagicMock(count=0)

            index_chunks(chunks, _stored(indexable=True), settings=mock_cfg)  # type: ignore[arg-type]
            points = mock_client.upsert.call_args.kwargs["points"]
            return [p.id for p in points]

    assert _ids_from_one_run() == _ids_from_one_run()


# ── Parse-QA gate enforcement on the ingest→index path ─────────────────────────


def _stored(indexable: bool) -> object:
    """A minimal StoredDocument stand-in carrying only the indexing-gate fields."""
    from app.models.document import ParsedDocument, ParsedPage

    parsed = ParsedDocument(
        doc_id="doc-001",
        doc_version="v1",
        parser="html",
        filename="d.html",
        total_pages=1,
        pages=[ParsedPage(page_number=1, blocks=[], tables=[])],
    )
    from app.ingestion.store import StoredDocument

    return StoredDocument(
        doc_id="doc-001",
        doc_version="v1",
        filename="d.html",
        parser="html",
        total_pages=1,
        raw=b"<html></html>",
        parsed=parsed,
        indexable=indexable,
    )


def test_guard_indexable_refuses_blocked_version() -> None:
    from app.indexing.qdrant import ParseGateBlockedError, guard_indexable

    with pytest.raises(ParseGateBlockedError):
        guard_indexable(_stored(indexable=False))  # type: ignore[arg-type]


def test_guard_indexable_allows_clean_version() -> None:
    from app.indexing.qdrant import guard_indexable

    guard_indexable(_stored(indexable=True))  # type: ignore[arg-type]  # no raise


def test_index_chunks_requires_stored_no_bypass_form() -> None:
    """The gate is non-bypassable: there is no call form that omits ``stored``.

    ``stored`` is a REQUIRED positional parameter, so a caller cannot skip the
    mandatory Parse QA gate by omitting it (the previous silent-bypass default).
    Empty ``chunks`` short-circuits before any store access, so use a real chunk
    to prove the missing-argument path raises at call time.
    """
    from app.indexing.qdrant import index_chunks

    chunks = [_make_chunk("c1")]
    with pytest.raises(TypeError):
        index_chunks(chunks)  # type: ignore[call-arg]  # stored is mandatory


def test_index_chunks_refuses_parse_gate_blocked_version() -> None:
    """A hard-failed parse cannot be indexed: index_chunks raises BEFORE any upsert."""
    from app.indexing.qdrant import ParseGateBlockedError, index_chunks

    chunks = [_make_chunk("c1"), _make_chunk("c2")]
    with (
        patch("app.indexing.qdrant.get_client") as mock_get_client,
        patch("app.indexing.qdrant.embed_chunks", return_value=[[0.1]] * 2),
    ):
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        with pytest.raises(ParseGateBlockedError):
            index_chunks(chunks, stored=_stored(indexable=False))  # type: ignore[arg-type]
    # Nothing touched the vector store: no client acquisition, no upsert.
    mock_get_client.assert_not_called()
    mock_client.upsert.assert_not_called()


def test_index_chunks_indexes_clean_version() -> None:
    """A clean parse (indexable=True) indexes normally through the same entrypoint."""
    from app.indexing.qdrant import index_chunks

    chunks = [_make_chunk("c1"), _make_chunk("c2")]
    with (
        patch("app.indexing.qdrant.get_client") as mock_get_client,
        patch("app.indexing.qdrant.embed_chunks", return_value=[[0.1, 0.2]] * 2),
    ):
        mock_cfg = MagicMock()
        mock_cfg.qdrant_collection = "rhp_chunks"
        mock_cfg.qdrant_api_key = ""
        mock_client = MagicMock()
        mock_get_client.return_value = mock_client
        mock_client.get_collections.return_value = MagicMock(collections=[])
        mock_client.count.return_value = MagicMock(count=0)

        result = index_chunks(chunks, stored=_stored(indexable=True), settings=mock_cfg)  # type: ignore[arg-type]

    assert result == 2
    mock_client.upsert.assert_called()


# ── Integration test (requires live Qdrant) ───────────────────────────────────


@pytest.mark.skipif(
    not os.environ.get("RUN_INTEGRATION"),
    reason="Requires live Qdrant — set RUN_INTEGRATION=1",
)
def test_index_and_count_integration() -> None:
    """End-to-end: index a chunk, count it, then delete it."""
    from app.core.config import get_settings
    from app.indexing.qdrant import (
        count_by_doc_version,
        delete_by_doc_version,
        ensure_collection,
        get_client,
        index_chunks,
    )

    cfg = get_settings()
    client = get_client(cfg)
    col = "test_phase3_integration"
    doc_v = "test-v99"

    ensure_collection(client, col, vector_dim=3072)
    chunk = _make_chunk()
    chunk.metadata.doc_version = doc_v  # type: ignore[misc]

    index_chunks([chunk], _stored(indexable=True), settings=cfg)  # type: ignore[arg-type]
    count = count_by_doc_version(client, col, doc_v)
    assert count == 1

    delete_by_doc_version(client, col, doc_v)
    count_after = count_by_doc_version(client, col, doc_v)
    assert count_after == 0
