"""Qdrant collection management — create, upsert, idempotent index (Milestone 3.1)."""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.pipeline import embed_chunks
from app.models.chunks import Chunk

log = get_logger(__name__)

# Embedding dimension for text-embedding-3-large (OpenAI) and voyage-finance-2.
# If you switch models, update this constant and recreate the collection.
_VECTOR_DIM = 3072


def get_client(settings: Settings | None = None) -> QdrantClient:
    cfg = settings or get_settings()
    return QdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key or None,
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_dim: int = _VECTOR_DIM,
) -> None:
    """Create the collection if it does not already exist."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
    )
    log.info("qdrant_collection_created", collection=collection_name, dim=vector_dim)


def count_by_doc_version(
    client: QdrantClient,
    collection_name: str,
    doc_version: str,
) -> int:
    """Return the number of points already indexed for this doc_version."""
    result = client.count(
        collection_name=collection_name,
        count_filter=Filter(
            must=[FieldCondition(key="doc_version", match=MatchValue(value=doc_version))]
        ),
        exact=True,
    )
    return result.count


def _chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
    m = chunk.metadata
    payload: dict[str, Any] = {
        "chunk_id": chunk.chunk_id,
        "doc_id": m.doc_id,
        "doc_version": m.doc_version,
        "parser": m.parser,
        "page_start": m.page_start,
        "page_end": m.page_end,
        "section": m.section,
        "section_path": m.section_path,
        "parent_node_id": m.parent_node_id,
        "node_id": m.node_id,
        "content_type": m.content_type,
        "entities": m.entities,
        "references": m.references,
        "table_id": m.table_id,
        "char_count": m.char_count,
        "text": chunk.text,
    }
    if m.bbox:
        payload["bbox"] = m.bbox
    return payload


def index_chunks(
    chunks: list[Chunk],
    *,
    settings: Settings | None = None,
    batch_size: int = 100,
    vector_dim: int = _VECTOR_DIM,
) -> int:
    """Embed and upsert chunks into Qdrant.  Returns total points upserted.

    Idempotent: if all chunks for a doc_version are already indexed, skips upsert.
    """
    if not chunks:
        return 0

    cfg = settings or get_settings()
    client = get_client(cfg)
    collection = cfg.qdrant_collection

    ensure_collection(client, collection, vector_dim=vector_dim)

    doc_version = chunks[0].metadata.doc_version
    existing = count_by_doc_version(client, collection, doc_version)
    if existing >= len(chunks):
        log.info("qdrant_skip_already_indexed", doc_version=doc_version, count=existing)
        return existing

    log.info("qdrant_indexing_start", doc_version=doc_version, total=len(chunks))
    embeddings = embed_chunks(chunks, batch_size=batch_size)

    total_upserted = 0
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_vecs = embeddings[i : i + batch_size]
        points = [
            PointStruct(
                id=abs(hash(c.chunk_id)) % (2**63),
                vector=vec,
                payload=_chunk_to_payload(c),
            )
            for c, vec in zip(batch_chunks, batch_vecs, strict=True)
        ]
        client.upsert(collection_name=collection, points=points)
        total_upserted += len(points)

    log.info("qdrant_indexing_done", doc_version=doc_version, upserted=total_upserted)
    return total_upserted


def delete_by_doc_version(
    client: QdrantClient,
    collection_name: str,
    doc_version: str,
) -> None:
    """Remove all points for a given doc_version (for re-index)."""
    from qdrant_client.models import FilterSelector

    client.delete(
        collection_name=collection_name,
        points_selector=FilterSelector(
            filter=Filter(
                must=[FieldCondition(key="doc_version", match=MatchValue(value=doc_version))]
            )
        ),
    )
    log.info("qdrant_deleted", doc_version=doc_version, collection=collection_name)
