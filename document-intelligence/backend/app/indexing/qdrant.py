"""Qdrant collection management — create, upsert, idempotent index (Milestone 3.1)."""

from __future__ import annotations

import hashlib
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
from app.ingestion.store import StoredDocument
from app.models.chunks import Chunk

log = get_logger(__name__)


class ParseGateBlockedError(RuntimeError):
    """Raised when indexing is attempted for a version the Parse QA gate blocked.

    The mandatory Parse QA gate (Milestone 1.4) marks a hard-failed version
    ``indexable=False`` at ingest. This is the ENFORCEMENT: the indexing entrypoint
    refuses such a version so a mis-parse (arithmetic contradiction / zero
    coverage) can never reach the vector store. A wrong number from a mis-parsed
    cell is worse than "I don't know".
    """


def guard_indexable(stored: StoredDocument) -> None:
    """Refuse to index a version the Parse QA gate hard-failed (``indexable=False``).

    Called by the indexing entrypoint before any embedding/upsert. Raising here is
    the hard ingest→index guard that makes the Parse QA gate actually block
    indexing, rather than blocking only by accident.
    """
    if not stored.indexable:
        report = stored.parse_qa_report
        errors = len(report.error_issues) if report is not None else 0
        log.warning(
            "index_refused_parse_gate",
            doc_id=stored.doc_id,
            doc_version=stored.doc_version,
            errors=errors,
        )
        raise ParseGateBlockedError(
            f"Refusing to index doc_version={stored.doc_version!r}: the Parse QA gate "
            f"hard-failed ({errors} error issue(s)) and the version is marked "
            "indexable=False under parse_qa_block_on_fail. Resolve the parse (or "
            "disable the block policy) before indexing."
        )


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


def stable_point_id(chunk: Chunk) -> int:
    """Derive a STABLE, collision-resistant Qdrant point id from a chunk.

    Qdrant upserts key on the point id, so re-indexing must map a given chunk to
    the SAME id every time or it creates a duplicate point instead of overwriting.
    ``hash()`` on a ``str`` is salted per process (``PYTHONHASHSEED``), so it is
    non-deterministic across restarts — using it here silently duplicated vectors
    on re-index and broke reproducibility.

    The id is derived from ``(doc_version, chunk_id)`` via SHA-1 (a stable digest,
    not a security use): the version is included so the same logical chunk id in
    two document versions maps to distinct points. The digest is truncated to 60
    bits, which fits Qdrant's unsigned-64 id space with ample collision margin for
    a single-corpus index.
    """
    m = chunk.metadata
    key = f"{m.doc_version}:{chunk.chunk_id}".encode()
    return int(hashlib.sha1(key).hexdigest()[:15], 16)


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
    stored: StoredDocument,
    *,
    settings: Settings | None = None,
    batch_size: int = 100,
    vector_dim: int = _VECTOR_DIM,
) -> int:
    """Embed and upsert chunks into Qdrant.  Returns total points upserted.

    Idempotent: if all chunks for a doc_version are already indexed, skips upsert.

    ``stored`` is REQUIRED and is passed through the mandatory Parse QA gate
    (:func:`guard_indexable`) BEFORE any embedding/upsert: a version the gate
    hard-failed (``indexable=False``) raises :class:`ParseGateBlockedError` and
    nothing is indexed. Making the parameter mandatory (rather than optional) is
    what makes the gate non-bypassable — there is no call form that skips it, so a
    mis-parse can never reach the vector store by accident.
    """
    if not chunks:
        return 0

    guard_indexable(stored)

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
                id=stable_point_id(c),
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
