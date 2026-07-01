"""Dense vector search via Qdrant (Milestone 3.2)."""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.core.config import Settings, get_settings
from app.core.llm import embed
from app.core.logging import get_logger
from app.indexing.qdrant import get_client
from app.models.chunks import ChunkMetadata, ChunkType
from app.models.retrieval import SearchResult

log = get_logger(__name__)


def dense_search(
    query: str,
    doc_version: str,
    *,
    top_k: int = 20,
    settings: Settings | None = None,
    client: QdrantClient | None = None,
) -> list[SearchResult]:
    """Embed the query and return the top_k nearest chunks from Qdrant.

    Every result carries full provenance metadata and is labelled source='dense'.
    """
    cfg = settings or get_settings()
    qdrant = client or get_client(cfg)

    query_vec = embed([query], settings=cfg)[0]

    response = qdrant.query_points(
        collection_name=cfg.qdrant_collection,
        query=query_vec,
        query_filter=Filter(
            must=[FieldCondition(key="doc_version", match=MatchValue(value=doc_version))]
        ),
        limit=top_k,
        with_payload=True,
    )
    hits = response.points

    results: list[SearchResult] = []
    for rank, hit in enumerate(hits, start=1):
        p = hit.payload or {}
        meta = ChunkMetadata(
            doc_id=p.get("doc_id", ""),
            doc_version=p.get("doc_version", doc_version),
            parser=p.get("parser", ""),
            page_start=p.get("page_start", 1),
            page_end=p.get("page_end", 1),
            section=p.get("section"),
            section_path=p.get("section_path"),
            parent_node_id=p.get("parent_node_id"),
            node_id=p.get("node_id"),
            content_type=ChunkType(p.get("content_type", "text")),
            entities=p.get("entities", []),
            references=p.get("references", []),
            bbox=p.get("bbox"),
            table_id=p.get("table_id"),
            char_count=p.get("char_count", 0),
        )
        results.append(
            SearchResult(
                chunk_id=p.get("chunk_id", str(hit.id)),
                text=p.get("text", ""),
                score=float(hit.score),
                metadata=meta,
                source="dense",
                rank=rank,
            )
        )

    log.debug("dense_search", query_len=len(query), doc_version=doc_version, hits=len(results))
    return results
