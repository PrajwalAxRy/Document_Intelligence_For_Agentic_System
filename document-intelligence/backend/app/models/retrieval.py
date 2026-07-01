"""Pydantic models for retrieval results and queries (Phase 3)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.models.chunks import Chunk, ChunkMetadata


class SearchResult(BaseModel):
    """A single retrieved chunk with a relevance score and source label."""

    chunk_id: str
    text: str
    score: float
    metadata: ChunkMetadata
    source: str = "unknown"  # "dense" | "bm25" | "hybrid" | "reranked"
    rank: int = 0

    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float, source: str = "unknown") -> SearchResult:
        return cls(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=score,
            metadata=chunk.metadata,
            source=source,
        )


class RetrievalQuery(BaseModel):
    """Input to the retrieve() entrypoint."""

    question: str
    doc_version: str
    top_k: int = Field(default=10, ge=1, le=100)
    rerank: bool = True
    expand: bool = True
