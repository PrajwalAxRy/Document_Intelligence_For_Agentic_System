"""Pydantic models for structure-aware chunks with provenance metadata."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from app.models.document import ParsedTable


class ChunkType(StrEnum):
    text = "text"
    table = "table"
    footnote = "footnote"


class ChunkMetadata(BaseModel):
    """Rich provenance attached to every chunk."""

    doc_id: str
    doc_version: str
    parser: str
    page_start: int
    page_end: int
    section: str | None = None
    section_path: str | None = None
    parent_node_id: str | None = None
    node_id: str | None = None
    content_type: ChunkType
    entities: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    bbox: list[float] | None = None
    table_id: str | None = None
    char_count: int = 0


class Chunk(BaseModel):
    """A single retrievable unit with text and full provenance."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata
    table: ParsedTable | None = None

    @property
    def is_table(self) -> bool:
        return self.metadata.content_type == ChunkType.table


class ParentMap(BaseModel):
    """Maps each chunk_id → its ancestor node_ids (child → section → chapter → doc)."""

    doc_version: str
    # chunk_id → list of ancestor node_ids, root-first
    ancestors: dict[str, list[str]] = Field(default_factory=dict)

    def get_ancestors(self, chunk_id: str) -> list[str]:
        return self.ancestors.get(chunk_id, [])
