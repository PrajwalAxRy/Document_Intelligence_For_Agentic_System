"""Pydantic models for parsed document artifacts.

These represent the output contract of the ingestion/parsing phase (Phase 1).
Phase 2 modules consume these models; Phase 1 implementations must satisfy them.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ContentType(StrEnum):
    paragraph = "paragraph"
    heading = "heading"
    table = "table"
    footnote = "footnote"
    list_item = "list_item"
    caption = "caption"
    unknown = "unknown"


class HeadingLevel(StrEnum):
    h1 = "h1"
    h2 = "h2"
    h3 = "h3"
    h4 = "h4"


class TableCell(BaseModel):
    """A single cell in a parsed table."""

    row: int
    col: int
    text: str
    is_header: bool = False
    numeric_value: float | None = None
    colspan: int = 1
    rowspan: int = 1


class ParsedTable(BaseModel):
    """A table extracted from the document, stored as structured cells."""

    table_id: str
    page: int
    section: str | None = None
    bbox: list[float] | None = None
    caption: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: int = 0
    cols: int = 0
    cells: list[TableCell] = Field(default_factory=list)
    raw_markdown: str | None = None

    def get_cell(self, row: int, col: int) -> TableCell | None:
        for cell in self.cells:
            if cell.row == row and cell.col == col:
                return cell
        return None

    def numeric_column(self, col: int) -> list[float]:
        """Return all non-None numeric values in a column."""
        return [c.numeric_value for c in self.cells if c.col == col and c.numeric_value is not None]


class ParsedBlock(BaseModel):
    """A single content block on a page (paragraph, heading, table ref, etc.)."""

    block_id: str
    page: int
    content_type: ContentType
    text: str
    bbox: list[float] | None = None
    heading_level: HeadingLevel | None = None
    table_id: str | None = None
    confidence: float = 1.0
    reading_order: int = 0
    footnote_id: str | None = None


class ParsedPage(BaseModel):
    """All content extracted from a single page."""

    page_number: int
    blocks: list[ParsedBlock] = Field(default_factory=list)
    tables: list[ParsedTable] = Field(default_factory=list)
    width: float | None = None
    height: float | None = None
    has_errors: bool = False
    error_notes: list[str] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """Full multi-representation output of the parser for a document version."""

    doc_id: str
    doc_version: str
    parser: str
    filename: str
    total_pages: int
    pages: list[ParsedPage] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def all_blocks(self) -> list[ParsedBlock]:
        return [block for page in self.pages for block in page.blocks]

    def all_tables(self) -> list[ParsedTable]:
        return [table for page in self.pages for table in page.tables]
