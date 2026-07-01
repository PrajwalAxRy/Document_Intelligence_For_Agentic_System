"""Tests for Milestone 2.3 — structure-aware chunking with provenance metadata."""

from __future__ import annotations

from app.chunking.chunker import chunk_document
from app.models.chunks import ChunkType, ParentMap
from app.models.document import (
    ContentType,
    HeadingLevel,
    ParsedBlock,
    ParsedDocument,
    ParsedPage,
    ParsedTable,
    TableCell,
)
from app.structure.tree import build_tree

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _block(
    block_id: str,
    page: int,
    text: str,
    content_type: ContentType = ContentType.paragraph,
    heading_level: HeadingLevel | None = None,
    reading_order: int = 0,
    table_id: str | None = None,
    footnote_id: str | None = None,
) -> ParsedBlock:
    return ParsedBlock(
        block_id=block_id,
        page=page,
        content_type=content_type,
        text=text,
        heading_level=heading_level,
        reading_order=reading_order,
        table_id=table_id,
        footnote_id=footnote_id,
    )


def _sample_doc() -> ParsedDocument:
    table = ParsedTable(
        table_id="tbl-001",
        page=2,
        caption="Income Statement FY24",
        headers=["Year", "Revenue (₹ Cr)", "PAT (₹ Cr)"],
        rows=2,
        cols=3,
        cells=[
            TableCell(row=0, col=0, text="FY23", numeric_value=None),
            TableCell(row=0, col=1, text="1000", numeric_value=1000.0),
            TableCell(row=0, col=2, text="120", numeric_value=120.0),
            TableCell(row=1, col=0, text="FY24", numeric_value=None),
            TableCell(row=1, col=1, text="1200", numeric_value=1200.0),
            TableCell(row=1, col=2, text="160", numeric_value=160.0),
        ],
    )
    p1 = ParsedPage(
        page_number=1,
        blocks=[
            _block("b1", 1, "Risk Factors", ContentType.heading, HeadingLevel.h1, 0),
            _block("b2", 1, "Market Risk", ContentType.heading, HeadingLevel.h2, 1),
            _block(
                "b3",
                1,
                "Rising interest rates could materially affect the company.",
                ContentType.paragraph,
                reading_order=2,
            ),
            _block("b4", 1, "Liquidity Risk", ContentType.heading, HeadingLevel.h2, 3),
            _block(
                "b5",
                1,
                "Insufficient liquidity may impair operations.",
                ContentType.paragraph,
                reading_order=4,
            ),
        ],
    )
    p2 = ParsedPage(
        page_number=2,
        blocks=[
            _block("b6", 2, "Financial Statements", ContentType.heading, HeadingLevel.h1, 0),
            _block("b7", 2, "TABLE_INCOME", ContentType.table, reading_order=1, table_id="tbl-001"),
            _block(
                "b8",
                2,
                "1 – Audit observations are provided above.",
                ContentType.footnote,
                reading_order=2,
                footnote_id="1",
            ),
        ],
        tables=[table],
    )
    return ParsedDocument(
        doc_id="doc-001",
        doc_version="v1",
        parser="mistral",
        filename="sample.pdf",
        total_pages=2,
        pages=[p1, p2],
    )


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_chunks_produced() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, parent_map = chunk_document(doc, tree)
    assert len(chunks) > 0


def test_table_is_single_chunk() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    table_chunks = [c for c in chunks if c.is_table]
    assert len(table_chunks) == 1
    assert table_chunks[0].metadata.table_id == "tbl-001"


def test_table_chunk_has_parsed_table_object() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    table_chunk = next(c for c in chunks if c.is_table)
    assert table_chunk.table is not None
    assert table_chunk.table.table_id == "tbl-001"
    assert table_chunk.table.numeric_column(1) == [1000.0, 1200.0]


def test_text_chunks_have_provenance() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    text_chunks = [c for c in chunks if not c.is_table]
    for c in text_chunks:
        m = c.metadata
        assert m.doc_id == "doc-001"
        assert m.doc_version == "v1"
        assert m.parser == "mistral"
        assert m.page_start >= 1
        assert m.char_count > 0


def test_coverage_no_text_dropped() -> None:
    """Every paragraph block's text must appear in at least one chunk."""
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    all_chunk_text = " ".join(c.text for c in chunks)

    paragraph_texts = [
        "Rising interest rates could materially affect the company.",
        "Insufficient liquidity may impair operations.",
    ]
    for expected in paragraph_texts:
        assert expected in all_chunk_text, f"Text not found in any chunk: {expected!r}"


def test_table_not_split() -> None:
    """Table chunks must never have content_type=text."""
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    for c in chunks:
        if c.metadata.table_id:
            assert c.metadata.content_type == ChunkType.table


def test_parent_map_populated() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, parent_map = chunk_document(doc, tree)
    assert isinstance(parent_map, ParentMap)
    for chunk in chunks:
        assert chunk.chunk_id in parent_map.ancestors


def test_footnote_chunk_content_type() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    footnote_chunks = [c for c in chunks if c.metadata.content_type == ChunkType.footnote]
    assert len(footnote_chunks) >= 1


def test_long_text_split_into_multiple_chunks() -> None:
    """A very long paragraph must be split into multiple chunks."""
    long_text = "The company faces various market risks. " * 100  # ~4000 chars
    p = ParsedPage(
        page_number=1,
        blocks=[_block("b1", 1, long_text, ContentType.paragraph, reading_order=0)],
    )
    doc = ParsedDocument(
        doc_id="doc-long",
        doc_version="v1",
        parser="mistral",
        filename="long.pdf",
        total_pages=1,
        pages=[p],
    )
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree, max_chunk_chars=1000)
    assert len(chunks) >= 2


def test_chunk_count_is_reproducible() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks1, _ = chunk_document(doc, tree)
    chunks2, _ = chunk_document(doc, tree)
    # Chunk count must be stable across identical runs
    assert len(chunks1) == len(chunks2)


def test_table_chunk_text_contains_headers() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)
    table_chunk = next(c for c in chunks if c.is_table)
    assert "Revenue" in table_chunk.text
