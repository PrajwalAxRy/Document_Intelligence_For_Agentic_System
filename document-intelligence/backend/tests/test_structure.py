"""Tests for Milestone 2.1 — document structure tree and reference edges."""

from __future__ import annotations

from app.models.document import (
    ContentType,
    HeadingLevel,
    ParsedBlock,
    ParsedDocument,
    ParsedPage,
    ParsedTable,
    TableCell,
)
from app.models.structure import NodeType, RefEdgeType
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


def _simple_doc() -> ParsedDocument:
    """A small two-page document with headings, paragraphs, a table, and a footnote."""
    p1 = ParsedPage(
        page_number=1,
        blocks=[
            _block("b1", 1, "Risk Factors", ContentType.heading, HeadingLevel.h1, 0),
            _block("b2", 1, "Market Risk", ContentType.heading, HeadingLevel.h2, 1),
            _block(
                "b3",
                1,
                "Rising interest rates may affect the company. See Note 1.",
                ContentType.paragraph,
                reading_order=2,
            ),
        ],
        tables=[],
    )
    p2 = ParsedPage(
        page_number=2,
        blocks=[
            _block("b4", 2, "Financials", ContentType.heading, HeadingLevel.h1, 0),
            _block("b5", 2, "Income Statement", ContentType.heading, HeadingLevel.h2, 1),
            _block(
                "b6", 2, "Revenue for FY24 is ₹1,200 crore.", ContentType.paragraph, reading_order=2
            ),
            _block(
                "b7",
                2,
                "Note 1 – Interest rate risk details.",
                ContentType.footnote,
                reading_order=3,
                footnote_id="1",
            ),
            _block("b8", 2, "TABLE_INCOME", ContentType.table, reading_order=4, table_id="tbl-001"),
        ],
        tables=[
            ParsedTable(
                table_id="tbl-001",
                page=2,
                caption="Note 1 Income Statement",
                headers=["Year", "Revenue"],
                rows=2,
                cols=2,
                cells=[
                    TableCell(row=0, col=0, text="FY23", is_header=False),
                    TableCell(row=0, col=1, text="1000", is_header=False, numeric_value=1000.0),
                    TableCell(row=1, col=0, text="FY24", is_header=False),
                    TableCell(row=1, col=1, text="1200", is_header=False, numeric_value=1200.0),
                ],
            )
        ],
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


def test_tree_has_root() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    root = tree.get_node(tree.root_id)
    assert root is not None
    assert root.node_type == NodeType.document


def test_tree_top_level_chapters() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    root = tree.get_node(tree.root_id)
    assert root is not None
    chapters = [n for n in tree.children(tree.root_id) if n.node_type == NodeType.chapter]
    titles = {c.title for c in chapters}
    assert "Risk Factors" in titles
    assert "Financials" in titles


def test_tree_section_under_chapter() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    # Find the "Risk Factors" chapter
    risk_chapter = next((n for n in tree.nodes.values() if n.title == "Risk Factors"), None)
    assert risk_chapter is not None
    children = tree.children(risk_chapter.node_id)
    section_titles = {c.title for c in children if c.node_type == NodeType.section}
    assert "Market Risk" in section_titles


def test_tree_covers_all_pages() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    root = tree.get_node(tree.root_id)
    assert root is not None
    assert root.page_end == 2


def test_reference_edge_emitted_for_see_note() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    # At least one edge with type=references or cites should exist
    ref_edges = [
        e for e in tree.edges if e.edge_type in (RefEdgeType.references, RefEdgeType.cites)
    ]
    assert len(ref_edges) > 0


def test_see_note_edge_resolves_to_footnote_node() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    # Footnote "1" is registered; edge from b3 text "See Note 1" should resolve
    footnote_nodes = [n for n in tree.nodes.values() if n.node_type == NodeType.footnote]
    assert len(footnote_nodes) == 1
    footnote_id = footnote_nodes[0].node_id

    resolved_edges = [
        e
        for e in tree.edges
        if e.target_id == footnote_id and e.edge_type in (RefEdgeType.references, RefEdgeType.cites)
    ]
    assert len(resolved_edges) >= 1, "Edge from 'See Note 1' should resolve to footnote node"


def test_table_node_created() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    table_nodes = [n for n in tree.nodes.values() if n.node_type == NodeType.table]
    assert len(table_nodes) == 1
    assert table_nodes[0].table_id == "tbl-001"


def test_ancestors_path() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    # A paragraph under "Market Risk" > "Risk Factors" > document should have ancestors
    market_risk = next((n for n in tree.nodes.values() if n.title == "Market Risk"), None)
    assert market_risk is not None
    ancestors = tree.ancestors(market_risk.node_id)
    ancestor_types = {a.node_type for a in ancestors}
    assert NodeType.document in ancestor_types


def test_all_nodes_have_doc_version() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    for node in tree.nodes.values():
        assert node.doc_version == "v1"


def test_document_tree_children_consistency() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    for node in tree.nodes.values():
        for child_id in node.children_ids:
            assert child_id in tree.nodes
            child = tree.nodes[child_id]
            assert child.parent_id == node.node_id
