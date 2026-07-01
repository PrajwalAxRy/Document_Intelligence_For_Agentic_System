"""Build the document structure tree from parsed document artifacts.

The tree mirrors the heading hierarchy found in the parsed blocks:
  Document → Chapter (H1) → Section (H2) → Subsection (H3/H4)
  → Paragraph / Table / Footnote (leaf)

Reference edges are extracted from patterns like "See Note 24", "Refer to
Section 3.1", "continued on page N", etc.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from app.models.document import ContentType, HeadingLevel, ParsedBlock, ParsedDocument, ParsedTable
from app.models.structure import (
    DocumentNode,
    DocumentTree,
    NodeType,
    RefEdgeType,
    ReferenceEdge,
    SourceSpan,
)

# ── Reference pattern definitions ─────────────────────────────────────────────

_REF_PATTERNS: list[tuple[str, RefEdgeType]] = [
    (r"\bsee\s+note\s+(\d+)", RefEdgeType.references),
    (r"\brefer(?:red)?\s+to\s+note\s+(\d+)", RefEdgeType.references),
    (r"\bnote\s+(\d+)\b", RefEdgeType.cites),
    (r"\bsection\s+(\d+(?:\.\d+)*)\b", RefEdgeType.references),
    (r"\bcontinued\s+on\s+(?:page\s+)?(\d+)", RefEdgeType.continued_on),
]

_COMPILED = [(re.compile(p, re.IGNORECASE), kind) for p, kind in _REF_PATTERNS]

# ── Heading → NodeType mapping ────────────────────────────────────────────────

_HEADING_NODE_TYPE: dict[HeadingLevel, NodeType] = {
    HeadingLevel.h1: NodeType.chapter,
    HeadingLevel.h2: NodeType.section,
    HeadingLevel.h3: NodeType.subsection,
    HeadingLevel.h4: NodeType.subsection,
}


def _make_id(prefix: str = "node") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _block_to_node_type(block: ParsedBlock) -> NodeType:
    if block.content_type == ContentType.heading and block.heading_level is not None:
        return _HEADING_NODE_TYPE.get(block.heading_level, NodeType.section)
    if block.content_type == ContentType.table:
        return NodeType.table
    if block.content_type == ContentType.footnote:
        return NodeType.footnote
    return NodeType.paragraph


def _extract_reference_edges(
    source_id: str,
    text: str,
    page: int,
    section: str | None,
    node_lookup: dict[str, str],
) -> list[ReferenceEdge]:
    """Scan text for cross-reference patterns and emit ReferenceEdge objects.

    node_lookup maps anchor key (e.g. 'note-24', 'section-3.1') to node_id.
    Edges whose targets are not yet in node_lookup are emitted with a
    placeholder target_id prefixed with 'unresolved:'.
    """
    edges: list[ReferenceEdge] = []
    for pattern, edge_type in _COMPILED:
        for m in pattern.finditer(text):
            anchor = m.group(0)
            ref_key = _normalize_ref_key(m.group(1), edge_type)
            target_id = node_lookup.get(ref_key, f"unresolved:{ref_key}")
            edges.append(
                ReferenceEdge(
                    edge_id=_make_id("edge"),
                    source_id=source_id,
                    target_id=target_id,
                    edge_type=edge_type,
                    anchor_text=anchor,
                    span=SourceSpan(page=page, section=section),
                )
            )
    return edges


def _normalize_ref_key(capture: str, edge_type: RefEdgeType) -> str:
    capture = capture.strip().lower()
    if edge_type in (RefEdgeType.references, RefEdgeType.cites):
        return f"note-{capture}"
    if edge_type == RefEdgeType.continued_on:
        return f"page-{capture}"
    return capture


def _resolve_unresolved_edges(
    edges: list[ReferenceEdge],
    node_lookup: dict[str, str],
) -> list[ReferenceEdge]:
    """Try to resolve any 'unresolved:*' target IDs after the full tree is built."""
    resolved: list[ReferenceEdge] = []
    for edge in edges:
        if edge.target_id.startswith("unresolved:"):
            key = edge.target_id.removeprefix("unresolved:")
            target_id = node_lookup.get(key, edge.target_id)
            resolved.append(edge.model_copy(update={"target_id": target_id}))
        else:
            resolved.append(edge)
    return resolved


# ── Main builder ──────────────────────────────────────────────────────────────


def build_tree(doc: ParsedDocument) -> DocumentTree:
    """Build the DocumentTree from a ParsedDocument.

    Algorithm:
    1. Walk blocks in reading order; maintain a heading-level stack to assign parents.
    2. Collect table and footnote nodes in-place.
    3. Extract reference edges from all block texts.
    4. Resolve unresolved edge targets.
    """
    root_id = _make_id("root")
    root = DocumentNode(
        node_id=root_id,
        doc_version=doc.doc_version,
        node_type=NodeType.document,
        title=doc.filename,
        page_start=1,
        page_end=doc.total_pages,
        metadata={"doc_id": doc.doc_id, "parser": doc.parser},
    )

    nodes: dict[str, DocumentNode] = {root_id: root}
    node_lookup: dict[str, str] = {}
    edges: list[ReferenceEdge] = []

    # Stack of (heading_level_int, node_id); 0 = root
    heading_stack: list[tuple[int, str]] = [(0, root_id)]

    def current_parent_id(level: int) -> str:
        while len(heading_stack) > 1 and heading_stack[-1][0] >= level:
            heading_stack.pop()
        return heading_stack[-1][1]

    def attach_child(parent_id: str, child_id: str) -> None:
        parent = nodes[parent_id]
        if child_id not in parent.children_ids:
            parent.children_ids.append(child_id)

    table_map: dict[str, ParsedTable] = {t.table_id: t for t in doc.all_tables()}

    for block in sorted(doc.all_blocks(), key=lambda b: (b.page, b.reading_order)):
        node_type = _block_to_node_type(block)
        node_id = _make_id("node")
        section: str | None = None

        if node_type in (NodeType.chapter, NodeType.section, NodeType.subsection):
            level_int = _heading_level_int(block.heading_level)
            parent_id = current_parent_id(level_int)
            section = block.text.strip()[:120]
            heading_stack.append((level_int, node_id))
            # Register heading for reference resolution
            heading_key = _normalize_section_key(section)
            if heading_key:
                node_lookup[heading_key] = node_id
        else:
            parent_id = heading_stack[-1][1]

        parent_node = nodes.get(parent_id)
        section_path = _build_section_path(nodes, parent_id) if parent_node else None

        extra: dict[str, Any] = {}
        if node_type == NodeType.table and block.table_id:
            extra["table_id"] = block.table_id
            tbl = table_map.get(block.table_id)
            if tbl:
                node_lookup[f"table-{block.table_id}"] = node_id
                # Register note-style tables: e.g. "Note 24" in caption
                if tbl.caption:
                    note_match = re.search(r"note\s+(\d+)", tbl.caption, re.IGNORECASE)
                    if note_match:
                        node_lookup[f"note-{note_match.group(1)}"] = node_id
        if node_type == NodeType.footnote and block.footnote_id:
            extra["footnote_id"] = block.footnote_id
            node_lookup[f"note-{block.footnote_id}"] = node_id

        node = DocumentNode(
            node_id=node_id,
            doc_version=doc.doc_version,
            node_type=node_type,
            title=(
                block.text[:120]
                if node_type not in (NodeType.paragraph, NodeType.footnote)
                else None
            ),
            text=block.text,
            page_start=block.page,
            page_end=block.page,
            section_path=section_path,
            parent_id=parent_id,
            **extra,
        )
        nodes[node_id] = node
        attach_child(parent_id, node_id)

        if block.text:
            block_edges = _extract_reference_edges(
                node_id, block.text, block.page, section, node_lookup
            )
            edges.extend(block_edges)

    # Second pass: resolve edges whose targets were not yet known
    edges = _resolve_unresolved_edges(edges, node_lookup)

    # Propagate page_end up the tree (simple: max of children page_end)
    _propagate_page_ends(root_id, nodes)

    return DocumentTree(
        doc_version=doc.doc_version,
        root_id=root_id,
        nodes=nodes,
        edges=edges,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


_HEADING_LEVEL_INT: dict[HeadingLevel, int] = {
    HeadingLevel.h1: 1,
    HeadingLevel.h2: 2,
    HeadingLevel.h3: 3,
    HeadingLevel.h4: 4,
}


def _heading_level_int(level: HeadingLevel | None) -> int:
    if level is None:
        return 2
    return _HEADING_LEVEL_INT.get(level, 2)


def _normalize_section_key(heading: str) -> str | None:
    """Turn 'Section 3.1 Risk Factors' → 'section-3.1'."""
    m = re.match(r"section\s+(\d+(?:\.\d+)*)", heading, re.IGNORECASE)
    if m:
        return f"section-{m.group(1)}"
    return None


def _build_section_path(nodes: dict[str, DocumentNode], node_id: str) -> str:
    parts: list[str] = []
    current_id: str | None = node_id
    while current_id:
        n = nodes.get(current_id)
        if n is None:
            break
        if n.title:
            parts.insert(0, n.title)
        current_id = n.parent_id
    return " > ".join(parts) if parts else ""


def _propagate_page_ends(root_id: str, nodes: dict[str, DocumentNode]) -> None:
    """Post-order DFS to set page_end = max(children page_end)."""

    def dfs(node_id: str) -> int:
        node = nodes[node_id]
        if not node.children_ids:
            return node.page_end or node.page_start or 1
        max_page = node.page_end or 1
        for cid in node.children_ids:
            child_max = dfs(cid)
            if child_max > max_page:
                max_page = child_max
        node.page_end = max_page
        return max_page

    dfs(root_id)
