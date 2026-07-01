"""Structure-aware chunker (Milestone 2.3).

Key invariants enforced:
- Tables are never split — each table is a single chunk with its structured object.
- Chunks respect section boundaries — text does not cross headings.
- Every chunk carries complete provenance metadata (schema-validated by Pydantic).
- Table chunks include the arithmetic-checked ParsedTable object.
- Coverage: all document text is chunked (no dropped pages or paragraphs).
"""

from __future__ import annotations

import uuid

from app.models.chunks import Chunk, ChunkMetadata, ChunkType, ParentMap
from app.models.document import ParsedDocument, ParsedTable
from app.models.entities import EntityStore
from app.models.structure import DocumentNode, DocumentTree, NodeType


def _make_id(prefix: str = "chunk") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _section_path(tree: DocumentTree, node_id: str) -> str:
    return tree.section_path_for(node_id)


def _ancestor_ids(tree: DocumentTree, node_id: str) -> list[str]:
    """Root-first list of ancestor node IDs (not including node_id itself)."""
    return [a.node_id for a in tree.ancestors(node_id)]


def _entity_names_for_node(
    node_id: str,
    entity_store: EntityStore | None,
) -> list[str]:
    if entity_store is None:
        return []
    return [
        e.name
        for e in entity_store.entities.values()
        if any(True for s in e.spans if s.section and node_id in s.section)
    ]


def _ref_anchor_texts(tree: DocumentTree, node_id: str) -> list[str]:
    return [
        e.anchor_text for e in tree.outgoing_edges(node_id) if e.anchor_text
    ]


def _table_map(doc: ParsedDocument) -> dict[str, ParsedTable]:
    return {t.table_id: t for t in doc.all_tables()}


def chunk_document(
    doc: ParsedDocument,
    tree: DocumentTree,
    *,
    entity_store: EntityStore | None = None,
    max_chunk_chars: int = 3000,
    overlap_chars: int = 200,
) -> tuple[list[Chunk], ParentMap]:
    """Produce structure-aware chunks from a parsed document + its tree.

    Args:
        doc: The parsed document.
        tree: The pre-built DocumentTree.
        entity_store: Optional entity store for annotating chunks.
        max_chunk_chars: Soft ceiling per text chunk (tables are never split).
        overlap_chars: Characters of overlap between successive text chunks
                       within the same section.

    Returns:
        (chunks, parent_map) — all chunks + the chunk → ancestor mapping.
    """
    chunks: list[Chunk] = []
    parent_map = ParentMap(doc_version=doc.doc_version)
    tables = _table_map(doc)

    # Walk nodes in tree order (BFS from root)
    visited: set[str] = set()
    queue: list[str] = [tree.root_id]

    while queue:
        node_id = queue.pop(0)
        if node_id in visited:
            continue
        visited.add(node_id)

        node = tree.nodes.get(node_id)
        if node is None:
            continue

        # Enqueue children in order
        for cid in node.children_ids:
            queue.append(cid)

        # Only leaf-content nodes produce chunks (tables, footnotes, paragraphs)
        if node.node_type == NodeType.table:
            chunk = _make_table_chunk(node, doc, tree, tables, entity_store)
            if chunk:
                chunks.append(chunk)
                parent_map.ancestors[chunk.chunk_id] = _ancestor_ids(tree, node_id)

        elif node.node_type in (NodeType.paragraph, NodeType.footnote):
            text = node.text or ""
            if not text.strip():
                continue
            section_chunks = _split_text(
                text=text,
                node=node,
                doc=doc,
                tree=tree,
                entity_store=entity_store,
                max_chunk_chars=max_chunk_chars,
                overlap_chars=overlap_chars,
            )
            for c in section_chunks:
                chunks.append(c)
                parent_map.ancestors[c.chunk_id] = _ancestor_ids(tree, node_id)

    return chunks, parent_map


def _make_table_chunk(
    node: DocumentNode,
    doc: ParsedDocument,
    tree: DocumentTree,
    tables: dict[str, ParsedTable],
    entity_store: EntityStore | None,
) -> Chunk | None:
    table_id = node.table_id
    if not table_id:
        return None
    table = tables.get(table_id)
    table_text = _table_to_text(table) if table else (node.text or "")
    if not table_text.strip():
        return None

    meta = ChunkMetadata(
        doc_id=doc.doc_id,
        doc_version=doc.doc_version,
        parser=doc.parser,
        page_start=node.page_start or 1,
        page_end=node.page_end or node.page_start or 1,
        section=node.title,
        section_path=_section_path(tree, node.node_id),
        parent_node_id=node.parent_id,
        node_id=node.node_id,
        content_type=ChunkType.table,
        entities=_entity_names_for_node(node.node_id, entity_store),
        references=_ref_anchor_texts(tree, node.node_id),
        bbox=table.bbox if table else None,
        table_id=table_id,
        char_count=len(table_text),
    )
    return Chunk(chunk_id=_make_id(), text=table_text, metadata=meta, table=table)


def _split_text(
    text: str,
    node: DocumentNode,
    doc: ParsedDocument,
    tree: DocumentTree,
    entity_store: EntityStore | None,
    max_chunk_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    content_type = (
        ChunkType.footnote if node.node_type == NodeType.footnote else ChunkType.text
    )
    start = 0
    while start < len(text):
        end = min(start + max_chunk_chars, len(text))
        # Try to break at sentence boundary
        if end < len(text):
            last_period = text.rfind(".", start, end)
            if last_period > start + max_chunk_chars // 2:
                end = last_period + 1

        slice_text = text[start:end].strip()
        if slice_text:
            meta = ChunkMetadata(
                doc_id=doc.doc_id,
                doc_version=doc.doc_version,
                parser=doc.parser,
                page_start=node.page_start or 1,
                page_end=node.page_end or node.page_start or 1,
                section=node.section_path or node.title,
                section_path=_section_path(tree, node.node_id),
                parent_node_id=node.parent_id,
                node_id=node.node_id,
                content_type=content_type,
                entities=_entity_names_for_node(node.node_id, entity_store),
                references=_ref_anchor_texts(tree, node.node_id),
                char_count=len(slice_text),
            )
            chunks.append(Chunk(chunk_id=_make_id(), text=slice_text, metadata=meta))

        # Advance with overlap
        start = end - overlap_chars if end - overlap_chars > start else end
        if start >= end:
            break

    return chunks


def _table_to_text(table: ParsedTable | None) -> str:
    """Produce a Markdown-style text representation of a table for embedding."""
    if table is None:
        return ""
    lines: list[str] = []
    if table.caption:
        lines.append(f"Table: {table.caption}")
    if table.headers:
        lines.append(" | ".join(table.headers))
        lines.append(" | ".join(["---"] * len(table.headers)))
    # Group cells by row
    row_map: dict[int, list[tuple[int, str]]] = {}
    for cell in table.cells:
        row_map.setdefault(cell.row, []).append((cell.col, cell.text))
    for row_idx in sorted(row_map):
        cells = sorted(row_map[row_idx], key=lambda x: x[0])
        lines.append(" | ".join(c[1] for c in cells))
    return "\n".join(lines)
