"""Pydantic models for the document structure tree and reference edges."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class NodeType(StrEnum):
    document = "document"
    chapter = "chapter"
    section = "section"
    subsection = "subsection"
    paragraph = "paragraph"
    table = "table"
    footnote = "footnote"


class RefEdgeType(StrEnum):
    references = "references"   # "See Note 24"
    continued_on = "continued_on"
    belongs_to = "belongs_to"
    cites = "cites"


class SourceSpan(BaseModel):
    page: int
    section: str | None = None
    bbox: list[float] | None = None


class ReferenceEdge(BaseModel):
    """Directed edge: source_id → target_id with an edge type and provenance."""

    edge_id: str
    source_id: str
    target_id: str
    edge_type: RefEdgeType
    anchor_text: str | None = None
    span: SourceSpan | None = None


class DocumentNode(BaseModel):
    """One node in the document tree."""

    node_id: str
    doc_version: str
    node_type: NodeType
    title: str | None = None
    text: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section_path: str | None = None
    parent_id: str | None = None
    children_ids: list[str] = Field(default_factory=list)
    table_id: str | None = None
    footnote_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentTree(BaseModel):
    """Full document structure tree for a doc_version."""

    doc_version: str
    root_id: str
    nodes: dict[str, DocumentNode] = Field(default_factory=dict)
    edges: list[ReferenceEdge] = Field(default_factory=list)

    def get_node(self, node_id: str) -> DocumentNode | None:
        return self.nodes.get(node_id)

    def children(self, node_id: str) -> list[DocumentNode]:
        node = self.nodes.get(node_id)
        if node is None:
            return []
        return [self.nodes[cid] for cid in node.children_ids if cid in self.nodes]

    def ancestors(self, node_id: str) -> list[DocumentNode]:
        """Return ancestor chain from root down to (not including) node_id."""
        result: list[DocumentNode] = []
        current = self.nodes.get(node_id)
        while current and current.parent_id:
            parent = self.nodes.get(current.parent_id)
            if parent is None:
                break
            result.insert(0, parent)
            current = parent
        return result

    def section_path_for(self, node_id: str) -> str:
        """Build a '>' separated path like 'Risk Factors > Market Risk'."""
        node = self.nodes.get(node_id)
        if node is None:
            return ""
        parts: list[str] = []
        if node.title:
            parts.append(node.title)
        for ancestor in reversed(self.ancestors(node_id)):
            if ancestor.title:
                parts.insert(0, ancestor.title)
        return " > ".join(parts) if parts else ""

    def outgoing_edges(self, node_id: str) -> list[ReferenceEdge]:
        return [e for e in self.edges if e.source_id == node_id]

    def incoming_edges(self, node_id: str) -> list[ReferenceEdge]:
        return [e for e in self.edges if e.target_id == node_id]
