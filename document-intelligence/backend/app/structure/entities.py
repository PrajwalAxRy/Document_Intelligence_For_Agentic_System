"""Lightweight entity and cross-reference extraction (Milestone 2.2).

Uses an LLM extraction pass over document sections to pull out:
  companies, directors, investors, subsidiaries, laws/regulations,
  financial metrics, risks, dates, shareholding details.

Every entity carries source span provenance (page, section, excerpt).
The extraction is section-by-section to keep context windows manageable
and to produce accurate page/section attribution.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from app.core.llm import complete
from app.models.document import ParsedDocument
from app.models.entities import (
    Entity,
    EntitySpan,
    EntityStore,
    EntityType,
    Relationship,
    RelationshipType,
)
from app.models.structure import DocumentTree, NodeType

# ── Extraction prompt ─────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a precise financial document analyst. Extract named entities and
relationships from the provided document section. Return ONLY valid JSON —
no markdown, no commentary.

Schema:
{
  "entities": [
    {
      "name": "string",
      "type": "company|person|investor|director|subsidiary|law_regulation|financial_metric|risk|date|shareholding|other",
      "canonical_name": "string or null",
      "description": "string or null",
      "attributes": {}
    }
  ],
  "relationships": [
    {
      "subject": "entity name",
      "object": "entity name",
      "type": "holds_shares_in|director_of|subsidiary_of|cited_by|regulates|relates_to",
      "description": "string or null"
    }
  ]
}

Rules:
- Only extract entities that appear explicitly in the text.
- For shareholding entities, include percentage in attributes.
- For financial_metric entities, include unit and period in attributes.
- Do not invent or infer anything not stated in the text.
"""

_USER_TEMPLATE = """\
Section: {section_path}
Page(s): {pages}

Text:
{text}

Extract all entities and relationships from the above section."""


def _make_id(prefix: str = "ent") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


# ── LLM extraction ────────────────────────────────────────────────────────────


def _extract_from_text(
    text: str,
    section_path: str,
    pages: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Call the LLM and parse the JSON response. Returns (entities, relationships)."""
    prompt = _USER_TEMPLATE.format(section_path=section_path, pages=pages, text=text[:4000])
    raw = complete(
        messages=[{"role": "user", "content": prompt}],
        system=_SYSTEM_PROMPT,
        max_tokens=2048,
        temperature=0.0,
    )
    # Strip potential markdown fences
    raw = re.sub(r"^```(?:json)?\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return [], []
    return data.get("entities", []), data.get("relationships", [])


# ── Store builder ─────────────────────────────────────────────────────────────


def extract_entities(
    doc: ParsedDocument,
    tree: DocumentTree,
    *,
    min_text_length: int = 50,
) -> EntityStore:
    """Run entity extraction over all section/chapter nodes in the tree.

    Only processes nodes with meaningful text (>= min_text_length chars).
    Returns an EntityStore with all extracted entities and relationships.
    """
    store = EntityStore(doc_version=doc.doc_version)
    # name → entity_id for deduplication
    name_index: dict[str, str] = {}

    section_nodes = [
        n
        for n in tree.nodes.values()
        if n.node_type
        in (NodeType.chapter, NodeType.section, NodeType.subsection, NodeType.paragraph)
        and n.text
        and len(n.text) >= min_text_length
    ]

    for node in section_nodes:
        if not node.text:
            continue
        section_path = node.section_path or (node.title or "")
        pages = f"{node.page_start}"
        if node.page_end and node.page_end != node.page_start:
            pages += f"–{node.page_end}"

        raw_entities, raw_rels = _extract_from_text(node.text, section_path, pages)
        span = EntitySpan(
            page=node.page_start or 1,
            section=section_path or None,
            excerpt=node.text[:200],
        )

        # Upsert entities
        for ent_dict in raw_entities:
            name = (ent_dict.get("name") or "").strip()
            if not name:
                continue
            key = name.lower()
            if key in name_index:
                # Merge span into existing entity
                existing = store.entities[name_index[key]]
                existing.spans.append(span)
            else:
                etype_raw = ent_dict.get("type", "other")
                try:
                    etype = EntityType(etype_raw)
                except ValueError:
                    etype = EntityType.other
                entity = Entity(
                    entity_id=_make_id("ent"),
                    doc_version=doc.doc_version,
                    entity_type=etype,
                    name=name,
                    canonical_name=ent_dict.get("canonical_name"),
                    description=ent_dict.get("description"),
                    spans=[span],
                    attributes=ent_dict.get("attributes") or {},
                )
                store.entities[entity.entity_id] = entity
                name_index[key] = entity.entity_id

        # Add relationships (subject/object must resolve to known entities)
        for rel_dict in raw_rels:
            subj_name = (rel_dict.get("subject") or "").strip().lower()
            obj_name = (rel_dict.get("object") or "").strip().lower()
            subj_id = name_index.get(subj_name)
            obj_id = name_index.get(obj_name)
            if not subj_id or not obj_id:
                continue
            rel_type_raw = rel_dict.get("type", "relates_to")
            try:
                rel_type = RelationshipType(rel_type_raw)
            except ValueError:
                rel_type = RelationshipType.relates_to
            rel = Relationship(
                rel_id=_make_id("rel"),
                doc_version=doc.doc_version,
                subject_id=subj_id,
                object_id=obj_id,
                relationship_type=rel_type,
                description=rel_dict.get("description"),
                spans=[span],
            )
            store.relationships.append(rel)

    return store


# ── Lookup ────────────────────────────────────────────────────────────────────


def find_entity(
    store: EntityStore,
    name: str,
    *,
    entity_type: EntityType | None = None,
) -> list[Entity]:
    """Return entities matching name (case-insensitive substring), optionally filtered by type."""
    results = store.find_by_name(name)
    if entity_type is not None:
        results = [e for e in results if e.entity_type == entity_type]
    return results
