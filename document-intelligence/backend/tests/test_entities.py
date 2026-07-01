"""Tests for Milestone 2.2 — entity and cross-reference layer.

Unit tests use a stub LLM (monkeypatched) so they run without API keys.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

from app.models.document import (
    ContentType,
    HeadingLevel,
    ParsedBlock,
    ParsedDocument,
    ParsedPage,
)
from app.models.entities import EntityStore, EntityType, RelationshipType
from app.structure.entities import extract_entities, find_entity
from app.structure.tree import build_tree

# ── Helpers ───────────────────────────────────────────────────────────────────


def _block(
    block_id: str,
    page: int,
    text: str,
    content_type: ContentType = ContentType.paragraph,
    heading_level: HeadingLevel | None = None,
    reading_order: int = 0,
) -> ParsedBlock:
    return ParsedBlock(
        block_id=block_id,
        page=page,
        content_type=content_type,
        text=text,
        heading_level=heading_level,
        reading_order=reading_order,
    )


def _simple_doc() -> ParsedDocument:
    p1 = ParsedPage(
        page_number=1,
        blocks=[
            _block("b1", 1, "Shareholding Pattern", ContentType.heading, HeadingLevel.h1, 0),
            _block(
                "b2",
                1,
                (
                    "Tiger Global Management LLC holds 15% of the company. "
                    "Accel Partners holds 10%. John Smith is a director of the company."
                ),
                reading_order=1,
            ),
        ],
    )
    return ParsedDocument(
        doc_id="doc-001",
        doc_version="v1",
        parser="mistral",
        filename="sample.pdf",
        total_pages=1,
        pages=[p1],
    )


def _make_llm_response(entities: list[dict[str, Any]], relationships: list[dict[str, Any]]) -> str:
    return json.dumps({"entities": entities, "relationships": relationships})


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_entity_store_created() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[
            {"name": "Tiger Global Management LLC", "type": "investor"},
            {"name": "Accel Partners", "type": "investor"},
            {"name": "John Smith", "type": "director"},
        ],
        relationships=[
            {
                "subject": "Tiger Global Management LLC",
                "object": "the company",
                "type": "holds_shares_in",
            },
        ],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    assert isinstance(store, EntityStore)
    assert store.doc_version == "v1"


def test_entities_have_correct_types() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[
            {"name": "Tiger Global Management LLC", "type": "investor"},
            {"name": "Accel Partners", "type": "investor"},
            {"name": "John Smith", "type": "director"},
        ],
        relationships=[],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    investors = store.find_by_type(EntityType.investor)
    directors = store.find_by_type(EntityType.director)
    assert len(investors) == 2
    assert len(directors) == 1


def test_entities_carry_provenance() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[{"name": "Tiger Global Management LLC", "type": "investor"}],
        relationships=[],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    entity = store.find_by_name("Tiger Global")[0]
    assert len(entity.spans) >= 1
    assert entity.spans[0].page >= 1


def test_find_entity_case_insensitive() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[{"name": "Tiger Global Management LLC", "type": "investor"}],
        relationships=[],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    results = find_entity(store, "tiger global")
    assert len(results) == 1
    assert results[0].entity_type == EntityType.investor


def test_find_entity_filter_by_type() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[
            {"name": "Tiger Global Management LLC", "type": "investor"},
            {"name": "John Smith", "type": "director"},
        ],
        relationships=[],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    investors = find_entity(store, "tiger", entity_type=EntityType.investor)
    directors = find_entity(store, "tiger", entity_type=EntityType.director)
    assert len(investors) >= 1
    assert len(directors) == 0


def test_relationships_stored() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[
            {"name": "Tiger Global Management LLC", "type": "investor"},
            {"name": "Sample Corp", "type": "company"},
        ],
        relationships=[
            {
                "subject": "Tiger Global Management LLC",
                "object": "Sample Corp",
                "type": "holds_shares_in",
                "description": "Holds 15%",
            }
        ],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    assert len(store.relationships) == 1
    rel = store.relationships[0]
    assert rel.relationship_type == RelationshipType.holds_shares_in


def test_duplicate_entity_merges_spans() -> None:
    """Same entity name mentioned in two sections should merge spans, not duplicate entries."""
    p1 = ParsedPage(
        page_number=1,
        blocks=[_block("b1", 1, "Tiger Global holds 15% equity in the issuer.", reading_order=0)],
    )
    p2 = ParsedPage(
        page_number=2,
        blocks=[_block("b2", 2, "Tiger Global is the lead investor.", reading_order=0)],
    )
    doc = ParsedDocument(
        doc_id="doc-002",
        doc_version="v2",
        parser="mistral",
        filename="sample2.pdf",
        total_pages=2,
        pages=[p1, p2],
    )
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[{"name": "Tiger Global", "type": "investor"}],
        relationships=[],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree, min_text_length=10)

    tiger_entities = store.find_by_name("Tiger Global")
    assert len(tiger_entities) == 1
    # Should have spans from both sections
    assert len(tiger_entities[0].spans) >= 2


def test_malformed_llm_response_does_not_crash() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    with patch("app.structure.entities.complete", return_value="not valid json"):
        store = extract_entities(doc, tree)
    assert isinstance(store, EntityStore)


def test_unknown_entity_type_falls_back_to_other() -> None:
    doc = _simple_doc()
    tree = build_tree(doc)
    llm_response = _make_llm_response(
        entities=[{"name": "SEBI", "type": "regulatory_body_nonstandard"}],
        relationships=[],
    )
    with patch("app.structure.entities.complete", return_value=llm_response):
        store = extract_entities(doc, tree)

    results = store.find_by_name("SEBI")
    assert len(results) == 1
    assert results[0].entity_type == EntityType.other
