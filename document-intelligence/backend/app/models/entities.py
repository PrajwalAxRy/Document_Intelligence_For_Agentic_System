"""Pydantic models for the lightweight entity and cross-reference layer."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EntityType(StrEnum):
    company = "company"
    person = "person"
    investor = "investor"
    director = "director"
    subsidiary = "subsidiary"
    law_regulation = "law_regulation"
    financial_metric = "financial_metric"
    risk = "risk"
    date = "date"
    shareholding = "shareholding"
    other = "other"


class RelationshipType(StrEnum):
    holds_shares_in = "holds_shares_in"
    director_of = "director_of"
    subsidiary_of = "subsidiary_of"
    cited_by = "cited_by"
    regulates = "regulates"
    relates_to = "relates_to"


class EntitySpan(BaseModel):
    """Provenance: where in the document an entity was found."""

    page: int
    section: str | None = None
    excerpt: str | None = None


class Entity(BaseModel):
    """A named entity extracted from the document."""

    entity_id: str
    doc_version: str
    entity_type: EntityType
    name: str
    canonical_name: str | None = None
    description: str | None = None
    spans: list[EntitySpan] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class Relationship(BaseModel):
    """A typed relationship between two entities."""

    rel_id: str
    doc_version: str
    subject_id: str
    object_id: str
    relationship_type: RelationshipType
    description: str | None = None
    spans: list[EntitySpan] = Field(default_factory=list)


class EntityStore(BaseModel):
    """In-memory entity store for a document version."""

    doc_version: str
    entities: dict[str, Entity] = Field(default_factory=dict)
    relationships: list[Relationship] = Field(default_factory=list)

    def find_by_type(self, entity_type: EntityType) -> list[Entity]:
        return [e for e in self.entities.values() if e.entity_type == entity_type]

    def find_by_name(self, name: str, *, case_sensitive: bool = False) -> list[Entity]:
        if case_sensitive:
            return [e for e in self.entities.values() if name in e.name]
        name_lower = name.lower()
        return [e for e in self.entities.values() if name_lower in e.name.lower()]

    def relationships_for(self, entity_id: str) -> list[Relationship]:
        return [
            r for r in self.relationships
            if r.subject_id == entity_id or r.object_id == entity_id
        ]
