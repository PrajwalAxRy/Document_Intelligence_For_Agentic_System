"""Pydantic models for the golden evaluation set and eval reports."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class QuestionCategory(StrEnum):
    factual = "factual"  # single-hop fact lookup
    table = "table"  # numeric / table extraction
    synthesis = "synthesis"  # cross-section reasoning
    not_in_doc = "not_in_doc"  # expected abstention


class Difficulty(StrEnum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class SourceSpan(BaseModel):
    """A pointer to the exact location that supports an answer."""

    page: int = Field(..., ge=1, description="1-based page number in the source document")
    section: str | None = Field(None, description="Section heading, if known")
    excerpt: str | None = Field(None, description="Verbatim text snippet (≤300 chars)")
    bbox: list[float] | None = Field(
        None, description="[x0, y0, x1, y1] bounding box, if available"
    )

    @field_validator("bbox")
    @classmethod
    def _bbox_length(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and len(v) != 4:
            raise ValueError("bbox must have exactly 4 coordinates: [x0, y0, x1, y1]")
        return v


class GoldenItem(BaseModel):
    """One labeled example in the golden evaluation set."""

    id: str = Field(..., description="Unique identifier, e.g. 'fact-001'")
    question: str = Field(..., min_length=5)
    category: QuestionCategory
    difficulty: Difficulty = Difficulty.medium
    expected_answer: str = Field(..., min_length=1)
    source_spans: list[SourceSpan] = Field(
        default_factory=list,
        description="Pages/sections that contain the evidence. Empty only for not_in_doc items.",
    )
    notes: str | None = Field(None, description="Labeler notes or edge-case flags")

    @model_validator(mode="after")
    def _spans_required_unless_not_in_doc(self) -> GoldenItem:
        if self.category != QuestionCategory.not_in_doc and not self.source_spans:
            raise ValueError(
                f"source_spans must be non-empty for category '{self.category}'. "
                "Only not_in_doc items may have an empty span list."
            )
        return self


class GoldenSet(BaseModel):
    """The full collection of labeled eval items."""

    version: str = Field(..., description="Dataset version, e.g. '0.1.0'")
    source_document: str = Field(..., description="Filename or ID of the document being evaluated")
    items: list[GoldenItem]

    @field_validator("items")
    @classmethod
    def _no_duplicate_ids(cls, items: list[GoldenItem]) -> list[GoldenItem]:
        seen: set[str] = set()
        for item in items:
            if item.id in seen:
                raise ValueError(f"Duplicate golden item id: '{item.id}'")
            seen.add(item.id)
        return items


# ── Eval report models ────────────────────────────────────────────────────────


class RetrievalMetrics(BaseModel):
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    mrr_at_k: float | None = None
    k: int = 5


class GenerationMetrics(BaseModel):
    faithfulness: float | None = None  # 0–1: fraction of claims grounded
    citation_coverage: float | None = None  # 0–1: fraction of claims with valid citation
    answer_relevance: float | None = None  # 0–1: RAGAS-style relevance


class ItemResult(BaseModel):
    item_id: str
    category: QuestionCategory
    predicted_answer: str | None = None
    retrieved_spans: list[SourceSpan] = Field(default_factory=list)
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = Field(default_factory=GenerationMetrics)
    abstained: bool = False
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalReport(BaseModel):
    """Output of a single eval run."""

    pipeline: str = Field(..., description="Pipeline name, e.g. 'dummy', 'retrieval', 'agent'")
    golden_set_version: str
    total_items: int
    by_category: dict[str, int] = Field(default_factory=dict)
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = Field(default_factory=GenerationMetrics)
    results: list[ItemResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
