"""Tests for the golden-set Pydantic schema (app/models/eval.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.models.eval import (
    Difficulty,
    GoldenItem,
    GoldenSet,
    QuestionCategory,
    SourceSpan,
)
from pydantic import ValidationError

SEED_PATH = Path(__file__).parent.parent.parent / "eval" / "golden" / "seed_v0.1.json"

# ── SourceSpan ────────────────────────────────────────────────────────────────


def test_source_span_valid() -> None:
    span = SourceSpan(page=3, section="Financials", excerpt="Revenue grew 12%")
    assert span.page == 3


def test_source_span_invalid_bbox() -> None:
    with pytest.raises(ValidationError, match="bbox must have exactly 4"):
        SourceSpan(page=1, bbox=[0.0, 0.0])


def test_source_span_page_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        SourceSpan(page=0)


# ── GoldenItem ────────────────────────────────────────────────────────────────


def _valid_item(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "fact-001",
        "question": "What is the revenue?",
        "category": "factual",
        "difficulty": "easy",
        "expected_answer": "₹500 crore.",
        "source_spans": [{"page": 5, "section": "Financials"}],
    }
    base.update(overrides)
    return base


def test_golden_item_valid() -> None:
    item = GoldenItem.model_validate(_valid_item())
    assert item.category == QuestionCategory.factual
    assert item.difficulty == Difficulty.easy


def test_golden_item_not_in_doc_no_spans_ok() -> None:
    item = GoldenItem.model_validate(
        _valid_item(category="not_in_doc", source_spans=[], expected_answer="Not in document.")
    )
    assert item.source_spans == []


def test_golden_item_factual_empty_spans_raises() -> None:
    with pytest.raises(ValidationError, match="source_spans must be non-empty"):
        GoldenItem.model_validate(_valid_item(source_spans=[]))


def test_golden_item_short_question_raises() -> None:
    with pytest.raises(ValidationError):
        GoldenItem.model_validate(_valid_item(question="Hi?"))


def test_golden_item_empty_answer_raises() -> None:
    with pytest.raises(ValidationError):
        GoldenItem.model_validate(_valid_item(expected_answer=""))


# ── GoldenSet ─────────────────────────────────────────────────────────────────


def _two_item_set() -> dict[str, object]:
    item_a = _valid_item(id="fact-001")
    item_b = _valid_item(id="fact-002")
    return {
        "version": "0.1.0",
        "source_document": "test.pdf",
        "items": [item_a, item_b],
    }


def test_golden_set_valid() -> None:
    gs = GoldenSet.model_validate(_two_item_set())
    assert len(gs.items) == 2
    assert gs.version == "0.1.0"


def test_golden_set_duplicate_ids_raise() -> None:
    data = _two_item_set()
    items = list(data["items"])  # type: ignore[arg-type]
    items[1] = dict(items[1])  # type: ignore[arg-type]
    items[1]["id"] = "fact-001"  # duplicate
    data["items"] = items
    with pytest.raises(ValidationError, match="Duplicate golden item id"):
        GoldenSet.model_validate(data)


# ── Seed file integration ─────────────────────────────────────────────────────


def test_seed_file_loads_and_validates() -> None:
    assert SEED_PATH.exists(), f"Seed file not found: {SEED_PATH}"
    raw = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    gs = GoldenSet.model_validate(raw)
    assert len(gs.items) >= 10, "Seed set should have at least 10 items"


def test_seed_file_has_all_categories() -> None:
    raw = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    gs = GoldenSet.model_validate(raw)
    cats = {item.category for item in gs.items}
    assert QuestionCategory.factual in cats
    assert QuestionCategory.table in cats
    assert QuestionCategory.synthesis in cats
    assert QuestionCategory.not_in_doc in cats


def test_seed_file_not_in_doc_items_have_no_spans() -> None:
    raw = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    gs = GoldenSet.model_validate(raw)
    for item in gs.items:
        if item.category == QuestionCategory.not_in_doc:
            assert item.source_spans == [], f"{item.id} should have empty spans"


def test_seed_file_non_not_in_doc_have_spans() -> None:
    raw = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    gs = GoldenSet.model_validate(raw)
    for item in gs.items:
        if item.category != QuestionCategory.not_in_doc:
            assert item.source_spans, f"{item.id} ({item.category}) must have source_spans"
