"""Tests for Milestone 6.1 — component eval metrics + golden set v0.2.

Run with ``pytest -k eval``. Fully hermetic: the deterministic scorer needs no
LLM, no keys, no infra. The RAGAS path is only checked for graceful fallback.

Coverage (maps to the milestone DoD/tests):
- deterministic scorer on hand-built fixtures with KNOWN expected scores
  (perfect answer → high; wrong answer → low faithfulness; retrieved-but-uncited
  → citation correctness drops);
- retrieval-vs-generation failure attribution (span retrieved but wrong answer →
  generation failure; gold span NOT retrieved → retrieval failure);
- golden set v0.2 loads + validates; per-category counts meet targets; every
  non-not_in_doc item has ≥1 source span;
- RAGAS scorer falls back to deterministic when ragas/keys are absent.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.models.eval import (
    FailureMode,
    GoldenItem,
    GoldenSet,
    ItemResult,
    QuestionCategory,
    RetrievalMetrics,
    SourceSpan,
)
from app.reasoning.eval_metrics import (
    DeterministicScorer,
    RagasScorer,
    attribute_failure,
    get_scorer,
    retrieval_hit,
    score_item,
)

GOLDEN_V02 = Path(__file__).parent.parent.parent / "eval" / "golden" / "seed_v0.2.json"


# ── Fixtures ─────────────────────────────────────────────────────────────────────


def _factual_item() -> GoldenItem:
    return GoldenItem(
        id="fact-x",
        question="What was the overall accuracy of the Voyage finance-2 model?",
        category=QuestionCategory.factual,
        expected_answer="54% overall accuracy.",
        source_spans=[
            SourceSpan(
                page=1,
                section="The Results",
                excerpt="the Voyage finance-2 model achieved 54 % overall accuracy",
            )
        ],
    )


def _not_in_doc_item() -> GoldenItem:
    return GoldenItem(
        id="nid-x",
        question="What is the pricing per 1M tokens for Voyage finance-2?",
        category=QuestionCategory.not_in_doc,
        expected_answer="This information is not present in the document.",
        source_spans=[],
    )


# ── Deterministic scorer: known scores ──────────────────────────────────────────


def test_perfect_answer_scores_high() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The Voyage finance-2 model achieved 54% overall accuracy.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[SourceSpan(page=1, section="The Results")],
    )
    gen = DeterministicScorer().score(
        item, result, retrieved_context=[item.source_spans[0].excerpt or ""]
    )
    assert gen.faithfulness is not None and gen.faithfulness >= 0.8
    # Relevance is token-overlap F1 vs the terse gold answer; a correct but more
    # verbose answer still clears a solid floor.
    assert gen.answer_relevance is not None and gen.answer_relevance >= 0.5
    assert gen.citation_correctness == 1.0
    assert gen.context_precision == 1.0
    assert gen.context_recall == 1.0


def test_wrong_answer_has_low_faithfulness_and_relevance() -> None:
    item = _factual_item()
    # Answer invents unsupported content; nothing overlaps the evidence.
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The rocket launched from Florida carrying nine astronauts.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[SourceSpan(page=1, section="The Results")],
    )
    gen = DeterministicScorer().score(
        item, result, retrieved_context=[item.source_spans[0].excerpt or ""]
    )
    assert gen.faithfulness is not None and gen.faithfulness < 0.3
    assert gen.answer_relevance is not None and gen.answer_relevance < 0.3


def test_wrong_number_is_caught_by_numeric_fidelity() -> None:
    """A wrong-relationship numeric answer that shares almost every non-numeric
    token with the evidence must still score LOW on faithfulness — the numeric
    guard, not bag-of-tokens overlap, is what catches it."""
    item = _factual_item()  # evidence: "...achieved 54 % overall accuracy"
    # Same words as the evidence, but the number is wrong (72% instead of 54%).
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The Voyage finance-2 model achieved 72% overall accuracy.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[SourceSpan(page=1, section="The Results")],
    )
    gen = DeterministicScorer().score(
        item, result, retrieved_context=[item.source_spans[0].excerpt or ""]
    )
    # The only numeric literal (72%) is absent from the evidence -> numeric
    # fidelity 0.0 -> faithfulness capped at 0.0, despite high token overlap.
    assert gen.faithfulness == 0.0

    # Control: the correct number (54%) is supported -> faithfulness stays high.
    good = result.model_copy(
        update={"predicted_answer": "The Voyage finance-2 model achieved 54% overall accuracy."}
    )
    gen_good = DeterministicScorer().score(
        item, good, retrieved_context=[item.source_spans[0].excerpt or ""]
    )
    assert gen_good.faithfulness is not None and gen_good.faithfulness >= 0.8


def test_retrieved_but_uncited_drops_citation_correctness() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The Voyage finance-2 model achieved 54% overall accuracy.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[],  # correct answer, but nothing cited
    )
    gen = DeterministicScorer().score(
        item, result, retrieved_context=[item.source_spans[0].excerpt or ""]
    )
    assert gen.citation_coverage == 0.0
    assert gen.citation_correctness == 0.0
    # Faithfulness/relevance still high — the drop is isolated to citations.
    assert gen.faithfulness is not None and gen.faithfulness >= 0.8


def test_citation_to_wrong_page_is_incorrect() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The Voyage finance-2 model achieved 54% overall accuracy.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[SourceSpan(page=99, section="Nowhere")],
    )
    gen = DeterministicScorer().score(item, result)
    assert gen.citation_correctness == 0.0


def test_not_in_doc_correct_abstention_scores_high() -> None:
    item = _not_in_doc_item()
    result = ItemResult(item_id=item.id, category=item.category, abstained=True)
    gen = DeterministicScorer().score(item, result)
    assert gen.faithfulness == 1.0
    assert gen.citation_correctness == 1.0


def test_not_in_doc_wrong_answer_scores_zero() -> None:
    item = _not_in_doc_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="It costs $0.12 per 1M tokens.",  # fabricated
        abstained=False,
    )
    gen = DeterministicScorer().score(item, result)
    assert gen.faithfulness == 0.0
    assert gen.citation_correctness == 0.0


# ── Failure attribution ──────────────────────────────────────────────────────────


def test_span_retrieved_but_answer_wrong_is_generation_failure() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The rocket launched from Florida carrying nine astronauts.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],  # gold page IS present
        cited_spans=[SourceSpan(page=1, section="The Results")],
    )
    assert retrieval_hit(item, result) is True
    scored = score_item(item, result, retrieved_context=[item.source_spans[0].excerpt or ""])
    assert scored.failure_mode == FailureMode.generation


def test_gold_span_not_retrieved_is_retrieval_failure() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The Voyage finance-2 model achieved 54% overall accuracy.",
        retrieved_spans=[SourceSpan(page=42, section="Elsewhere")],  # gold page missing
        cited_spans=[SourceSpan(page=42, section="Elsewhere")],
    )
    assert retrieval_hit(item, result) is False
    scored = score_item(item, result)
    # Must be flagged retrieval, NOT generation — the generator never saw evidence.
    assert scored.failure_mode == FailureMode.retrieval


def test_passing_item_has_no_failure() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The Voyage finance-2 model achieved 54% overall accuracy.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[SourceSpan(page=1, section="The Results")],
    )
    scored = score_item(item, result, retrieved_context=[item.source_spans[0].excerpt or ""])
    assert scored.failure_mode == FailureMode.none


def test_abstaining_on_answerable_item_is_abstention_failure() -> None:
    item = _factual_item()
    result = ItemResult(item_id=item.id, category=item.category, abstained=True)
    gen = DeterministicScorer().score(item, result)
    assert attribute_failure(item, result, gen) == FailureMode.abstention


def test_pipeline_error_is_error_failure() -> None:
    item = _factual_item()
    result = ItemResult(item_id=item.id, category=item.category, error="boom")
    gen = DeterministicScorer().score(item, result)
    assert attribute_failure(item, result, gen) == FailureMode.error


def test_not_in_doc_answered_is_abstention_failure() -> None:
    item = _not_in_doc_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="It costs $0.12 per 1M tokens.",
        abstained=False,
    )
    gen = DeterministicScorer().score(item, result)
    assert attribute_failure(item, result, gen) == FailureMode.abstention


# ── RAGAS fallback ───────────────────────────────────────────────────────────────


def test_get_scorer_defaults_to_deterministic() -> None:
    assert isinstance(get_scorer(), DeterministicScorer)
    assert isinstance(get_scorer("deterministic"), DeterministicScorer)


def test_ragas_scorer_falls_back_when_unavailable() -> None:
    # If ragas is not installed, get_scorer('ragas') must degrade to deterministic
    # rather than raise. If it IS installed, constructing RagasScorer is fine and
    # we simply assert we got a valid scorer.
    scorer = get_scorer("ragas")
    try:
        import ragas  # noqa: F401

        assert isinstance(scorer, (RagasScorer, DeterministicScorer))
    except ImportError:
        assert isinstance(scorer, DeterministicScorer)


# ── Golden set v0.2 ──────────────────────────────────────────────────────────────


def _load_v02() -> GoldenSet:
    raw = json.loads(GOLDEN_V02.read_text(encoding="utf-8"))
    return GoldenSet.model_validate(raw)


def test_golden_v02_loads_and_validates() -> None:
    assert GOLDEN_V02.exists(), f"missing {GOLDEN_V02}"
    gs = _load_v02()
    assert gs.version == "0.2.0"
    assert len(gs.items) >= 34


def test_golden_v02_per_category_counts_meet_targets() -> None:
    gs = _load_v02()
    counts: dict[QuestionCategory, int] = {}
    for it in gs.items:
        counts[it.category] = counts.get(it.category, 0) + 1
    assert counts.get(QuestionCategory.factual, 0) >= 8
    assert counts.get(QuestionCategory.table, 0) >= 12
    assert counts.get(QuestionCategory.synthesis, 0) >= 8
    assert counts.get(QuestionCategory.not_in_doc, 0) >= 6


def test_golden_v02_non_not_in_doc_have_spans() -> None:
    gs = _load_v02()
    for it in gs.items:
        if it.category != QuestionCategory.not_in_doc:
            assert it.source_spans, f"{it.id} ({it.category}) must have source_spans"
            assert all(s.page >= 1 for s in it.source_spans)


def test_golden_v02_not_in_doc_have_no_spans() -> None:
    gs = _load_v02()
    for it in gs.items:
        if it.category == QuestionCategory.not_in_doc:
            assert it.source_spans == [], f"{it.id} should have empty spans"


# ── Retrieval metric passthrough on aggregation ─────────────────────────────────


def test_score_item_preserves_retrieval_metrics() -> None:
    item = _factual_item()
    result = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="54% overall accuracy.",
        retrieved_spans=[SourceSpan(page=1, section="The Results")],
        cited_spans=[SourceSpan(page=1, section="The Results")],
        retrieval=RetrievalMetrics(precision_at_k=0.2, recall_at_k=1.0, mrr_at_k=1.0),
    )
    scored = score_item(item, result, retrieved_context=[item.source_spans[0].excerpt or ""])
    assert scored.retrieval.recall_at_k == 1.0
    assert scored.retrieval.precision_at_k == 0.2
