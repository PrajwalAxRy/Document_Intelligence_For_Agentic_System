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
    _numbers,
    attribute_failure,
    get_scorer,
    numeric_fidelity_two_way,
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


def test_unit_suffixed_wrong_number_lowers_faithfulness() -> None:
    """A corrupted UNIT-SUFFIXED figure ("768d" -> "111d") must lower scorer
    faithfulness. Previously such figures escaped extraction entirely, so
    corrupting them was invisible to the numeric guard (finding 2)."""
    item = GoldenItem(
        id="syn-x",
        question="Why does higher dimensionality matter?",
        category=QuestionCategory.synthesis,
        expected_answer="The 1024d Voyage model beat the 768d OpenAI model.",
        source_spans=[
            SourceSpan(
                page=1,
                section="Dims",
                excerpt="the higher-dimensional Voyage (1024d) beat the OpenAI model (768d)",
            )
        ],
    )
    ctx = [item.source_spans[0].excerpt or ""]
    bad = ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="The 9999d Voyage model beat the 111d OpenAI model.",
        retrieved_spans=[SourceSpan(page=1, section="Dims")],
        cited_spans=[SourceSpan(page=1, section="Dims")],
    )
    gen_bad = DeterministicScorer().score(item, bad, retrieved_context=ctx)
    assert gen_bad.faithfulness is not None and gen_bad.faithfulness < 0.5

    good = bad.model_copy(
        update={"predicted_answer": "The 1024d Voyage model beat the 768d OpenAI model."}
    )
    gen_good = DeterministicScorer().score(item, good, retrieved_context=ctx)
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


# ── Numeric extraction: unit-suffixed figures vs identifier digits ──────────────


def test_unit_suffixed_figures_are_extracted() -> None:
    """Unit-suffixed FIGURES must yield their numeric value (finding 2). Previously
    the negative look-ahead swallowed them and they extracted to NOTHING."""
    assert _numbers("768d") == {"768d"}
    assert _numbers("1024d and 768d") == {"1024d", "768d"}
    assert _numbers("40pp advantage") == {"40pp"}
    assert _numbers("spread of 12bps") == {"12bps"}
    # The currency symbol is now PRESERVED as part of the figure (finding 2), so a
    # currency swap is caught; the unit suffix is still kept too.
    assert _numbers("cost ₹40cr this year") == {"₹40cr"}
    assert _numbers("a 3.5x multiple") == {"3.5x"}
    assert _numbers("54% overall") == {"54%"}


def test_identifier_digits_are_not_extracted() -> None:
    """Digits embedded in identifiers / hyphenated model names are NOT numeric
    claims and must never be extracted (no spurious "3" from text-embedding-3)."""
    assert _numbers("text-embedding-3") == set()
    assert _numbers("text-embedding-3-small") == set()
    assert _numbers("voyage-finance-2") == set()
    # gpt-4o-mini: the 4 follows a hyphen (identifier), so it is suppressed.
    assert _numbers("model gpt-4o-mini") == set()


def test_unit_and_bare_are_distinct_claims() -> None:
    """ "768" and "768d", and "40" and "40%", are DIFFERENT financial claims."""
    assert _numbers("768") == {"768"}
    assert _numbers("768d") == {"768d"}
    assert _numbers("768") != _numbers("768d")
    assert _numbers("40") != _numbers("40%")


def test_two_way_catches_corrupted_unit_suffixed_figure() -> None:
    """Corrupting a unit-suffixed figure in the candidate FAILS the two-way check
    (finding 2): gold "1024d ... 768d" vs candidate "9999d ... 111d"."""
    gold = "The Voyage model (1024d) beat the OpenAI model (768d)."
    good = "The Voyage model (1024d) beat the OpenAI model (768d)."
    corrupt = "The Voyage model (9999d) beat the OpenAI model (111d)."

    ok_good, missing_good, fab_good = numeric_fidelity_two_way(gold, good)
    assert ok_good and not missing_good and not fab_good

    ok_bad, missing_bad, fab_bad = numeric_fidelity_two_way(gold, corrupt)
    assert not ok_bad
    # 1024d/768d dropped AND 9999d/111d fabricated.
    assert missing_bad == {"1024d", "768d"}
    assert fab_bad == {"9999d", "111d"}


def test_two_way_catches_fabricated_extra_number() -> None:
    """A FABRICATED extra figure (present nowhere in gold or context) FAILS even
    though every gold figure is reproduced (finding 1)."""
    gold = "54% overall accuracy."
    candidate = "54% overall accuracy, which is 300% better than random."
    ok, missing, fabricated = numeric_fidelity_two_way(gold, candidate, context=None)
    assert not ok
    assert not missing  # gold's 54% IS reproduced
    assert fabricated == {"300%"}  # the invented figure is caught


def test_two_way_allows_candidate_figure_grounded_in_context() -> None:
    """A candidate figure absent from gold but present in the item's context is
    allowed (it is grounded evidence, not a fabrication)."""
    gold = "The specialized model won."
    candidate = "The specialized model won by 23.75%."
    ctx = "the specialized model showed 23.75 % higher accuracy"
    ok, missing, fabricated = numeric_fidelity_two_way(gold, candidate, context=ctx)
    assert ok, (missing, fabricated)


def test_two_way_bare_number_does_not_satisfy_percentage_gold() -> None:
    """Finding 3: a bare candidate "54" does NOT reconcile with a gold "54%"."""
    ok, missing, fabricated = numeric_fidelity_two_way("54% accuracy", "54 accuracy")
    assert not ok
    assert "54%" in missing
    assert "54" in fabricated


# ── Negative / hyphen-prefixed figures (batch O finding 3) ──────────────────────


def test_negative_figures_are_extracted() -> None:
    """Batch O finding 3: a NEGATIVE figure is a claim and its sign is part of it.
    Previously the leading look-behind dropped any figure preceded by '-', so a
    fabricated '-12%' was invisible to the gate."""
    assert _numbers("down -12% from expected") == {"-12%"}
    assert _numbers("a swing of -40%") == {"-40%"}
    assert _numbers("EBITDA of -5cr") == {"-5cr"}
    # The sign makes a negative figure distinct from its positive twin.
    assert _numbers("-12%") != _numbers("12%")


def test_negative_sign_not_confused_with_identifier_hyphen() -> None:
    """The sign fix must NOT re-introduce identifier digits. A '-' inside a model
    name is preceded by an alnum char, so it is not a sign and its digit stays
    suppressed (no false positive)."""
    assert _numbers("text-embedding-3") == set()
    assert _numbers("text-embedding-3-small") == set()
    assert _numbers("voyage-finance-2") == set()
    # A thousands-separated figure is unaffected.
    assert _numbers("1,024 tokens") == {"1024"}


def test_fabricated_negative_figure_fails_two_way_gate() -> None:
    """A FABRICATED negative extra figure now FAILS the per-item gate: '54% overall
    accuracy (down -12% from expected)' invents '-12%', absent from gold/context."""
    gold = "54% overall accuracy."
    candidate = "54% overall accuracy (down -12% from expected)."
    ok, missing, fabricated = numeric_fidelity_two_way(gold, candidate, context=None)
    assert not ok
    assert not missing  # gold's 54% is reproduced
    assert "-12%" in fabricated


# ── Spaced spelled scale words (batch Q, finding 3) ────────────────────────────


def test_spaced_scale_word_is_part_of_the_figure() -> None:
    """CRITICAL (finding 3): the eval-side extractor USED to drop a spaced spelled scale
    word — '120 crore' and '120 lakh' both normalised to {'120'}, so the two-way gate
    treated them as identical (a 100x magnitude error). The spelled scale is now bound to
    the figure via units.parse_scale, so the two are DISTINCT normalised literals."""
    assert _numbers("revenue was 120 crore") == {"120crore"}
    assert _numbers("revenue was 120 lakh") == {"120lakh"}
    assert _numbers("120 crore") != _numbers("120 lakh")


def test_spaced_scale_two_way_gate_catches_crore_vs_lakh() -> None:
    """CRITICAL (finding 3): '120 crore' vs '120 lakh' now FAILS the two-way gate
    (magnitude mismatch), while '120 crore' vs '120 crore' still PASSES."""
    ok_mismatch, missing, fabricated = numeric_fidelity_two_way(
        "Revenue was 120 crore.", "Revenue was 120 lakh."
    )
    assert not ok_mismatch
    assert "120crore" in missing
    assert "120lakh" in fabricated

    ok_match, missing_ok, fab_ok = numeric_fidelity_two_way(
        "Revenue was 120 crore.", "Revenue was 120 crore."
    )
    assert ok_match and not missing_ok and not fab_ok


def test_attached_scale_suffix_still_works() -> None:
    """Regression guard (finding 3): attached suffixes are untouched — '₹40cr' and '768d'
    keep their surface unit, and a bare figure with no trailing scale word stays bare."""
    assert _numbers("₹40cr on the balance sheet") == {"₹40cr"}
    assert _numbers("the OpenAI model (768d)") == {"768d"}
    assert _numbers("54 seats") == {"54"}  # no scale word following → bare, unchanged


def test_faithful_negative_figure_passes_two_way_gate() -> None:
    """A faithful negative figure grounded in gold/context is allowed (not dropped
    over its sign)."""
    gold = "Margins fell by -40% year on year."
    candidate = "Margins fell by -40% year on year."
    ok, missing, fabricated = numeric_fidelity_two_way(gold, candidate)
    assert ok, (missing, fabricated)


# ── Ordinal day + currency-symbol extraction (finding 2) ────────────────────────


def test_ordinal_day_figures_are_extracted() -> None:
    """Ordinal DAY figures ("20th", "3rd", "1st", "22nd") are numeric claims and
    must be extracted with their ordinal suffix preserved — previously the day was
    eaten and only the year survived (finding 2)."""
    assert _numbers("December 20th, 2024") == {"20th", "2024"}
    assert _numbers("the 3rd of March") == {"3rd"}
    assert _numbers("1st and 22nd") == {"1st", "22nd"}
    # A bare "20" and an ordinal "20th" are distinct claims.
    assert _numbers("20") != _numbers("20th")


def test_date_day_substitution_is_caught() -> None:
    """Corrupting the ordinal day (20th -> 25th) must FAIL the two-way check; the
    year is a separate figure and is unaffected (finding 2)."""
    gold = "It was published on December 20th, 2024."
    good = "It was published on December 20th, 2024."
    corrupt = "It was published on December 25th, 2024."

    ok_good, miss_good, fab_good = numeric_fidelity_two_way(gold, good)
    assert ok_good and not miss_good and not fab_good

    ok_bad, miss_bad, fab_bad = numeric_fidelity_two_way(gold, corrupt)
    assert not ok_bad
    assert "20th" in miss_bad
    assert "25th" in fab_bad


def test_currency_symbol_is_preserved() -> None:
    """A leading currency symbol is preserved as part of the figure so a bare
    number never reconciles with a currency amount, and symbols are distinct
    (finding 2)."""
    assert _numbers("cost below $0.01 today") == {"$0.01"}
    assert _numbers("₹40cr in revenue") == {"₹40cr"}
    assert _numbers("$0.01") != _numbers("0.01")
    assert _numbers("$0.01") != _numbers("₹0.01")


def test_currency_swap_is_caught() -> None:
    """Swapping a currency symbol for a word ("$0.01" -> "EUR 0.01") must FAIL: the
    symbol is present on one side only, so the amounts do not reconcile (finding 2).
    The bare token count ("190,000") is unaffected."""
    gold = "Under $0.01 for roughly 190,000 tokens."
    swap = "Under EUR 0.01 for roughly 190,000 tokens."
    ctx = "cost below $0.01 for roughly 190,000 tokens"

    ok, missing, fabricated = numeric_fidelity_two_way(gold, swap, context=ctx)
    assert not ok
    assert "$0.01" in missing  # the symbol-bearing gold figure not reproduced
    assert "0.01" in fabricated  # the bare EUR amount is not grounded


def test_clean_currency_and_date_fixtures_pass() -> None:
    """No false positives on clean fixtures: an unchanged currency amount and an
    unchanged date reconcile, and a model name / thousands separator stay clean."""
    # Clean currency + thousands separator.
    ok_cur, _, _ = numeric_fidelity_two_way(
        "Under $0.01 for roughly 190,000 tokens.",
        "Under $0.01 for roughly 190,000 tokens.",
        context="cost below $0.01 for roughly 190,000 tokens",
    )
    assert ok_cur
    # Clean date.
    ok_date, _, _ = numeric_fidelity_two_way(
        "Published December 20th, 2024.",
        "Published December 20th, 2024.",
        context="By Jacky Liang December 20th, 2024",
    )
    assert ok_date
    # Model-name digits are not claims -> nothing to reconcile, passes.
    ok_model, _, _ = numeric_fidelity_two_way(
        "It uses text-embedding-3-small.", "It uses text-embedding-3-small."
    )
    assert ok_model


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
