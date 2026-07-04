"""Tests for Milestone 4.2 — grounding & citation enforcement.

Run with ``pytest -k grounding``. Hermetic: no API keys, no infra. The LLM
support check is monkeypatched so entailment is deterministic; the structural
half of the check is pure and needs no mocking.

Coverage (maps to the milestone DoD):
- uncited claim dropped by the structural check (no LLM);
- claim citing a chunk NOT in the retrieved set dropped (no LLM);
- abstention when nothing is grounded (not-in-doc / irrelevant retrieval);
- surviving claims carry resolvable provenance copied from the SearchResult;
- support=yes and support=no paths, both via a mocked ``complete``;
- poisoned-context case: evidence says X, claim asserts not-X → dropped.
"""

from __future__ import annotations

import pytest
from app.models.chunks import ChunkMetadata, ChunkType
from app.models.grounding import SourceClass, SupportVerdict
from app.models.retrieval import SearchResult
from app.reasoning import grounding


def _result(
    chunk_id: str, text: str, *, page: int = 5, section: str = "Financials"
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        metadata=ChunkMetadata(
            doc_id="rhp-1",
            doc_version="v1",
            parser="mistral",
            page_start=page,
            page_end=page,
            section=section,
            section_path=f"Chapter 3 > {section}",
            content_type=ChunkType.text,
            bbox=[10.0, 20.0, 30.0, 40.0],
        ),
    )


def _mock_complete(monkeypatch: pytest.MonkeyPatch, response: str) -> None:
    """Force the LLM support check to return a fixed response string."""

    def fake(*_args: object, **_kwargs: object) -> str:
        return response

    monkeypatch.setattr(grounding, "complete", fake)


# ── Claim parsing (deterministic) ─────────────────────────────────────────────


def test_grounding_parse_claims_splits_and_extracts_markers() -> None:
    answer = "Revenue grew 24% in FY23. [chunk-1]\nIt has three plants. [chunk-2][chunk-3]"
    claims = grounding.parse_claims(answer)
    assert len(claims) == 2
    assert claims[0].citations == ["chunk-1"]
    assert claims[1].citations == ["chunk-2", "chunk-3"]
    # Markers are stripped from the claim text.
    assert "[" not in claims[0].text


# ── Structural check bites without any LLM call ───────────────────────────────


def test_grounding_uncited_claim_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    # If the LLM were called this would raise (no keys / real client); it must not be.
    def boom(*_a: object, **_k: object) -> str:  # pragma: no cover - must not run
        raise AssertionError("support_check must not run for an uncited claim")

    monkeypatch.setattr(grounding, "complete", boom)

    results = [_result("chunk-1", "Revenue was ₹100 crore in FY23.")]
    answer = "Revenue was ₹100 crore in FY23."  # no [chunk-x] marker
    ga = grounding.ground_answer(answer, results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.uncited


def test_grounding_claim_citing_missing_chunk_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: object, **_k: object) -> str:  # pragma: no cover - must not run
        raise AssertionError("support_check must not run for an unresolved citation")

    monkeypatch.setattr(grounding, "complete", boom)

    results = [_result("chunk-1", "Revenue was ₹100 crore in FY23.")]
    answer = "Revenue was ₹100 crore in FY23. [chunk-99]"  # not retrieved
    ga = grounding.ground_answer(answer, results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unresolved


# ── Support-check paths (mocked LLM) ──────────────────────────────────────────


def test_grounding_supported_claim_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Total revenue was ₹100 crore in FY23.")]
    answer = "Revenue was ₹100 crore in FY23. [chunk-1]"

    ga = grounding.ground_answer(answer, results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported
    assert ga.confidence == pytest.approx(0.95)


def test_grounding_unsupported_claim_dropped_then_abstains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "The company sells cement.")]
    answer = "The company sells steel. [chunk-1]"

    ga = grounding.ground_answer(answer, results)

    assert ga.abstained is True  # only claim was dropped → nothing grounded
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


# ── Provenance is resolvable and copied from the SearchResult ─────────────────


def test_grounding_survivor_carries_resolvable_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was ₹100 crore in FY23.", page=42, section="MD&A")]
    answer = "Revenue was ₹100 crore in FY23. [chunk-1]"

    ga = grounding.ground_answer(answer, results)

    cit = ga.claims[0].citations[0]
    assert cit.chunk_id == "chunk-1"
    assert cit.page_start == 42
    assert cit.section == "MD&A"
    assert cit.bbox == [10.0, 20.0, 30.0, 40.0]
    assert cit.excerpt  # verbatim span carried for the reviewer
    assert cit.source_class == SourceClass.document  # doc, not web


# ── Abstention: not-in-doc / empty retrieval → no fabrication ─────────────────


def test_grounding_abstains_when_no_grounding_possible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: object, **_k: object) -> str:  # pragma: no cover - must not run
        raise AssertionError("no support check should run with empty retrieval")

    monkeypatch.setattr(grounding, "complete", boom)

    # Retrieval returned nothing relevant; the generator still cited a bogus id.
    ga = grounding.ground_answer("The IPO price band is ₹500. [chunk-1]", results=[])

    assert ga.abstained is True
    assert not ga.claims  # nothing fabricated
    assert ga.answer_text.startswith("I don't know")


def test_grounding_abstains_on_empty_answer() -> None:
    ga = grounding.ground_answer("   \n  ", results=[_result("chunk-1", "x")])
    assert ga.abstained is True
    assert not ga.claims


# ── Poisoned context: evidence says X, claim asserts not-X → dropped ──────────


def test_grounding_poisoned_context_claim_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Evidence explicitly contradicts the claim; a faithful verifier returns NO.
    _mock_complete(monkeypatch, "NO\n0.98")
    results = [_result("chunk-1", "The company reported a net LOSS of ₹20 crore in FY23.")]
    answer = "The company reported a net profit of ₹20 crore in FY23. [chunk-1]"

    ga = grounding.ground_answer(answer, results)

    assert ga.abstained is True
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


# ── 100% of survivors are grounded (DoD): no ungrounded claim survives ────────


def test_grounding_only_supported_claims_survive_mixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two grounded, one contradicted, one uncited → only the two grounded survive.
    def selective(messages: list[dict[str, str]], **_k: object) -> str:
        content = messages[0]["content"]
        return "NO\n0.9" if "steel" in content else "YES\n0.9"

    monkeypatch.setattr(grounding, "complete", selective)

    results = [
        _result("chunk-1", "Revenue was ₹100 crore in FY23."),
        _result("chunk-2", "The company operates two cement plants."),
        _result("chunk-3", "The company sells cement."),
    ]
    answer = (
        "Revenue was ₹100 crore in FY23. [chunk-1]\n"
        "It operates two cement plants. [chunk-2]\n"
        "It also sells steel. [chunk-3]\n"
        "It is the market leader."  # uncited
    )

    ga = grounding.ground_answer(answer, results)

    # 2 of 4 grounded == 50% == MIN_GROUNDED_FRACTION floor (inclusive) → accepted.
    assert ga.abstained is False
    assert len(ga.claims) == 2
    assert {c.text for c in ga.claims} == {
        "Revenue was ₹100 crore in FY23.",
        "It operates two cement plants.",
    }
    assert all(c.citations for c in ga.claims)  # every survivor is cited
    assert len(ga.dropped_claims) == 2


# ── Calculation source class: numeric fidelity ────────────────────────────────


def test_grounding_calc_number_admitted_via_calculation_citation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A figure the span does not literally state is admitted when the claim
    EXPLICITLY references the value-matching calc via a [calc-N] marker — via a
    source_class=calculation citation, not the entailment judge (which says NO)."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")  # entailment judge does NOT support it
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    calc = CalcResult(
        operation=Operation.expression,
        value=Decimal("20"),
        expression="(120-100)/100*100",
        unit="%",
    )
    ga = grounding.ground_answer(
        "Revenue grew 20% year over year. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is False
    calc_cites = [c for c in ga.claims[0].citations if c.source_class == SourceClass.calculation]
    assert calc_cites
    assert calc_cites[0].chunk_id == "calc-0"
    assert calc_cites[0].calc_provenance is not None
    assert calc_cites[0].calc_provenance.expression == "(120-100)/100*100"


def test_grounding_freehand_number_without_calc_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A number with NO matching CalcResult and no span entailment stays dropped —
    free-hand numbers remain inadmissible even when calc_results are supplied."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    # A calc exists but for a DIFFERENT value (20), not the fabricated 37.
    calc = CalcResult(operation=Operation.expression, value=Decimal("20"), expression="x")
    ga = grounding.ground_answer(
        "Revenue grew 37% year over year. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is True
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


# ── Calc contamination holes (batch-E fix): value collision never admits ───────


def test_grounding_calc_value_collision_without_reference_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HOLE 1: CalcResult=20 (a growth rate) must NOT admit an unrelated claim
    'The dividend payout ratio is 20%.' by pure value collision. Without a
    [calc-N] reference the claim is dropped (span does not entail it either)."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    calc = CalcResult(
        operation=Operation.growth_rate, value=Decimal("20"), expression="x", unit="%"
    )
    ga = grounding.ground_answer(
        "The dividend payout ratio is 20%. [chunk-1]",  # no [calc-0] reference
        results,
        calc_results=[calc],
    )
    assert ga.abstained is True
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_calc_reference_with_fabricated_number_riding_along_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HOLE 2: CalcResult=1200 must NOT admit 'Revenue grew 24% to 1,200 crore'
    with a fabricated 24% riding along. Even with a correct [calc-0] reference for
    1200, the unaccounted 24 (not span-supported, not calc-backed) drops the whole
    claim — no fabricated number rides in on a real calc."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")  # span does not entail 24% or 1200
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    calc = CalcResult(operation=Operation.sum, value=Decimal("1200"), expression="x")
    ga = grounding.ground_answer(
        "Revenue grew 24% to 1,200 crore. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is True
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported
    assert not ga.claims


def test_grounding_calc_pool_not_borrowable_across_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HOLE 3: the calc pool is not a free-for-all — a claim that does not
    reference calc-0 cannot borrow its value, even though the value collides."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "Some prose that does not state the figure.")]
    calc = CalcResult(operation=Operation.expression, value=Decimal("42"), expression="x")
    ga = grounding.ground_answer(
        "The unrelated metric is 42. [chunk-1]",  # collides with calc value, no ref
        results,
        calc_results=[calc],
    )
    assert ga.abstained is True
    assert not ga.claims


def test_grounding_calc_reference_all_numbers_accounted_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion: a correctly-referenced, value-matching calc-derived number whose
    ONLY numeric literal is the calc value survives via the calculation citation."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    calc = CalcResult(
        operation=Operation.expression,
        value=Decimal("20"),
        expression="(120-100)/100*100",
        unit="%",
    )
    ga = grounding.ground_answer(
        "Revenue grew 20% year over year. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is False
    assert len(ga.claims) == 1
    calc_cites = [c for c in ga.claims[0].citations if c.source_class == SourceClass.calculation]
    assert calc_cites and calc_cites[0].chunk_id == "calc-0"


# ── Judge-not-trusted-on-numbers (batch-H finding 2) ──────────────────────────


def test_grounding_judge_yes_but_number_absent_from_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The weakest-link fix: a lenient judge says YES to a claim whose asserted
    number the cited span never states. The deterministic numeric gate (applied
    REGARDLESS of the judge) drops it: 999 is neither in the span (100) nor
    calc-backed."""
    _mock_complete(monkeypatch, "YES\n0.95")  # lenient judge vouches for the prose
    results = [_result("chunk-1", "Revenue was 100 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 999 crore. [chunk-1]", results)

    assert ga.abstained is True  # only claim dropped → nothing grounded
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_judge_yes_and_number_present_in_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion: judge YES AND the asserted number is present verbatim in the cited
    span → survives. The numeric gate is not refusing all numbers, only fabricated
    ones."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 100 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 100 crore. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_judge_yes_calc_backed_number_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A judge-YES claim whose number is NOT in the span but IS the value of a
    referenced calc still survives — calc-backed numbers remain admissible under the
    deterministic gate."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    calc = CalcResult(
        operation=Operation.expression,
        value=Decimal("20"),
        expression="(120-100)/100*100",
        unit="%",
    )
    ga = grounding.ground_answer(
        "Revenue grew 20% year over year. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is False
    assert len(ga.claims) == 1
    calc_cites = [c for c in ga.claims[0].citations if c.source_class == SourceClass.calculation]
    assert calc_cites and calc_cites[0].chunk_id == "calc-0"


def test_grounding_judge_yes_fiscal_year_digit_not_a_free_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3: a fabricated '23' must NOT ride along on an 'FY23' mention. The
    span says FY23 (a period) but not the figure 23; even with judge YES the claim
    'Revenue was 23 crore. [chunk-1]' is dropped because 23 is not an asserted
    figure in the span."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 23 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_numeric_tokens_ignore_fiscal_year() -> None:
    """Direct (finding 3): FY tokens contribute no digits to the literal set."""
    from decimal import Decimal

    assert grounding._numeric_tokens("Revenue was 120 crore in FY23.") == {Decimal("120")}
    assert grounding._numeric_tokens("Compared FY2023 to FY22.") == set()


# ── Finding 2: scale-word reconciliation (crore vs lakh = 100x error) ─────────


def test_grounding_scale_mismatch_crore_vs_lakh_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (finding 2): a lenient judge says YES, but the claim asserts '120
    crore' while the span states '120 lakh' — a 100x magnitude error. The scale gate
    (same value AND same scale required) drops it: bare Decimal equality alone would
    wrongly admit it."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 lakh in FY23.")]
    ga = grounding.ground_answer("Revenue was 120 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_scale_match_survives(monkeypatch: pytest.MonkeyPatch) -> None:
    """Companion (finding 2): the SAME value WITH the SAME scale present in the span
    survives — the scale gate is not refusing all scaled figures, only mismatches."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 120 crore. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_scale_present_in_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (finding 2): scale present on the claim AND present at the same value
    in the span (amid other figures) survives."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


# ── Finding 3: worded numeric magnitudes must not bypass the gate ─────────────


def test_grounding_worded_magnitude_absent_from_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MAJOR (finding 3): 'five hundred crore' yields no DIGIT literals, so the old
    digit-only gate returned True and (judge YES) admitted it against an unrelated
    span. The number-word presence gate drops it: the worded magnitude is absent from
    the span."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The company sells cement across three states.")]
    ga = grounding.ground_answer("The company earned five hundred crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_worded_magnitude_present_in_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (finding 3): the same worded magnitude present verbatim in the cited
    span survives — presence-in-span is the gate, fail-closed but not over-refusing."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The company earned five hundred crore in FY23.")]
    ga = grounding.ground_answer("The company earned five hundred crore. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


# ── Finding 1 (batch O): scale-word abbreviations must not drop faithful figures ──


def test_grounding_spelled_scale_matches_abbreviated_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch O finding 1: the worded gate USED to do raw containment of the spelled
    scale word 'crore', so 'Revenue was 120 crore' was wrongly dropped against a span
    that abbreviates 'Rs. 120 Cr' (source abbreviates; LLM spells out — the common
    direction). The scale-fidelity gate reconciles crore≡Cr, so the faithful figure
    now SURVIVES instead of the whole answer falsely abstaining."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue for the year was Rs. 120 Cr (FY23).")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


def test_grounding_scale_mismatch_still_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion: excluding scale WORDS from the worded gate must NOT weaken scale
    fidelity. '120 crore' against a span stating '120 lakh' is a 100x magnitude error
    and is still DROPPED by the scale-fidelity gate (crore != lakh)."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue for the year was Rs. 120 lakh (FY23).")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_worded_count_fabrication_still_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion: a genuine COUNT-word fabrication is still caught. 'five directors'
    against a span that names no 'five' is dropped — count words remain under the
    worded presence-in-span gate even though scale words were removed from it."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The board comprises seven directors as of FY23.")]
    ga = grounding.ground_answer("The board has five directors. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


# ── Finding 4: bare calendar years / quarters are not accounted-for figures ────


def test_grounding_bare_calendar_year_not_a_free_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: a fabricated '2023 crore' must NOT be admitted because the span
    mentions the calendar year 2023. In date context the year is stripped, so it is
    not an asserted figure; the claim's '2023' figure is unaccounted and dropped."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue rose sharply in 2023 across all segments.")]
    ga = grounding.ground_answer("Revenue was 2023 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_numeric_tokens_ignore_calendar_year_and_quarter() -> None:
    """Direct (finding 4): bare calendar years in a date context and ``Q1 2023``
    tokens contribute no digits, while a genuine grouped magnitude is untouched."""
    from decimal import Decimal

    assert grounding._numeric_tokens("Revenue grew in 2023 sharply.") == set()
    assert grounding._numeric_tokens("Sales in Q1 2023 were strong.") == set()
    # A genuine grouped magnitude is still a figure.
    assert grounding._numeric_tokens("The value 1,250 was reported.") == {Decimal("1250")}


# ── Support-response parsing edge cases ───────────────────────────────────────


def test_grounding_support_response_bare_yes_does_not_clear_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare 'YES' with no confidence must NOT be pinned to the floor and clear
    the abstention gate: a survivor's confidence must independently exceed the
    floor, so a confidence-less YES is fail-closed to unsupported."""
    _mock_complete(monkeypatch, "YES")  # no confidence line
    supported, conf = grounding.support_check("claim", "evidence")
    assert supported is False
    assert conf == 0.0


def test_grounding_support_response_hedged_yes_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hedged verdict line ('YES, but this is NOT stated…') is not a clean
    affirmative and must be treated as unsupported (fail-closed), even though it
    starts with 'YES'."""
    _mock_complete(monkeypatch, "YES, but this is NOT stated in the evidence\n0.95")
    supported, conf = grounding.support_check("claim", "evidence")
    assert supported is False
    assert conf == 0.0


def test_grounding_support_response_yes_at_floor_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A YES whose confidence merely equals the floor cannot clear the mean-
    confidence gate; it is fail-closed to unsupported."""
    _mock_complete(monkeypatch, f"YES\n{grounding.MIN_MEAN_CONFIDENCE}")
    supported, conf = grounding.support_check("claim", "evidence")
    assert supported is False
    assert conf == 0.0


def test_grounding_support_response_garbage_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_complete(monkeypatch, "maybe, hard to say")
    supported, conf = grounding.support_check("claim", "evidence")
    assert supported is False
    assert conf == 0.0


def test_grounding_supported_beyond_excerpt_cutoff_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A claim supported only by text BEYOND the 300-char display excerpt must not
    be dropped: the support check runs against the full retrieved span, while the
    truncated excerpt is display-only provenance."""
    # Build a span whose supporting sentence lives well past the excerpt cutoff.
    filler = "The prospectus discusses the business at length. " * 12  # > 300 chars
    supporting = "The promoter holds 55% of the equity share capital."
    full_text = filler + supporting
    results = [_result("chunk-1", full_text)]

    captured: dict[str, str] = {}

    def fake(messages: list[dict[str, str]], **_k: object) -> str:
        captured["evidence"] = messages[0]["content"]
        # A faithful verifier: YES only because the full span contains the fact.
        return "YES\n0.95" if "55%" in messages[0]["content"] else "NO\n0.9"

    monkeypatch.setattr(grounding, "complete", fake)

    ga = grounding.ground_answer(
        "The promoter holds 55% of the equity share capital. [chunk-1]", results
    )

    # The full span (with the beyond-cutoff fact) reached the support check…
    assert "55%" in captured["evidence"]
    assert len(captured["evidence"]) > grounding._EXCERPT_MAX
    # …so the claim survived, while its display excerpt stays truncated.
    assert ga.abstained is False
    assert len(ga.claims) == 1
    cit = ga.claims[0].citations[0]
    assert cit.excerpt is not None and cit.excerpt.endswith("…")


# ── Batch P: unit-aware numeric gate (percentage / currency vs bare) ──────────


def test_grounding_percentage_vs_crore_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch P): the judge says YES, but the claim asserts '120%' while the
    span states '120 crore'. The unit-aware figure gate requires value AND kind to
    match — a '%' figure is never satisfied by a bare/crore figure — so the fabricated
    percentage framing is DROPPED even with a lenient judge."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "EBITDA was 120 crore in FY23.")]
    ga = grounding.ground_answer("EBITDA margin was 120% in FY23. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_percentage_vs_currency_crore_return_on_equity_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch P: 'Return on equity was 500%.' against a span 'Net worth stood at 500
    crore.' is a count→percentage reframe and DROPS (500% != 500 crore)."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Net worth stood at 500 crore.")]
    ga = grounding.ground_answer("Return on equity was 500%. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims


def test_grounding_percentage_faithful_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch P): a faithful '12%' claim against a span that states '12%'
    SURVIVES — the unit-aware gate matches value AND kind (% ↔ %)."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The EBITDA margin was 12% in FY23.")]
    ga = grounding.ground_answer("EBITDA margin was 12% in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


def test_grounding_percentage_spaced_percent_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch P): a '12%' claim is supported by a span that spaces its
    percent sign ('12 %') — the shared extractor normalises the inner space."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The margin was 12 % in FY23.")]
    ga = grounding.ground_answer("Margin was 12% in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


def test_grounding_currency_symbol_vs_bare_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch P (currency kind): '$12' against a span that states a bare '12' DROPS —
    a currency figure is not satisfied by a bare number of the same value."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The board approved a bonus of 12 shares per holder.")]
    ga = grounding.ground_answer("The dividend was $12 per share. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims


def test_grounding_currency_symbol_match_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch P currency): '$12' against a span stating '$12' SURVIVES."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The declared dividend was $12 per share.")]
    ga = grounding.ground_answer("The dividend was $12 per share. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


def test_grounding_typed_literals_tag_percent_and_bare_distinctly() -> None:
    """Direct (batch P): the shared typed extractor tags % / currency distinctly while
    scale words collapse to the bare kind so crore≡Cr still reconciles."""
    from decimal import Decimal

    from app.reasoning.numeric_text import TypedFigure, typed_numeric_literals

    assert typed_numeric_literals("margin was 12%") == {TypedFigure(Decimal("12"), "%")}
    assert typed_numeric_literals("EBITDA was 120 crore") == {TypedFigure(Decimal("120"), "")}
    assert typed_numeric_literals("EBITDA was 120 Cr") == {TypedFigure(Decimal("120"), "")}
    assert typed_numeric_literals("dividend of $12") == {TypedFigure(Decimal("12"), "$")}
    # % and bare of the same value are distinct figures.
    assert typed_numeric_literals("12%") != typed_numeric_literals("12")


# ── Batch R finding 1: clause-level figure↔label↔period attribution ───────────


def test_grounding_metric_swap_within_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch R finding 1): a lenient judge says YES, and the claim's figure
    (120) DOES appear somewhere in the cited span, but attached to a DIFFERENT metric.
    The span bundles two metrics sharing a unit ("Revenue was 120 crore and profit was
    20 crore in FY23"); the claim swaps the label ("Profit was 120 crore" — profit is
    really 20). Whole-span set membership admitted it; the clause co-occurrence gate
    requires the figure and its label ("profit") in ONE clause, so it DROPS."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and profit was 20 crore in FY23.")]
    ga = grounding.ground_answer("Profit was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_wrong_year_attribution_within_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch R finding 1): a lenient judge YES; the claim's figure (120)
    appears in the span but in the WRONG fiscal year. Span: "Revenue was 120 crore in
    FY22 and 150 crore in FY23"; claim asserts 120 crore in FY23 (120 is the FY22
    figure). The period-disciplined clause gate DROPS it: the clause carrying 120 names
    FY22, which conflicts with the claim's FY23."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in FY22 and 150 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_wrong_bare_calendar_year_attribution_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch R "Also": bare calendar years align with FY tokens for period discipline.
    Span: "Revenue was 120 crore in 2022 and 150 crore in 2023"; claim asserts 120
    crore in 2023 (120 is the 2022 figure). The clause carrying 120 names 2022, so the
    period-disciplined clause gate DROPS the mis-attributed figure even though both are
    bare calendar years."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in 2022 and 150 crore in 2023.")]
    ga = grounding.ground_answer("Revenue was 120 crore in 2023. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_fy_and_bare_year_align_for_faithful_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch R "Also"): a bare-calendar-year claim ("in 2023") is FAITHFULLY
    supported by an FY-token span clause ("in FY23") for the SAME figure — FY23 ≡ 2023.
    The period axis must not drop this."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    ga = grounding.ground_answer("Revenue was 120 crore in 2023. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1


def test_grounding_faithful_single_metric_single_period_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch R finding 1): a faithful single-metric, single-period claim whose
    figure+label+period genuinely co-occur in one clause of the span SURVIVES — the
    clause gate is not refusing all figures, only mis-attributed ones."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23 and 100 crore in FY22.")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


# ── Batch S: coordinated positional-list attribution ("A and B … X and Y respectively") ─


def test_grounding_respectively_list_wrong_figure_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch S): a lenient judge YES and the claim's figure (120) DOES appear
    in the span, but the span is a coordinated positional list ("Revenue and profit
    before tax were 120 crore and 20 crore respectively") where 120 is bound to REVENUE
    and 20 to profit-before-tax. Naive clause splitting mis-bound "profit before tax" to
    120; positional alignment binds it to 20, so the wrong claim "Profit before tax was
    120 crore" DROPS."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [
        _result(
            "chunk-1",
            "Revenue and profit before tax were 120 crore and 20 crore respectively.",
        )
    ]
    ga = grounding.ground_answer("Profit before tax was 120 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_respectively_list_correct_positional_figure_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch S): the POSITIONALLY-correct claim against the same list ("Profit
    before tax was 20 crore") SURVIVES — positional alignment binds 20 to profit-before-
    tax, so the faithful figure is kept (the gate drops only mis-attributed figures)."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [
        _result(
            "chunk-1",
            "Revenue and profit before tax were 120 crore and 20 crore respectively.",
        )
    ]
    ga = grounding.ground_answer("Profit before tax was 20 crore. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_stood_at_list_wrong_figure_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch S): the comma-separated "stood at" list variant ("EBITDA and PAT
    stood at 500 crore, 300 crore") — 500 is EBITDA, 300 is PAT. The claim "PAT was 500
    crore" binds PAT to the wrong position, so it DROPS."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "EBITDA and PAT stood at 500 crore, 300 crore.")]
    ga = grounding.ground_answer("PAT was 500 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_stood_at_list_correct_positional_figure_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch S): the positionally-correct "PAT was 300 crore" SURVIVES against
    the same "EBITDA and PAT stood at 500 crore, 300 crore" list."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "EBITDA and PAT stood at 500 crore, 300 crore.")]
    ga = grounding.ground_answer("PAT was 300 crore. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_distributed_pairing_still_survives_after_batch_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard (batch S): the ordinary distributed pairing ("Revenue was 120
    crore and profit was 20 crore" — each conjunct carries its own label AND figure) is
    NOT a positional list; the faithful "Revenue was 120 crore" still SURVIVES and the
    same-clause metric swap "Profit was 120 crore" still DROPS."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and profit was 20 crore.")]

    survives = grounding.ground_answer("Revenue was 120 crore. [chunk-1]", results)
    assert survives.abstained is False
    assert len(survives.claims) == 1

    swap = grounding.ground_answer("Profit was 120 crore. [chunk-1]", results)
    assert swap.abstained is True
    assert not swap.claims


# ── Batch R finding 2: calc scale-fidelity (bare calc must not back a scaled claim) ─


def test_grounding_calc_bare_value_does_not_back_scaled_claim_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch R finding 2): a referenced calc with a BARE value (scale=None)
    must NOT satisfy a SCALE-qualified claim figure. Claim "Revenue was 120 crore" vs a
    span "Revenue was 120 lakh" with a referenced calc value=120, scale=None: admitting
    it hides a 100x crore-vs-lakh error. The scale gate now requires the calc to carry
    the SAME scale, so it DROPS."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "Revenue was 120 lakh in FY23.")]
    calc = CalcResult(operation=Operation.expression, value=Decimal("120"), expression="x")
    ga = grounding.ground_answer(
        "Revenue was 120 crore in FY23. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_calc_matching_scale_backs_scaled_claim_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch R finding 2): a referenced calc carrying the SAME scale as the
    claim figure (value=120, scale=crore) backs a "120 crore" claim the span does not
    state — scale-matched calc provenance is admissible."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation, Scale

    _mock_complete(monkeypatch, "NO\n0.9")
    results = [_result("chunk-1", "The consolidated figures are set out in the table.")]
    calc = CalcResult(
        operation=Operation.sum,
        value=Decimal("120"),
        expression="100+20",
        scale=Scale.crore,
    )
    ga = grounding.ground_answer(
        "Total revenue was 120 crore. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is False
    assert len(ga.claims) == 1
    calc_cites = [c for c in ga.claims[0].citations if c.source_class == SourceClass.calculation]
    assert calc_cites and calc_cites[0].chunk_id == "calc-0"


# ── Batch T: multi-token labels (comma / label-internal "and") must not false-drop ─
#
# The clause splitter shreds a metric LABEL that contains a comma ("Property, plant and
# equipment") or a label-internal "and" ("Trade and other receivables"), so no single
# clause held all the label anchors alongside the figure and a VERBATIM-faithful claim was
# wrongly dropped. The fix: the strict clause/positional gate is needed only to
# DISAMBIGUATE a span holding MORE THAN ONE metric figure of the claim figure's kind; when
# the claim's figure is unambiguous in the span, accept on whole-span anchor+figure(+period)
# membership. Date components ("as at March 31, 2023") are not alternative metric values and
# do not create ambiguity. The disambiguation teeth (metric-swap / wrong-year / positional)
# are preserved because those spans genuinely hold two same-kind figures.


def test_grounding_comma_label_with_trailing_date_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch T): the comma-label regression. A verbatim-faithful claim
    "Property, plant and equipment was 450 crore" against a span that adds a trailing date
    ("… as at March 31, 2023") must SURVIVE. The comma shreds the label across clauses and
    the date adds a day (31) and year (2023) to the span, but 450 is the only genuine metric
    figure of its kind, so the claim is unambiguous and accepted on whole-span membership."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [
        _result("chunk-1", "Property, plant and equipment was 450 crore as at March 31, 2023.")
    ]
    ga = grounding.ground_answer("Property, plant and equipment was 450 crore. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_and_only_labels_survive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch T: ordinary balance-sheet / P&L line items whose LABEL contains an "and"
    ("Trade and other receivables", "Research and development expense", "Furniture and
    fixtures") are single-metric, so each faithful claim SURVIVES — the label-internal "and"
    must not be treated as a figure-coordination boundary."""
    _mock_complete(monkeypatch, "YES\n0.95")
    cases = [
        (
            "Trade and other receivables were 120 crore",
            "Trade and other receivables were 120 crore.",
        ),
        (
            "Research and development expense was 30 crore",
            "Research and development expense was 30 crore.",
        ),
        ("Furniture and fixtures were 12 crore", "Furniture and fixtures were 12 crore."),
    ]
    for claim, span in cases:
        results = [_result("chunk-1", span)]
        ga = grounding.ground_answer(f"{claim}. [chunk-1]", results)
        assert ga.abstained is False, claim
        assert len(ga.claims) == 1, claim
        assert ga.claims[0].verdict == SupportVerdict.supported, claim


def test_grounding_batch_t_teeth_still_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch T guard: the whole-span fallback must NOT reopen the disambiguation teeth.
    Each span below holds TWO same-kind metric figures, so it stays multi-candidate and the
    strict clause / positional gate DROPS the mis-attributed claim:
      * metric-swap ("Profit was 120 crore" vs "Revenue was 120 crore and profit was 20 crore");
      * wrong-year ("Revenue was 120 crore in FY23" vs "…120 crore in FY22 and 150 crore in FY23");
      * positional list ("Profit before tax was 120 crore" vs a "…respectively" list)."""
    _mock_complete(monkeypatch, "YES\n0.95")
    teeth = [
        (
            "Profit was 120 crore. [chunk-1]",
            "Revenue was 120 crore and profit was 20 crore.",
        ),
        (
            "Revenue was 120 crore in FY23. [chunk-1]",
            "Revenue was 120 crore in FY22 and 150 crore in FY23.",
        ),
        (
            "Profit before tax was 120 crore. [chunk-1]",
            "Revenue and profit before tax were 120 crore and 20 crore respectively.",
        ),
    ]
    for answer, span in teeth:
        results = [_result("chunk-1", span)]
        ga = grounding.ground_answer(answer, results)
        assert ga.abstained is True, answer
        assert not ga.claims, answer
        assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported, answer


def test_grounding_single_figure_wrong_year_still_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch T guard: the whole-span fallback still enforces PERIOD membership. A
    single-figure span "Revenue was 120 crore in FY22" does NOT support "Revenue was 120
    crore in FY23" — the claim's asserted period FY23 is absent from the span, so it DROPS
    even though the figure is unambiguous."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 crore in FY22.")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_count_to_percent_reframe_still_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch T guard: the fallback keeps unit-KIND fidelity. A "120%" claim is not backed
    by a span stating "120 crore" (a count→percentage reframe) — the typed gate rejects the
    kind mismatch before the clause gate runs, so it DROPS."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Operating margin was reported as 120 crore.")]
    ga = grounding.ground_answer("Operating margin was 120%. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims


def test_grounding_crore_vs_lakh_scale_mismatch_still_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch T guard: the fallback keeps SCALE fidelity. A single-figure span "…was 120
    lakh" does NOT support a "…was 120 crore" claim (a 100x error) — the scale gate rejects
    the crore-vs-lakh mismatch, so it DROPS."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Property, plant and equipment was 120 lakh.")]
    ga = grounding.ground_answer("Property, plant and equipment was 120 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims


def test_grounding_faithful_single_metric_single_period_survives_batch_t(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch T companion: a plain faithful single-metric single-period claim SURVIVES, and
    the abbreviated scale "120 Cr" reconciles with the spelled "120 crore" (scale gate)."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 120 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 120 Cr in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


# ── Batch U: cross-kind metric swap must fail closed (ambiguity counted across kinds) ─
#
# The prior kind-scoped ambiguity count (only same-kind span figures were counted) left a
# hole: a mixed-kind span ("Revenue was 120 crore and EBITDA margin was 25%") holds two
# figures, each the sole member of its unit-kind, so each looked unique and fell to the
# lenient whole-span fallback — admitting a CROSS-KIND swap ("EBITDA margin was 120 crore"
# / "Revenue was 25%") because both anchors and both values appear somewhere in the span.
# Ambiguity is now counted across ALL kinds, keeping such a span multi-candidate so the
# strict clause gate binds each figure to its own clause and the swap fails closed. The
# batch-T multi-token label rescue (single genuine metric figure → whole-span) is preserved.


def test_grounding_cross_kind_swap_crore_onto_percent_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch U): a lenient judge YES; the claim's figure (120 crore) DOES appear
    in the span, but bound to REVENUE, not the EBITDA margin. Mixed-kind span "Revenue was
    120 crore and EBITDA margin was 25%"; the claim swaps 120 crore onto the margin label.
    Cross-kind ambiguity now keeps the span multi-candidate, so the strict clause gate
    DROPS it (120 lives in the revenue clause; {ebitda,margin} absent there)."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and EBITDA margin was 25%.")]
    ga = grounding.ground_answer("EBITDA margin was 120 crore. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_cross_kind_swap_percent_onto_crore_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch U): the mirror cross-kind swap. Same mixed-kind span; the claim
    "Revenue was 25%" binds the margin's 25% onto revenue. Multi-candidate span → strict
    clause gate; 25% lives in the EBITDA-margin clause (no "revenue" anchor) → DROPS."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and EBITDA margin was 25%.")]
    ga = grounding.ground_answer("Revenue was 25%. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_cross_kind_correct_attribution_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch U): the CORRECT cross-kind attributions against the same mixed-kind
    span SURVIVE — the strict clause gate binds each figure to its own clause, so a
    faithful claim is kept. Both "EBITDA margin was 25%" and "Revenue was 120 crore" pass."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and EBITDA margin was 25%.")]

    margin = grounding.ground_answer("EBITDA margin was 25%. [chunk-1]", results)
    assert margin.abstained is False
    assert len(margin.claims) == 1
    assert margin.claims[0].verdict == SupportVerdict.supported

    revenue = grounding.ground_answer("Revenue was 120 crore. [chunk-1]", results)
    assert revenue.abstained is False
    assert len(revenue.claims) == 1
    assert revenue.claims[0].verdict == SupportVerdict.supported


def test_grounding_cross_kind_multi_token_label_rescue_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch U guard: the batch-T multi-token-label rescue must still hold after the cross-
    kind fix. Each span holds a SINGLE genuine metric figure (its comma / label-internal
    "and" is not figure-coordination), so the whole-span fallback keeps the faithful claim."""
    _mock_complete(monkeypatch, "YES\n0.95")
    cases = [
        (
            "Property, plant and equipment was 450 crore",
            "Property, plant and equipment was 450 crore as at March 31, 2023.",
        ),
        (
            "Trade and other receivables were 120 crore",
            "Trade and other receivables were 120 crore.",
        ),
        (
            "Research and development expense was 30 crore",
            "Research and development expense was 30 crore.",
        ),
    ]
    for claim, span in cases:
        results = [_result("chunk-1", span)]
        ga = grounding.ground_answer(f"{claim}. [chunk-1]", results)
        assert ga.abstained is False, claim
        assert len(ga.claims) == 1, claim
        assert ga.claims[0].verdict == SupportVerdict.supported, claim


def test_grounding_coordinated_subject_claim_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch U explicit behaviour: the coordinated-subject faithful case FAILS CLOSED.

    The span "Revenue was 120 crore and grew 20%" holds two figures → strict clause gate.
    The 20% figure lives in the "grew 20%" clause, which carries no "revenue" anchor, so the
    coordinated claim "Revenue grew 20%" cannot bind its label to the figure's clause and is
    dropped. This is the deliberate fail-closed choice: preserving it could not be done
    without reopening the cross-kind swap, and omission is acceptable per the contract
    (fabrication is strictly worse than omission)."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and grew 20%.")]
    ga = grounding.ground_answer("Revenue grew 20%. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


# ── Batch V item 1: bare-vs-scaled under-specification (fail-closed) ───────────
#
# The scale-fidelity gate only fires when the CLAIM carries a scale, so a BARE claim
# figure ("Revenue was 100") was admitted against a span that SCALE-QUALIFIES that same
# value ("Revenue was 100 crore"): both carry the bare typed kind, so the typed gate
# matched them. Dropping the scale is under-specified/misleading. The mirror gate now
# fails closed on that case while keeping "120 crore"≡"120 Cr" and a genuinely-bare
# claim-and-span figure surviving, and leaving calc-backed figures unaffected.


def test_grounding_bare_claim_vs_scaled_span_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch V item 1): a lenient judge YES; the claim asserts a BARE '100'
    while the cited span scale-qualifies that value ('Revenue was 100 crore'). Admitting
    it drops the scale (under-specified/misleading), so the bare-vs-scaled gate DROPS."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue was 100 crore in FY23.")]
    ga = grounding.ground_answer("Revenue was 100. [chunk-1]", results)

    assert ga.abstained is True
    assert not ga.claims
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported


def test_grounding_bare_claim_vs_bare_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch V item 1): a genuinely BARE figure in BOTH claim and span
    SURVIVES — the span does not scale-qualify the value, so there is nothing the claim
    leaves under-specified."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "The company operates 100 retail outlets.")]
    ga = grounding.ground_answer("The company operates 100 retail outlets. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_scaled_claim_vs_scaled_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch V item 1): scaled-vs-scaled is untouched — a '120 crore' claim
    against a span that abbreviates '120 Cr' still SURVIVES (crore≡Cr via the scale
    gate). The new bare-vs-scaled gate only bites a BARE claim figure."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Revenue for the year was Rs. 120 Cr (FY23).")]
    ga = grounding.ground_answer("Revenue was 120 crore in FY23. [chunk-1]", results)

    assert ga.abstained is False
    assert len(ga.claims) == 1
    assert ga.claims[0].verdict == SupportVerdict.supported


def test_grounding_bare_calc_backed_figure_vs_scaled_span_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch V item 1): a BARE claim figure whose value is CALC-BACKED is
    exempt from the bare-vs-scaled gate — its provenance is the calc, not the span
    clause. Claim 'The ratio is 100. [calc-0]' with a value-matching calc survives even
    though the span scale-qualifies 100 ('100 crore'): the calc, not the span figure,
    backs it."""
    from decimal import Decimal

    from app.models.numeric import CalcResult, Operation

    _mock_complete(monkeypatch, "NO\n0.9")  # admitted via calc, not the judge
    results = [_result("chunk-1", "Revenue was 100 crore in FY23.")]
    calc = CalcResult(operation=Operation.expression, value=Decimal("100"), expression="x")
    ga = grounding.ground_answer(
        "The coverage count is 100. [chunk-1] [calc-0]",
        results,
        calc_results=[calc],
    )
    assert ga.abstained is False
    assert len(ga.claims) == 1
    calc_cites = [c for c in ga.claims[0].citations if c.source_class == SourceClass.calculation]
    assert calc_cites and calc_cites[0].chunk_id == "calc-0"


# ── Batch V item 3: the whole-span typed-figure membership gate is protected ───
#
# The typed-figure membership loop in ``_numbers_all_accounted`` is a deliberate
# belt-and-braces layer (redundant with the clause gate, which also requires every claim
# figure to be present). These tests PIN the combined behaviour so a future refactor that
# silently deletes the membership loop is caught: a fabricated figure that is neither in
# the span nor calc-backed must be rejected by ``_numbers_all_accounted`` regardless of
# how the clause gate evolves.


def test_grounding_typed_membership_gate_rejects_fabricated_figure() -> None:
    """Batch V item 3: the whole-span typed-figure membership gate rejects a claim figure
    that is neither present in the span nor calc-backed. Called directly on
    ``_numbers_all_accounted`` (no LLM) so the membership contract is pinned independent of
    the higher-level judge/abstention logic."""
    # 999 appears in neither the span nor any referenced calc → rejected.
    assert (
        grounding._numbers_all_accounted(
            "Revenue was 999 crore.",
            span_text="Revenue was 100 crore in FY23.",
            referenced_calcs=[],
        )
        is False
    )
    # The faithful figure (100, same scale) is accepted — the gate is not refusing all
    # figures, only unaccounted ones.
    assert (
        grounding._numbers_all_accounted(
            "Revenue was 100 crore.",
            span_text="Revenue was 100 crore in FY23.",
            referenced_calcs=[],
        )
        is True
    )


def test_grounding_typed_membership_gate_wrong_kind_rejected() -> None:
    """Batch V item 3: the membership gate is unit-kind aware — a '%' claim figure is not
    satisfied by a bare/scaled span figure of the same value. Pinned directly on
    ``_numbers_all_accounted`` so the belt-and-braces kind check stays wired."""
    assert (
        grounding._numbers_all_accounted(
            "Margin was 120%.",
            span_text="EBITDA was 120 crore in FY23.",
            referenced_calcs=[],
        )
        is False
    )


# ── Batch W: qualifier-tolerant label-head attribution (both directions) ────────
#
# The numeric-attribution anchor check was ASYMMETRIC: it required EVERY claim label token to
# appear in the span, so a faithful LLM paraphrase that ADDS subject/hedge/reporting words
# ("It reported revenue of 120 crore", "The Company's revenue was 120 crore") was wrongly
# DROPPED — a false abstention. The fix keys the subset checks on the claim's metric-label
# HEAD (qualifiers/hedges/copula/reporting verbs removed) so extra claim qualifiers are
# tolerated, while the metric-label nouns and the distinguishing net/gross/before/after/tax
# modifiers stay anchors — preserving the metric-swap / wrong-year / positional / cross-kind /
# net-vs-gross / scale teeth. These tests pin BOTH directions so the fix cannot oscillate.


@pytest.mark.parametrize(
    "claim,span",
    [
        # qualifier-added / synonym-verb faithful paraphrases (the core regression)
        ("It reported revenue of 120 crore", "Revenue for the year was 120 crore."),
        ("The Company's revenue was 120 crore", "Revenue was 120 crore."),
        ("Total revenue was 120 crore", "Revenue was 120 crore."),
        ("Consolidated revenue was 120 crore", "Revenue was 120 crore."),
        ("Revenue was approximately 120 crore", "Revenue was 120 crore."),
        ("Revenue stood at 120 crore", "Revenue was 120 crore."),
        ("Revenue reached 120 crore", "Revenue was 120 crore."),
        # count-verb ⇄ noun and colloquial-subject equivalences
        ("The company employs 5,000 people", "The company had 5,000 employees."),
        ("There are 12 subsidiaries", "The company has 12 subsidiaries."),
        # multi-token label (batch T) restated with a qualifier
        (
            "Consolidated property, plant and equipment was 450 crore",
            "Property, plant and equipment was 450 crore as at March 31, 2023.",
        ),
        # abbreviated scale reconciles (crore ≡ Cr) under the qualifier-tolerant head
        ("Total revenue was 120 Cr", "Revenue was 120 crore."),
    ],
)
def test_grounding_batch_w_faithful_qualified_paraphrase_survives(
    monkeypatch: pytest.MonkeyPatch, claim: str, span: str
) -> None:
    """SURVIVES (batch W): a faithful, judge-approved paraphrase that ADDS qualifier /
    reporting / hedge / subject words around a terse verbatim figure must NOT be dropped."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", span)]
    ga = grounding.ground_answer(f"{claim}. [chunk-1]", results)
    assert ga.abstained is False, claim
    assert len(ga.claims) == 1, claim
    assert ga.claims[0].verdict == SupportVerdict.supported, claim


@pytest.mark.parametrize(
    "claim,span",
    [
        # metric-swap same-kind (two same-unit figures → multi-candidate → clause gate)
        ("Profit was 120 crore", "Revenue was 120 crore and profit was 20 crore."),
        # cross-kind swap (crore onto a % margin)
        ("EBITDA margin was 120 crore", "Revenue was 120 crore and EBITDA margin was 25%."),
        # wrong-year: multi-figure
        (
            "Revenue was 120 crore in FY23",
            "Revenue was 120 crore in FY22 and 150 crore in FY23.",
        ),
        # wrong-year: single figure via period membership
        ("Revenue was 120 crore in FY23", "Revenue was 120 crore in FY22."),
        # positional "respectively" list — wrong figure bound to the label
        (
            "Revenue was 20 crore",
            "Revenue and profit before tax were 120 crore and 20 crore respectively.",
        ),
        # count → percentage reframe (unit-kind mismatch)
        ("Attrition was 12%", "Attrition count was 12 in FY23."),
        # crore-vs-lakh scale error (100x)
        (
            "Property, plant and equipment was 120 crore",
            "Property, plant and equipment was 120 lakh.",
        ),
        # bare-vs-scaled under-specification
        ("Revenue was 100", "Revenue was 100 crore in FY23."),
        # net-vs-gross distinction: claim's distinguishing modifier is NOT in the span
        ("Gross profit was 120 crore", "Net profit was 120 crore."),
        # fabricated figure absent from the span
        ("Revenue was 999 crore", "Revenue was 100 crore."),
    ],
)
def test_grounding_batch_w_teeth_still_drop(
    monkeypatch: pytest.MonkeyPatch, claim: str, span: str
) -> None:
    """STILL DROPS (batch W teeth): the qualifier-tolerant head must NOT reopen any of the
    disambiguation teeth — metric-swap, cross-kind swap, wrong-year, positional list,
    count→%, scale, bare-vs-scaled, net-vs-gross, and fabricated figures all fail closed."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", span)]
    ga = grounding.ground_answer(f"{claim}. [chunk-1]", results)
    assert ga.abstained is True, claim
    assert not ga.claims, claim
    assert ga.dropped_claims[0].verdict == SupportVerdict.unsupported, claim


def test_grounding_batch_w_net_gross_distinction_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch W explicit: the net/gross/before-tax/after-tax modifiers stay DISTINGUISHING —
    a faithful "Net profit was 120 crore" against the matching span SURVIVES while the
    mismatched "Gross profit was 120 crore" against the SAME span DROPS."""
    _mock_complete(monkeypatch, "YES\n0.95")
    results = [_result("chunk-1", "Net profit was 120 crore in FY23.")]

    ok = grounding.ground_answer("Net profit was 120 crore in FY23. [chunk-1]", results)
    assert ok.abstained is False
    assert len(ok.claims) == 1
    assert ok.claims[0].verdict == SupportVerdict.supported

    bad = grounding.ground_answer("Gross profit was 120 crore in FY23. [chunk-1]", results)
    assert bad.abstained is True
    assert not bad.claims


def test_grounding_batch_w_correct_cross_kind_attribution_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch W companion: the CORRECT cross-kind attributions still survive with an added
    qualifier — "Total revenue was 120 crore" and "The EBITDA margin was 25%" both bind to
    their own clause of the mixed-kind span."""
    _mock_complete(monkeypatch, "YES\n0.9")
    results = [_result("chunk-1", "Revenue was 120 crore and EBITDA margin was 25%.")]

    rev = grounding.ground_answer("Total revenue was 120 crore. [chunk-1]", results)
    assert rev.abstained is False
    assert len(rev.claims) == 1

    margin = grounding.ground_answer("The EBITDA margin was 25%. [chunk-1]", results)
    assert margin.abstained is False
    assert len(margin.claims) == 1
