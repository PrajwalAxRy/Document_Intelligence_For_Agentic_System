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


# ── Support-response parsing edge cases ───────────────────────────────────────


def test_grounding_support_response_yes_without_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_complete(monkeypatch, "YES")  # no confidence line
    supported, conf = grounding.support_check("claim", "evidence")
    assert supported is True
    assert conf == grounding.MIN_MEAN_CONFIDENCE


def test_grounding_support_response_garbage_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_complete(monkeypatch, "maybe, hard to say")
    supported, conf = grounding.support_check("claim", "evidence")
    assert supported is False
    assert conf == 0.0
