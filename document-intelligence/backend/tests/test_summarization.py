"""Tests for Milestone 4.3 — Part A summarization service.

Run with ``pytest -k summarization``. Hermetic: no API keys, no infra. The LLM
composition call is monkeypatched so it emits a fixed JSON payload; the
faithfulness/provenance/coverage checks are pure and need no mocking. We assert
on structure, citations, coverage, and drill-back — never on nondeterministic
prose.

Coverage (maps to the milestone DoD):
- an exec summary is assembled from a hand-built store with every substantive
  claim cited (coverage == 1.0 on a clean fixture);
- a claim not supported by any underlying summary is dropped (faithfulness);
- an uncited (no page/section) claim is dropped;
- the citation-coverage metric reflects a dropped claim;
- drill-back: section ``source_node_ids`` resolve to real nodes in the fixture.
"""

from __future__ import annotations

import json
import re

import pytest
from app.models.summaries import (
    CitedClaim,
    HierarchicalSummaryStore,
    Summary,
    SummaryLevel,
)
from app.reasoning import summarizer

# ── Fixture: a small but complete hierarchical summary store ───────────────────

# Node ids used across the fixture (these are the tree nodes drill-back resolves to).
_CH1_NODE = "node-ch1"
_CH1_SEC1 = "node-ch1-sec1"
_CH2_NODE = "node-ch2"
_DOC_NODE = "node-root"


def _store() -> HierarchicalSummaryStore:
    section = Summary(
        summary_id="sec-1",
        doc_version="v1",
        level=SummaryLevel.section,
        node_id=_CH1_SEC1,
        title="Objects of the Issue",
        text="The company will use IPO proceeds to repay debt and fund capex.",
        cited_claims=[
            CitedClaim(
                text="The company will use IPO proceeds to repay debt.",
                page=12,
                section="Objects of the Issue",
            ),
        ],
        source_node_ids=[_CH1_SEC1],
    )
    chapter1 = Summary(
        summary_id="chap-1",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id=_CH1_NODE,
        title="Issue Details",
        text="Covers the objects of the issue and the price band.",
        cited_claims=[
            CitedClaim(
                text="The company will use IPO proceeds to repay debt.",
                page=12,
                section="Objects of the Issue",
            ),
            CitedClaim(
                text="The price band is set at 500 to 520 rupees per share.",
                page=8,
                section="Issue Details",
            ),
        ],
        source_node_ids=[_CH1_NODE, _CH1_SEC1],
        child_summary_ids=["sec-1"],
    )
    chapter2 = Summary(
        summary_id="chap-2",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id=_CH2_NODE,
        title="Financial Information",
        text="Summarises revenue and profitability.",
        cited_claims=[
            CitedClaim(
                text="Total revenue was 100 crore in FY23.",
                page=42,
                section="Financial Information",
            ),
        ],
        source_node_ids=[_CH2_NODE],
    )
    doc = Summary(
        summary_id="doc-1",
        doc_version="v1",
        level=SummaryLevel.document,
        node_id=_DOC_NODE,
        title="rhp.pdf",
        text="An IPO prospectus covering issue details and financials.",
        cited_claims=[],
        source_node_ids=[_DOC_NODE],
        child_summary_ids=["chap-1", "chap-2"],
    )
    store = HierarchicalSummaryStore(doc_version="v1")
    for s in (section, chapter1, chapter2, doc):
        store.summaries[s.node_id] = s
    return store


def _mock_compose(monkeypatch: pytest.MonkeyPatch, payload: dict[str, object]) -> None:
    """Force the LLM composition to return a fixed JSON payload."""

    def fake(*_args: object, **_kwargs: object) -> str:
        return json.dumps(payload)

    monkeypatch.setattr(summarizer, "complete", fake)


# ── Entailment backstop mock (batch Q, finding 1) ─────────────────────────────
#
# ``_supported_by_pool`` now calls ``grounding.support_check`` (an LLM entailment
# judge) on the deterministic prefilter's survivors, so the exec-summary assembly
# issues LLM entailment calls. Tests must keep this hermetic: we monkeypatch
# ``summarizer.support_check`` with a DETERMINISTIC stub that models a real judge
# well enough to (a) accept a faithful near-verbatim reuse and (b) reject a
# polarity/antonym flip. The stub is a pure function of the two texts — no network,
# no keys, fully repeatable.

# Negation cues and antonym pairs the stub uses to detect a polarity inversion
# between the composed claim and its candidate source. If one side asserts a cue /
# one member of a pair and the other side asserts its opposite, the stub returns
# NOT supported — the fabrication class the deterministic prefilter is blind to.
_NEGATION_CUES = {"not", "no", "never", "without", "cannot"}
_ANTONYM_PAIRS = [
    {"increase", "decrease"},
    {"increased", "decreased"},
    {"rise", "fall"},
    {"profitable", "unprofitable"},
    {"gain", "loss"},
    {"above", "below"},
    {"more", "less"},
    {"higher", "lower"},
]


def _deterministic_entailment(claim_text: str, evidence: str) -> tuple[bool, float]:
    """A hermetic stand-in for ``grounding.support_check``.

    Supported iff the two texts do NOT disagree on polarity: neither side carries a
    negation cue the other lacks, and neither asserts an antonym of the other. This
    is enough to keep faithful reuses SURVIVING while a negation/antonym flip DROPS,
    without any LLM call.
    """
    claim_words = set(re.findall(r"[a-z]+", claim_text.lower()))
    ev_words = set(re.findall(r"[a-z]+", evidence.lower()))
    # Negation asymmetry: a "not"/"no" present on exactly one side flips meaning.
    if (claim_words & _NEGATION_CUES) != (ev_words & _NEGATION_CUES):
        return False, 0.0
    # Antonym opposition: one side has one member of a pair, the other the opposite.
    for pair in _ANTONYM_PAIRS:
        a, b = tuple(pair)
        if (a in claim_words and b in ev_words) or (b in claim_words and a in ev_words):
            return False, 0.0
    return True, 0.9


@pytest.fixture(autouse=True)
def _mock_entailment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every summarization test hermetic by stubbing the entailment backstop.

    Applied autouse so no test accidentally reaches the real (keyed) LLM. Individual
    tests can still override it (e.g. to force a NO) via ``monkeypatch.setattr``.
    """
    monkeypatch.setattr(summarizer, "support_check", _deterministic_entailment)


# ── Clean fixture: every substantive claim cited → coverage == 1.0 ────────────


def test_summarization_clean_fixture_full_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "overview": "The prospectus covers issue details and financials.",
        "sections": [
            {
                "title": "Issue Details",
                "text": "Objects of the issue and price band.",
                "cited_claims": [
                    {
                        "text": "The company will use IPO proceeds to repay debt.",
                        "page": 12,
                        "section": "Objects of the Issue",
                    },
                    {
                        "text": "The price band is set at 500 to 520 rupees per share.",
                        "page": 8,
                        "section": "Issue Details",
                    },
                ],
            },
            {
                "title": "Financial Information",
                "text": "Revenue and profitability.",
                "cited_claims": [
                    {
                        "text": "Total revenue was 100 crore in FY23.",
                        "page": 42,
                        "section": "Financial Information",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())

    assert exec_summary.doc_version == "v1"
    assert len(exec_summary.sections) == 2
    assert exec_summary.text  # overview prose is carried
    # Every substantive claim is cited.
    assert exec_summary.cited_claims
    assert all(
        (c.page is not None) or (c.section and c.section.strip()) for c in exec_summary.cited_claims
    )
    assert exec_summary.citation_coverage == pytest.approx(1.0)
    assert not exec_summary.dropped_claims


# ── Faithfulness: a claim not supported by any underlying summary is dropped ──


def test_summarization_unsupported_claim_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Revenue.",
                "cited_claims": [
                    {
                        "text": "Total revenue was 100 crore in FY23.",
                        "page": 42,
                        "section": "Financial Information",
                    },
                    # Fabricated: nothing in the store supports a dividend claim.
                    {
                        "text": "The company declared a 40 percent dividend in FY23.",
                        "page": 99,
                        "section": "Dividends",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())

    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Total revenue was 100 crore in FY23." in kept
    assert "The company declared a 40 percent dividend in FY23." in dropped
    # The fabricated claim never survives into the exec summary.
    assert "dividend" not in " ".join(kept)


# ── Numeric fidelity: a changed figure is dropped despite high lexical overlap ─


def test_summarization_altered_number_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A composed claim that keeps the source wording but ALTERS the figure
    ("Revenue was 920 crore" vs the source "…100 crore in FY23") must be dropped
    on numeric fidelity, even though lexical token overlap is high."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Revenue.",
                "cited_claims": [
                    # Same shape as the source claim, but the number is wrong.
                    {
                        "text": "Total revenue was 920 crore in FY23.",
                        "page": 42,
                        "section": "Financial Information",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())

    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Total revenue was 920 crore in FY23." not in kept
    assert "Total revenue was 920 crore in FY23." in dropped
    # No survivors → coverage is vacuously 1.0 but nothing fabricated survived.
    assert not kept


def test_summarization_correct_number_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion: the faithfully-copied figure ("100 crore") still survives — the
    numeric gate is not refusing all numbers, only altered ones."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Revenue.",
                "cited_claims": [
                    {
                        "text": "Total revenue was 100 crore in FY23.",
                        "page": 42,
                        "section": "Financial Information",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())
    assert "Total revenue was 100 crore in FY23." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


# ── Metric-swap fabrication: number + wrong label is dropped ──────────────────


def _metric_swap_store() -> HierarchicalSummaryStore:
    """A store whose one chapter carries BOTH a revenue and a profit figure, so a
    subset numeric test would wrongly pass a profit⇄revenue swap."""
    chapter = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Revenue and profit for FY23.",
        cited_claims=[
            CitedClaim(text="Revenue was 120 crore in FY23.", page=42, section="Financials"),
            CitedClaim(text="Profit was 20 crore in FY23.", page=42, section="Financials"),
        ],
        source_node_ids=["node-fin"],
    )
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries[chapter.node_id] = chapter
    return store


def test_summarization_metric_swap_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A composed claim 'Profit was 120 crore' must be DROPPED: the figure 120
    belongs to revenue, not profit. This fixture uses TWO SEPARATE atomic source
    claims (revenue / profit), which the old whole-claim anchor guard already
    handled; the harder combined-single-claim variant that defeats it lives in
    :func:`test_summarization_combined_source_metric_swap_dropped`. A subset test
    ({120} ⊆ {120,20}) would wrongly pass it; the clause-level co-occurrence
    requirement (the number must co-occur with its label in ONE clause of ONE
    source claim) closes the hole."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {
                        "text": "Profit was 120 crore in FY23.",  # swapped: 120 is revenue
                        "page": 42,
                        "section": "Financials",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_metric_swap_store())

    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Profit was 120 crore in FY23." not in kept
    assert "Profit was 120 crore in FY23." in dropped


def test_summarization_genuine_claim_survives_amid_metric_swap_risk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion: a genuinely-supported claim ('Profit was 20 crore') survives
    against the same number-rich pool — the anchor gate is not refusing everything."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Profit was 20 crore in FY23.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_metric_swap_store())
    assert "Profit was 20 crore in FY23." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


# ── Combined-single-claim metric swap (batch-H fix): whole-claim membership hole ─


def _combined_metric_store() -> HierarchicalSummaryStore:
    """A store whose one chapter carries a SINGLE claim bundling TWO metrics that
    share a unit. Whole-claim set membership (the pre-batch-H guard) would pass a
    profit⇄revenue swap because both '120' and 'profit' appear *somewhere* in the
    one claim; only clause-level co-occurrence closes the hole."""
    chapter = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Revenue and profit for FY23.",
        cited_claims=[
            CitedClaim(
                text="Revenue was 120 crore and profit was 20 crore in FY23.",
                page=42,
                section="Financials",
            ),
        ],
        source_node_ids=["node-fin"],
    )
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries[chapter.node_id] = chapter
    return store


def test_summarization_combined_source_metric_swap_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (finding 1): source is ONE claim 'Revenue was 120 crore and profit
    was 20 crore in FY23.'; composed 'Profit was 120 crore.' must be DROPPED — 120
    is really revenue. Whole-claim membership ({120,20} ⊇ {120}, {profit} ⊆ anchors)
    would KEEP it; clause-level co-occurrence (120 lives in the revenue clause, not
    the profit clause) drops it."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Profit was 120 crore.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_combined_metric_store())
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Profit was 120 crore." not in kept
    assert "Profit was 120 crore." in dropped


def test_summarization_combined_source_wrong_year_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (finding 1): source 'Revenue was 120 crore in FY22 and 150 crore in
    FY23.'; composed 'Revenue was 120 crore in FY23.' must be DROPPED — 120 is the
    FY22 figure. Same-clause co-occurrence WITH the named period blocks the
    wrong-year attribution (120 co-occurs with FY22, not FY23)."""
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-fin"] = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Revenue by year.",
        cited_claims=[
            CitedClaim(
                text="Revenue was 120 crore in FY22 and 150 crore in FY23.",
                page=42,
                section="Financials",
            ),
        ],
        source_node_ids=["node-fin"],
    )
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {
                        "text": "Revenue was 120 crore in FY23.",  # 120 is really FY22
                        "page": 42,
                        "section": "Financials",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Revenue was 120 crore in FY23." not in kept
    assert "Revenue was 120 crore in FY23." in dropped


def test_summarization_combined_source_genuine_claim_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (finding 1): from the SAME combined single-claim source 'Revenue
    was 120 crore and profit was 20 crore in FY23.', a genuinely-supported composed
    claim 'Revenue was 120 crore in FY23.' SURVIVES — the number, its label, and the
    period all co-occur in the revenue clause. The clause gate is not refusing
    everything, only mis-attributions."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {
                        "text": "Revenue was 120 crore in FY23.",
                        "page": 42,
                        "section": "Financials",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_combined_metric_store())
    assert "Revenue was 120 crore in FY23." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


# ── Batch S: coordinated positional-list attribution ("A and B … X and Y respectively") ─


def _positional_list_store(source_text: str) -> HierarchicalSummaryStore:
    """A store whose one chapter carries a SINGLE coordinated-list source claim."""
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-fin"] = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Financials.",
        cited_claims=[CitedClaim(text=source_text, page=42, section="Financials")],
        source_node_ids=["node-fin"],
    )
    return store


def _one_claim_payload(text: str) -> dict[str, object]:
    return {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [{"text": text, "page": 42, "section": "Financials"}],
            },
        ],
    }


def test_summarization_respectively_list_wrong_figure_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch S): source is ONE coordinated positional list 'Revenue and profit
    before tax were 120 crore and 20 crore respectively.' (Revenue=120, PBT=20). The
    naive clause split mis-bound 'profit before tax' to 120; positional alignment binds
    it to 20, so the composed 'Profit before tax was 120 crore.' is DROPPED."""
    store = _positional_list_store(
        "Revenue and profit before tax were 120 crore and 20 crore respectively."
    )
    _mock_compose(monkeypatch, _one_claim_payload("Profit before tax was 120 crore."))

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Profit before tax was 120 crore." not in kept
    assert "Profit before tax was 120 crore." in dropped


def test_summarization_respectively_list_correct_positional_figure_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch S): from the SAME list source, the positionally-correct composed
    claim 'Profit before tax was 20 crore.' SURVIVES — positional alignment binds 20 to
    profit-before-tax."""
    store = _positional_list_store(
        "Revenue and profit before tax were 120 crore and 20 crore respectively."
    )
    _mock_compose(monkeypatch, _one_claim_payload("Profit before tax was 20 crore."))

    exec_summary = summarizer.build_executive_summary(store)
    assert "Profit before tax was 20 crore." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


def test_summarization_stood_at_list_wrong_figure_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch S): the comma 'stood at' list variant 'EBITDA and PAT stood at 500
    crore, 300 crore.' (EBITDA=500, PAT=300). Composed 'PAT was 500 crore.' DROPS."""
    store = _positional_list_store("EBITDA and PAT stood at 500 crore, 300 crore.")
    _mock_compose(monkeypatch, _one_claim_payload("PAT was 500 crore."))

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "PAT was 500 crore." not in kept
    assert "PAT was 500 crore." in dropped


def test_summarization_stood_at_list_correct_positional_figure_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch S): the positionally-correct 'PAT was 300 crore.' SURVIVES against
    'EBITDA and PAT stood at 500 crore, 300 crore.'"""
    store = _positional_list_store("EBITDA and PAT stood at 500 crore, 300 crore.")
    _mock_compose(monkeypatch, _one_claim_payload("PAT was 300 crore."))

    exec_summary = summarizer.build_executive_summary(store)
    assert "PAT was 300 crore." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


def test_summarization_positional_list_shared_helper_directly() -> None:
    """Direct (batch S): the SHARED clause helper aligns a coordinated list positionally
    and fails closed on a mis-attribution, while the distributed pairing is untouched.

    Asserts the one shared :func:`app.reasoning.numeric_text.numbers_co_occur_in_a_clause`
    so grounding and the summarizer cannot diverge."""
    from app.reasoning.numeric_text import numbers_co_occur_in_a_clause as f

    ev = "Revenue and profit before tax were 120 crore and 20 crore respectively"
    assert f("Profit before tax was 120 crore", ev) is False  # wrong figure → drop
    assert f("Profit before tax was 20 crore", ev) is True  # positional-correct
    assert f("Revenue was 120 crore", ev) is True

    ev2 = "EBITDA and PAT stood at 500 crore, 300 crore"
    assert f("PAT was 500 crore", ev2) is False
    assert f("PAT was 300 crore", ev2) is True

    # Regression: distributed pairing is NOT a positional list — faithful survives,
    # same-clause swap still drops; single-label multi-period still period-disciplined.
    dist = "Revenue was 120 crore and profit was 20 crore"
    assert f("Revenue was 120 crore", dist) is True
    assert f("Profit was 120 crore", dist) is False
    assert (
        f("Revenue was 120 crore in FY23", "Revenue was 120 crore in FY22 and 150 crore in FY23")
        is False
    )
    assert (
        f("Revenue was 120 crore in FY23", "Revenue was 120 crore in FY23 and 100 crore in FY22")
        is True
    )


# ── Batch T: multi-token labels (comma / label-internal "and") via the shared helper ─


def test_summarization_multi_token_label_shared_helper_directly() -> None:
    """Direct (batch T): the SHARED clause helper must not false-drop a faithful claim
    whose metric LABEL contains a comma or a label-internal "and", while keeping the
    disambiguation teeth. Asserted on the ONE shared
    :func:`app.reasoning.numeric_text.numbers_co_occur_in_a_clause` so grounding and the
    summarizer cannot diverge."""
    from app.reasoning.numeric_text import numbers_co_occur_in_a_clause as f

    # SURVIVES — the comma-label regression, incl. a trailing date on the span.
    assert (
        f(
            "Property, plant and equipment was 450 crore",
            "Property, plant and equipment was 450 crore as at March 31, 2023",
        )
        is True
    )
    # SURVIVES — label-internal "and" line items (single metric).
    assert (
        f(
            "Trade and other receivables were 120 crore",
            "Trade and other receivables were 120 crore",
        )
        is True
    )
    assert (
        f(
            "Research and development expense was 30 crore",
            "Research and development expense was 30 crore",
        )
        is True
    )
    assert f("Furniture and fixtures were 12 crore", "Furniture and fixtures were 12 crore") is True

    # STILL DROPS — teeth preserved (spans hold two same-kind figures → strict gate).
    assert f("Profit was 120 crore", "Revenue was 120 crore and profit was 20 crore") is False
    assert (
        f("Revenue was 120 crore in FY23", "Revenue was 120 crore in FY22 and 150 crore in FY23")
        is False
    )
    assert (
        f(
            "Profit before tax was 120 crore",
            "Revenue and profit before tax were 120 crore and 20 crore respectively",
        )
        is False
    )
    # STILL DROPS — period membership on a single-figure span (wrong year).
    assert f("Revenue was 120 crore in FY23", "Revenue was 120 crore in FY22") is False


def test_summarization_cross_kind_swap_shared_helper_directly() -> None:
    """Direct (batch U): a CROSS-KIND metric swap must fail closed on the SHARED helper.

    A mixed-kind span ("Revenue was 120 crore and EBITDA margin was 25%") holds two
    figures, each the sole member of its unit-kind (one bare, one %). The prior kind-
    partitioned ambiguity count called each unique and fell to the lenient whole-span
    fallback, admitting the swap. Ambiguity is now counted across ALL kinds, so the span
    stays multi-candidate and the strict clause gate binds each figure to its own clause.

    Asserted on the ONE shared
    :func:`app.reasoning.numeric_text.numbers_co_occur_in_a_clause` so grounding and the
    summarizer cannot diverge."""
    from app.reasoning.numeric_text import numbers_co_occur_in_a_clause as f

    mixed = "Revenue was 120 crore and EBITDA margin was 25%"
    # DROPS — cross-kind swaps: 120 belongs to Revenue, 25% to EBITDA margin.
    assert f("EBITDA margin was 120 crore", mixed) is False
    assert f("Revenue was 25%", mixed) is False
    # SURVIVES — the CORRECT cross-kind attributions.
    assert f("EBITDA margin was 25%", mixed) is True
    assert f("Revenue was 120 crore", mixed) is True

    # Batch-T multi-token label rescue preserved (single genuine metric figure → whole-span).
    assert (
        f(
            "Property, plant and equipment was 450 crore",
            "Property, plant and equipment was 450 crore as at March 31, 2023",
        )
        is True
    )
    assert (
        f(
            "Trade and other receivables were 120 crore",
            "Trade and other receivables were 120 crore",
        )
        is True
    )
    assert (
        f(
            "Research and development expense was 30 crore",
            "Research and development expense was 30 crore",
        )
        is True
    )

    # Coordinated-subject case: chosen behaviour is FAIL-CLOSED (drop). The span
    # "Revenue was 120 crore and grew 20%" holds two figures → strict clause gate; the
    # figure 20% lives in the "grew 20%" clause which carries no "revenue" anchor, so the
    # coordinated claim "Revenue grew 20%" cannot bind its label to the figure's clause and
    # is dropped. Omission is acceptable per the contract (fabrication is strictly worse).
    assert f("Revenue grew 20%", "Revenue was 120 crore and grew 20%") is False


def test_summarization_multi_token_label_survives_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch T end-to-end: a composed summary claim reusing a source's comma-label line
    item ("Property, plant and equipment was 450 crore …") is pool-SUPPORTED and survives
    the summarizer's numeric gate rather than being false-dropped."""
    source_text = "Property, plant and equipment was 450 crore as at March 31, 2023."
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-fin"] = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Assets.",
        cited_claims=[CitedClaim(text=source_text, page=42, section="Financials")],
        source_node_ids=["node-fin"],
    )
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {
                        "text": "Property, plant and equipment was 450 crore.",
                        "page": 42,
                        "section": "Financials",
                    }
                ],
            }
        ],
    }
    _mock_compose(monkeypatch, payload)
    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Property, plant and equipment was 450 crore." in kept
    assert "Property, plant and equipment was 450 crore." not in dropped


def test_summarization_fiscal_year_digits_not_a_free_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MINOR (finding 3): a fabricated bare '23' must NOT get a free pass just
    because the source claim mentions 'FY23'. The '23' of FY23 is a period token,
    not an asserted figure, so 'Revenue was 23 crore in FY23.' has no clause where
    the figure 23 co-occurs with its label and is DROPPED."""
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-fin"] = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Revenue.",
        cited_claims=[
            CitedClaim(text="Revenue was 120 crore in FY23.", page=42, section="Financials"),
        ],
        source_node_ids=["node-fin"],
    )
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {
                        "text": "Revenue was 23 crore in FY23.",  # 23 is the FY, not a figure
                        "page": 42,
                        "section": "Financials",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Revenue was 23 crore in FY23." not in kept
    assert "Revenue was 23 crore in FY23." in dropped


def test_summarization_numeric_tokens_ignore_fiscal_year() -> None:
    """Direct (finding 3): FY tokens do not contribute digits to the literal set."""
    from decimal import Decimal

    assert summarizer._numeric_tokens("Revenue was 120 crore in FY23.") == {Decimal("120")}
    assert summarizer._numeric_tokens("Growth in FY2023 versus FY22.") == set()


# ── Numeric normalization: 120 == 120.0 (Decimal, not string) ─────────────────


def test_summarization_numeric_normalization_decimal_equal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A faithful claim whose figure is formatted as '120.0' must survive against a
    source '120' — Decimal comparison treats them equal (finding 4). The old
    string comparison ('120' != '120.0') would have wrongly dropped it."""
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-fin"] = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Revenue.",
        cited_claims=[
            CitedClaim(text="Revenue was 120 crore in FY23.", page=42, section="Financials"),
        ],
        source_node_ids=["node-fin"],
    )
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Revenue.",
                "cited_claims": [
                    {
                        "text": "Revenue was 120.0 crore in FY23.",  # 120.0 == 120
                        "page": 42,
                        "section": "Financials",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert "Revenue was 120.0 crore in FY23." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


# ── Finding 1 (regression): grouped/decimal figures must not be shredded ──────


def _grouped_figure_store(source_text: str) -> HierarchicalSummaryStore:
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-fin"] = Summary(
        summary_id="chap-fin",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-fin",
        title="Financial Information",
        text="Financials.",
        cited_claims=[CitedClaim(text=source_text, page=42, section="Financials")],
        source_node_ids=["node-fin"],
    )
    return store


@pytest.mark.parametrize(
    ("source_text", "composed_text"),
    [
        # Western thousands grouping: "1,200" must not split into "1" and "200".
        ("Total offer size was 1,200 crore.", "Total offer size was 1200 crore."),
        # Decimal: "12.5" must not split into "12" and "5".
        ("Margin was 12.5 percent.", "Margin was 12.5 percent."),
        # Indian grouping: "1,20,000" must not split into "1"/"20"/"000".
        ("Issued 1,20,000 equity shares.", "Issued 120000 equity shares."),
    ],
)
def test_summarization_grouped_or_decimal_faithful_claim_survives(
    monkeypatch: pytest.MonkeyPatch, source_text: str, composed_text: str
) -> None:
    """CRITICAL regression (finding 1): a FAITHFUL claim whose figure uses thousands
    grouping or a decimal point must SURVIVE. The old clause splitter split on the
    ``.``/``,`` inside the number, so no clause contained the whole figure and the
    faithful claim was wrongly dropped. Decimal-normalised comparison also treats the
    grouped source and the ungrouped composed value as equal."""
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": composed_text, "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_grouped_figure_store(source_text))
    assert composed_text in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


def test_summarization_metric_swap_on_grouped_figure_still_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (finding 1): the fix must NOT weaken the metric-swap gate. Source is
    ONE claim bundling two metrics that share a GROUPED figure; a swap onto the same
    decimal/grouped figure must still DROP. Source: 'Revenue was 1,200 crore and
    profit was 200 crore.'; composed 'Profit was 1,200 crore.' — 1,200 belongs to
    revenue, not profit, so it is dropped even though the number is faithfully
    formatted."""
    store = _grouped_figure_store("Revenue was 1,200 crore and profit was 200 crore.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Profit was 1,200 crore.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Profit was 1,200 crore." not in kept
    assert "Profit was 1,200 crore." in dropped


# ── Finding 2 (batch O): abbreviated-vs-spelled scale words must not drop figures ──


def test_summarization_spelled_scale_matches_abbreviated_source_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch O finding 2: the anchor-token gate USED to require the spelled scale word
    'crore' as an anchor, so a composed 'Revenue was 120 crore' was wrongly DROPPED
    against a source 'Revenue was 120 Cr' (source abbreviates; composer spells out).
    Excluding scale words from the anchor set (reconciled by units.parse_scale, crore≡Cr)
    lets the faithful figure SURVIVE."""
    store = _grouped_figure_store("Revenue was 120 Cr in FY23.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Revenue was 120 crore in FY23.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert "Revenue was 120 crore in FY23." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


def test_summarization_metric_swap_survives_scale_relaxation_still_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (finding 2): relaxing SCALE words must not weaken the metric-swap gate.
    Source bundles two metrics sharing a figure ('Revenue was 120 Cr and profit was 20
    Cr'); a swap ('Profit was 120 crore') still DROPS because the metric LABEL anchor
    ('profit') does not co-occur with 120 in the revenue clause."""
    store = _grouped_figure_store("Revenue was 120 Cr and profit was 20 Cr.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Profit was 120 crore.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Profit was 120 crore." not in kept
    assert "Profit was 120 crore." in dropped


def test_summarization_clause_split_preserves_grouped_and_decimal() -> None:
    """Direct (finding 1): the clause splitter no longer breaks on a ``.``/``,`` that
    sits between digits, while genuine sentence/coordination boundaries still split.

    The clause splitter now lives in the SHARED :mod:`app.reasoning.numeric_text`
    module (batch R) so the summarizer and the chat grounding numeric gate use ONE
    implementation; this asserts that shared helper directly."""
    from app.reasoning.numeric_text import clauses

    assert clauses("Total offer size was 1,200 crore") == ["Total offer size was 1,200 crore"]
    assert clauses("Margin was 12.5 percent") == ["Margin was 12.5 percent"]
    assert clauses("Issued 1,20,000 equity shares") == ["Issued 1,20,000 equity shares"]
    # Coordination and sentence boundaries still segment.
    assert clauses("Revenue was 120 crore and profit was 20 crore") == [
        "Revenue was 120 crore",
        "profit was 20 crore",
    ]
    # Abbreviation dots (Rs.) are not clause boundaries (batch R): a metric label stays
    # attached to its abbreviated-currency figure.
    assert clauses("Revenue was Rs. 120 Cr") == ["Revenue was Rs. 120 Cr"]


def test_summarization_numeric_tokens_are_decimals() -> None:
    """Direct: the summarizer's numeric extraction yields Decimals with Western and
    Indian thousands grouping normalized (120 == 120.0, 1,20,000 == 120000)."""
    from decimal import Decimal

    assert summarizer._numeric_tokens("120.0") == {Decimal("120.0")}
    assert Decimal("120") in summarizer._numeric_tokens("120")
    assert summarizer._numeric_tokens("1,20,000") == {Decimal("120000")}


# ── Provenance: an uncited claim (no page/section) is dropped ─────────────────


def test_summarization_uncited_claim_dropped_and_coverage_reflects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Issue Details",
                "text": "Objects.",
                "cited_claims": [
                    {
                        "text": "The company will use IPO proceeds to repay debt.",
                        "page": 12,
                        "section": "Objects of the Issue",
                    },
                    # Present in the pool by text but stripped of any citation.
                    {
                        "text": "The price band is set at 500 to 520 rupees per share.",
                        "page": None,
                        "section": None,
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())

    # Only the cited claim survives; coverage stays 1.0 because the uncited one
    # was dropped rather than kept-uncited (no ungrounded claim survives).
    assert len(exec_summary.cited_claims) == 1
    assert len(exec_summary.dropped_claims) == 1
    assert exec_summary.dropped_claims[0].page is None
    assert exec_summary.citation_coverage == pytest.approx(1.0)


# ── Coverage is a real fraction of the surviving substantive claims ───────────


def test_summarization_coverage_metric_over_survivors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One cited survivor + one substantive claim whose section is blank -> the
    # blank one is dropped for lacking provenance, so all *survivors* are cited.
    claims = [
        CitedClaim(text="Total revenue was 100 crore in FY23.", page=42, section="F"),
        CitedClaim(text="A long substantive uncited sentence here.", page=None, section=""),
    ]
    assert summarizer.citation_coverage(claims) == pytest.approx(0.5)
    assert summarizer.citation_coverage([claims[0]]) == pytest.approx(1.0)
    # Empty / all-trivial claim sets are vacuously covered.
    assert summarizer.citation_coverage([]) == pytest.approx(1.0)


# ── "Omitted for space" is not counted as a substantive claim ─────────────────


def test_summarization_omission_not_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Issue Details",
                "text": "omitted for space",
                "cited_claims": [
                    {"text": "omitted for space", "page": None, "section": None},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())
    # The omission marker is neither kept nor dropped as a claim.
    assert not exec_summary.cited_claims
    assert not exec_summary.dropped_claims
    assert exec_summary.citation_coverage == pytest.approx(1.0)


# ── Drill-back: section source_node_ids resolve to real nodes in the fixture ──


def test_summarization_drillback_resolves_to_real_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Issue Details",
                "text": "Objects.",
                "cited_claims": [
                    {
                        "text": "The company will use IPO proceeds to repay debt.",
                        "page": 12,
                        "section": "Objects of the Issue",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    store = _store()
    exec_summary = summarizer.build_executive_summary(store)

    section = exec_summary.sections[0]
    assert section.source_summary_id == "chap-1"
    assert section.source_node_ids  # non-empty
    # Every drill-back id resolves to a real node in the underlying store.
    for nid in section.source_node_ids:
        assert nid in store.summaries
    # The exec summary aggregates resolvable source node ids too.
    assert _CH1_NODE in exec_summary.source_node_ids
    for nid in exec_summary.source_node_ids:
        assert nid in store.summaries


# ── Malformed LLM output does not fabricate ───────────────────────────────────


def test_summarization_malformed_llm_output_is_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(*_args: object, **_kwargs: object) -> str:
        return "not json at all"

    monkeypatch.setattr(summarizer, "complete", fake)

    exec_summary = summarizer.build_executive_summary(_store())
    assert exec_summary.text == ""
    assert not exec_summary.sections
    assert not exec_summary.cited_claims
    assert exec_summary.citation_coverage == pytest.approx(1.0)  # vacuously


# ── Batch P: unit-aware clause association (count→percentage reframe drops) ────


def test_summarization_count_reframed_as_percentage_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRITICAL (batch P): source states a COUNT ('Attrition count was 12'); a composed
    'Attrition was 12%' reframes the bare 12 as a percentage. With NO judge backstop the
    summarizer's own gate must DROP it — the unit-aware clause association requires the
    figure to match on value AND kind, and the clause has a bare 12, not a 12%."""
    store = _grouped_figure_store("Attrition count was 12 during FY23.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "People.",
                "cited_claims": [
                    {"text": "Attrition was 12%.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Attrition was 12%." not in kept
    assert "Attrition was 12%." in dropped


def test_summarization_faithful_percentage_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (batch P): a faithful percentage — source 'Attrition rate was 12%' →
    composed 'Attrition was 12%' — SURVIVES (value AND kind both %)."""
    store = _grouped_figure_store("Attrition rate was 12% during FY23.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "People.",
                "cited_claims": [
                    {"text": "Attrition was 12%.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert "Attrition was 12%." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


def test_summarization_scale_abbreviation_still_survives_after_batch_p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard (batch P must not re-break batch O): source '120 Cr' → composed
    '120 crore' still SURVIVES (scale words carry the bare kind; crore≡Cr via the scale
    gate)."""
    store = _grouped_figure_store("Revenue was 120 Cr in FY23.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Revenue was 120 crore in FY23.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert "Revenue was 120 crore in FY23." in {c.text for c in exec_summary.cited_claims}
    assert not exec_summary.dropped_claims


def test_summarization_metric_swap_still_dropped_after_batch_p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard (batch P): the metric-swap gate still bites. Source bundles two
    metrics sharing a figure; a swap ('Profit was 120 crore') still DROPS on the label
    anchor, unaffected by the unit-kind change."""
    store = _grouped_figure_store("Revenue was 120 crore and profit was 20 crore in FY23.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {"text": "Profit was 120 crore.", "page": 42, "section": "Financials"},
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Profit was 120 crore." not in kept
    assert "Profit was 120 crore." in dropped


# ── Batch Q, finding 1: polarity/antonym flips are caught by the entailment backstop ─


def _prose_store(source_text: str) -> HierarchicalSummaryStore:
    """A store whose one chapter carries a single non-numeric prose claim, so the
    deterministic prefilter (token overlap) alone would ACCEPT a polarity flip."""
    store = HierarchicalSummaryStore(doc_version="v1")
    store.summaries["node-ov"] = Summary(
        summary_id="chap-ov",
        doc_version="v1",
        level=SummaryLevel.chapter,
        node_id="node-ov",
        title="Overview",
        text="Overview.",
        cited_claims=[CitedClaim(text=source_text, page=5, section="Overview")],
        source_node_ids=["node-ov"],
    )
    return store


def test_summarization_negation_flip_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """CRITICAL (finding 1): source 'The company is profitable and expanding operations
    rapidly'; composed 'The company is NOT profitable and expanding operations rapidly'
    must be DROPPED. The lexical prefilter accepts it (every other token overlaps ≥0.6),
    but the entailment backstop sees the negation asymmetry and rejects it."""
    store = _prose_store("The company is profitable and expanding operations rapidly.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Overview",
                "text": "Overview.",
                "cited_claims": [
                    {
                        "text": "The company is not profitable and expanding operations rapidly.",
                        "page": 5,
                        "section": "Overview",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "The company is not profitable and expanding operations rapidly." not in kept
    assert "The company is not profitable and expanding operations rapidly." in dropped


def test_summarization_antonym_flip_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """CRITICAL (finding 1): source 'Promoter holding will decrease after the offer';
    composed 'Promoter holding will increase after the offer' must be DROPPED — the
    prefilter accepts the near-verbatim reuse, but decrease⇄increase is a polarity
    inversion the entailment backstop rejects."""
    store = _prose_store("Promoter holding will decrease after the offer.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Overview",
                "text": "Overview.",
                "cited_claims": [
                    {
                        "text": "Promoter holding will increase after the offer.",
                        "page": 5,
                        "section": "Overview",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    dropped = {c.text for c in exec_summary.dropped_claims}
    assert "Promoter holding will increase after the offer." not in kept
    assert "Promoter holding will increase after the offer." in dropped


def test_summarization_faithful_reuse_survives_entailment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Companion (finding 1): a faithful near-verbatim reuse — same polarity — SURVIVES
    the entailment backstop. The backstop is not refusing everything, only inversions."""
    store = _prose_store("Promoter holding will decrease after the offer.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Overview",
                "text": "Overview.",
                "cited_claims": [
                    {
                        "text": "Promoter holding will decrease after the offer.",
                        "page": 5,
                        "section": "Overview",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert "Promoter holding will decrease after the offer." in {
        c.text for c in exec_summary.cited_claims
    }
    assert not exec_summary.dropped_claims


def test_summarization_entailment_no_verdict_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail-closed: if the entailment backstop returns NOT supported for a prefilter
    survivor, the claim is DROPPED even though it lexically matches a source. Proves the
    backstop is a hard gate, not advisory."""
    store = _prose_store("The company is profitable and expanding operations rapidly.")

    def _always_no(_claim: str, _evidence: str) -> tuple[bool, float]:
        return False, 0.0

    monkeypatch.setattr(summarizer, "support_check", _always_no)
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Overview",
                "text": "Overview.",
                "cited_claims": [
                    {
                        "text": "The company is profitable and expanding operations rapidly.",
                        "page": 5,
                        "section": "Overview",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert not exec_summary.cited_claims
    assert len(exec_summary.dropped_claims) == 1


def test_summarization_prefilter_gates_entailment_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cheap deterministic prefilter runs FIRST: a claim that matches no source
    lexically must be dropped WITHOUT ever invoking the entailment judge (bounded cost).
    A claim that does match invokes the judge exactly."""
    store = _prose_store("The company is profitable and expanding operations rapidly.")
    calls: list[tuple[str, str]] = []

    def _spy(claim: str, evidence: str) -> tuple[bool, float]:
        calls.append((claim, evidence))
        return True, 0.9

    monkeypatch.setattr(summarizer, "support_check", _spy)
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Overview",
                "text": "Overview.",
                "cited_claims": [
                    # Lexically unrelated to the single source claim → prefilter drops it,
                    # no entailment call.
                    {
                        "text": "The registered office is located in Mumbai Maharashtra.",
                        "page": 5,
                        "section": "Overview",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    assert not exec_summary.cited_claims
    assert len(exec_summary.dropped_claims) == 1
    assert calls == []  # entailment judge never invoked on a non-matching claim


# ── Batch V item 2: the overview is explicitly ungrounded synthesis ───────────
#
# ``ExecutiveSummary.text`` (the overview) is surfaced verbatim from the LLM composition
# WITHOUT passing through the per-claim ``_supported_by_pool`` faithfulness gate that
# ``cited_claims`` must clear. Running per-claim entailment over free-flowing document-
# level prose would over-drop legitimate synthesis, so option (b) is taken: the overview
# is explicitly marked UNGROUNDED (``overview_grounded is False``) so no caller treats it
# as audited. The audited content lives in ``sections`` / ``cited_claims``.


def test_summarization_overview_marked_ungrounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch V item 2: an overview containing a sentence NOT supported by any source
    claim is still surfaced verbatim (it is free-flowing synthesis), but the summary is
    explicitly flagged ``overview_grounded is False`` so no caller mistakes it for
    audited, citation-backed content. The per-section cited_claims remain gated."""
    payload = {
        # An overview asserting a fact NO source claim supports (fabricated peer count).
        "overview": (
            "The prospectus covers issue details and financials, and the company is the "
            "largest of its 47 domestic peers."
        ),
        "sections": [
            {
                "title": "Financial Information",
                "text": "Revenue and profitability.",
                "cited_claims": [
                    {
                        "text": "Total revenue was 100 crore in FY23.",
                        "page": 42,
                        "section": "Financial Information",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(_store())

    # The overview is carried verbatim (free-flowing synthesis is not per-claim gated)…
    assert "47 domestic peers" in exec_summary.text
    # …but is explicitly flagged UNGROUNDED so no caller treats it as audited.
    assert exec_summary.overview_grounded is False
    # The audited, per-claim-gated content still holds: the faithful section claim survives.
    assert "Total revenue was 100 crore in FY23." in {c.text for c in exec_summary.cited_claims}


def test_summarization_overview_grounded_default_is_false() -> None:
    """Direct (batch V item 2): the model default asserts the overview is ungrounded, so a
    summary built without the flag being set is never silently treated as audited."""
    from app.models.summaries import ExecutiveSummary

    assert ExecutiveSummary(doc_version="v1", text="synthesis").overview_grounded is False


# ── Batch W: the shared qualifier-tolerant label-head gate benefits the summarizer ─
#
# ``_numbers_co_occur_in_a_clause`` is the ONE implementation shared with chat grounding.
# The batch-W fix makes the anchor subset check key on the metric-label HEAD (qualifiers /
# hedges / reporting verbs removed) so a faithful composed claim that ADDS such words around
# a terse source figure is not wrongly dropped, while the metric-swap / cross-kind / net-vs-
# gross teeth stay closed. These tests pin BOTH directions through the summarizer's adapter.


def _cited(text: str) -> CitedClaim:
    return CitedClaim(text=text, page=42, section="Financial Information")


@pytest.mark.parametrize(
    "claim,source",
    [
        ("It reported revenue of 120 crore.", "Revenue for the year was 120 crore."),
        ("The Company's revenue was 120 crore.", "Revenue was 120 crore."),
        ("Total revenue was 120 crore.", "Revenue was 120 crore."),
        ("Consolidated revenue was 120 crore.", "Revenue was 120 crore."),
        ("Revenue was approximately 120 crore.", "Revenue was 120 crore."),
        ("Revenue stood at 120 crore.", "Revenue was 120 crore."),
        ("Revenue reached 120 crore.", "Revenue was 120 crore."),
        ("The company employs 5,000 people.", "The company had 5,000 employees."),
        ("There are 12 subsidiaries.", "The company has 12 subsidiaries."),
        (
            "Consolidated property, plant and equipment was 450 crore.",
            "Property, plant and equipment was 450 crore as at March 31, 2023.",
        ),
    ],
)
def test_summarization_batch_w_faithful_paraphrase_co_occurs(claim: str, source: str) -> None:
    """SURVIVES (batch W, summarizer): a faithful qualified restatement co-occurs with its
    label head + figure in a clause of the source, so the shared gate accepts it."""
    assert summarizer._numbers_co_occur_in_a_clause(_cited(claim), _cited(source)) is True, claim


@pytest.mark.parametrize(
    "claim,source",
    [
        ("Profit was 120 crore.", "Revenue was 120 crore and profit was 20 crore."),
        (
            "EBITDA margin was 120 crore.",
            "Revenue was 120 crore and EBITDA margin was 25%.",
        ),
        (
            "Revenue was 120 crore in FY23.",
            "Revenue was 120 crore in FY22 and 150 crore in FY23.",
        ),
        ("Gross profit was 120 crore.", "Net profit was 120 crore."),
    ],
)
def test_summarization_batch_w_teeth_still_drop(claim: str, source: str) -> None:
    """STILL DROPS (batch W teeth, summarizer): metric-swap, cross-kind swap, wrong-year and
    net-vs-gross mis-attributions still fail the shared clause/whole-span gate."""
    assert summarizer._numbers_co_occur_in_a_clause(_cited(claim), _cited(source)) is False, claim


def test_summarization_batch_w_qualified_claim_survives_exec_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end (batch W): a qualifier-added composed claim survives the full exec-summary
    build against a terse source, proving the fix reaches ``build_executive_summary`` and not
    just the helper."""
    store = _grouped_figure_store("Revenue was 120 crore in FY23.")
    payload = {
        "overview": "Overview.",
        "sections": [
            {
                "title": "Financial Information",
                "text": "Financials.",
                "cited_claims": [
                    {
                        "text": "Total revenue was 120 crore in FY23.",
                        "page": 42,
                        "section": "Financials",
                    },
                ],
            },
        ],
    }
    _mock_compose(monkeypatch, payload)

    exec_summary = summarizer.build_executive_summary(store)
    kept = {c.text for c in exec_summary.cited_claims}
    assert "Total revenue was 120 crore in FY23." in kept
