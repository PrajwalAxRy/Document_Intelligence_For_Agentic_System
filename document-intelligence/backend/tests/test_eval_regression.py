"""Eval regression gate — Milestone 6.3 (run via ``pytest -k regression``).

This is the pytest half of the CI regression gate. It runs the **hermetic**
retrieval eval (BM25-only degrade path, deterministic scorer, no LLM/keys/Qdrant)
over golden set v0.2 and asserts:

  1. Every gated per-slice + overall retrieval metric is within tolerance of the
     committed baseline (``eval/baselines/retrieval_baseline.json``) AND at/above
     the documented floor thresholds (``docs/eval_thresholds.md``). This is the
     same :func:`gate.evaluate_gate` the ``--gate`` CLI uses, so the two can never
     drift apart.

  2. **Seeded-regression proof**: a deliberately degraded retriever that returns
     PLAUSIBLE-BUT-WRONG chunks (nonempty results pointing at the wrong pages /
     content) drives per-slice recall/MRR below their floors, so the gate FAILS.
     The test PASSES by asserting the gate correctly bites — proving a *realistic*
     quality regression (not just empty output) is caught rather than silently
     accepted. An empty-output degrade is also checked as a second, coarser case.

Generation faithfulness / citation-generation floors are NOT enforced here: they
require a live LLM and live in the offline/nightly job (see docs/eval_thresholds.md,
"CI note"). The PR gate enforces retrieval + harness-completes only, so it is fast
and hermetic.

A **session-scoped** fixture builds the BM25 index + chunk_map once and runs the
full report a single time; every assertion reuses that report so the gate is fast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the sibling eval/ package importable (it is a top-level dir, not under backend).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_DIR = _REPO_ROOT / "eval"
for _p in (str(_EVAL_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate as gate_mod  # noqa: E402
import run_eval  # noqa: E402
from app.models.eval import GoldenItem, ItemResult  # noqa: E402

_GOLDEN_PATH = _EVAL_DIR / "golden" / "seed_v0.2.json"


@pytest.fixture(scope="session")
def golden():  # type: ignore[no-untyped-def]
    return run_eval.load_golden_set(_GOLDEN_PATH)


@pytest.fixture(scope="session")
def baseline() -> dict:
    return gate_mod.load_baseline()


@pytest.fixture(scope="session")
def hermetic_report(golden):  # type: ignore[no-untyped-def]
    """Run the hermetic retrieval eval ONCE for the whole session (BM25 index +
    chunk_map built a single time inside the pipeline's lazy init cache)."""
    return run_eval.run_retrieval_report(golden, rerank=False)


# ── Gate passes on the current (baseline) state ──────────────────────────────


class TestRetrievalGatePasses:
    def test_harness_completes_without_errors(self, hermetic_report) -> None:  # type: ignore[no-untyped-def]
        assert hermetic_report.total_items == 36
        assert hermetic_report.errors == 0
        assert hermetic_report.results, "harness produced no per-item results"

    def test_gate_passes_on_baseline(self, hermetic_report, baseline) -> None:  # type: ignore[no-untyped-def]
        result = gate_mod.evaluate_gate(hermetic_report, baseline=baseline)
        assert (
            result.passed
        ), "Retrieval gate failed on the current baseline state:\n" + gate_mod.format_gate_table(
            result
        )

    def test_per_slice_metrics_meet_floors(self, hermetic_report) -> None:  # type: ignore[no-untyped-def]
        """Each gated slice's retrieval metrics are at/above the documented floor."""
        by_cat = {s.category.value: s.retrieval for s in hermetic_report.slices}
        for slice_name, floors in gate_mod.RETRIEVAL_FLOORS.items():
            metrics = by_cat.get(slice_name)
            assert metrics is not None, f"slice '{slice_name}' missing from report"
            for metric, floor in floors.items():
                actual = getattr(metrics, metric)
                assert actual is not None, f"{slice_name}.{metric} is None"
                assert (
                    actual >= floor
                ), f"{slice_name}.{metric}={actual:.3f} below floor {floor:.3f}"


# ── Seeded-regression proof: the gate must BITE on a degraded retriever ──────


def _wrong_content_pipeline(question: str, item: GoldenItem) -> ItemResult:
    """A deliberately regressed retriever that returns PLAUSIBLE-BUT-WRONG chunks.

    This is the realistic regression the gate must catch: the retriever still
    returns a full ranked list of nonempty spans with valid pages/sections — it
    just retrieves the WRONG pages (never the item's gold pages). A gate that only
    checked "did we return anything" or "is page 1 present" would wave this
    through; a real gate must see recall/MRR collapse because the retrieved pages
    miss the gold evidence.

    We build 5 wrong spans per item by taking pages far from every gold page (an
    offset that is guaranteed not to coincide with any gold page in the item),
    mimicking a retriever that confidently surfaces the wrong sections.
    """
    from app.models.eval import RetrievalMetrics, SourceSpan

    gold_pages = {s.page for s in item.source_spans}
    wrong_spans: list[SourceSpan] = []
    page = 1
    while len(wrong_spans) < 5:
        if page not in gold_pages:
            wrong_spans.append(SourceSpan(page=page, section="Wrong Section"))
        page += 1

    hit = len(gold_pages & {s.page for s in wrong_spans})  # == 0 by construction
    recall = hit / len(gold_pages) if gold_pages else None
    return ItemResult(
        item_id=item.id,
        category=item.category,
        retrieved_spans=wrong_spans,
        retrieval=RetrievalMetrics(
            precision_at_k=0.0,
            recall_at_k=recall,
            mrr_at_k=0.0,
        ),
    )


def _empty_pipeline(question: str, item: GoldenItem) -> ItemResult:
    """A coarser degrade: retrieves nothing at all (recall/precision/mrr = 0)."""
    from app.models.eval import RetrievalMetrics

    return ItemResult(
        item_id=item.id,
        category=item.category,
        retrieved_spans=[],
        retrieval=RetrievalMetrics(precision_at_k=0.0, recall_at_k=0.0, mrr_at_k=0.0),
    )


class TestSeededRegressionIsCaught:
    def test_wrong_content_retriever_fails_gate(self, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """Proof the gate bites on a REALISTIC regression: a retriever that returns
        nonempty-but-wrong chunks must FAIL the gate (recall/MRR collapse)."""
        report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_wrong_content_pipeline
        )
        # Sanity: the degraded retriever really did return nonempty results (this
        # is not the trivial empty-output case).
        assert all(r.retrieved_spans for r in report.results if r.category.value != "not_in_doc")
        result = gate_mod.evaluate_gate(report, baseline=baseline)
        assert (
            not result.passed
        ), "Gate did NOT catch a wrong-content retriever — it is green theater."
        failed_metrics = {c.metric for c in result.failures}
        assert "recall_at_k" in failed_metrics
        assert "mrr_at_k" in failed_metrics

    def test_wrong_content_metrics_below_floor(self, golden) -> None:  # type: ignore[no-untyped-def]
        """Each gated slice's recall under the wrong-content retriever is below its floor."""
        report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_wrong_content_pipeline
        )
        by_cat = {s.category.value: s.retrieval for s in report.slices}
        for slice_name, floors in gate_mod.RETRIEVAL_FLOORS.items():
            metrics = by_cat[slice_name]
            assert (metrics.recall_at_k or 0.0) < floors["recall_at_k"]

    def test_empty_retriever_also_fails_gate(self, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """The coarser empty-output degrade must also FAIL the gate."""
        report = run_eval.run_retrieval_report(golden, rerank=False, pipeline_fn=_empty_pipeline)
        result = gate_mod.evaluate_gate(report, baseline=baseline)
        assert not result.passed


# ── The CLI --gate exit code contract is exercised via gate.evaluate_gate ─────


class TestGateExitContract:
    def test_gate_result_maps_to_exit_code(self, hermetic_report, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """Pass -> would exit 0; degraded -> would exit non-zero. This mirrors the
        exit-code logic in run_eval._run_gate without invoking sys.exit."""
        good = gate_mod.evaluate_gate(hermetic_report, baseline=baseline)
        assert good.passed  # -> exit 0

        bad_report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_wrong_content_pipeline
        )
        bad = gate_mod.evaluate_gate(bad_report, baseline=baseline)
        assert not bad.passed  # -> exit 1


# ── Hermetic generation gate (M6.3, option a): recorded outputs + real floors ──


import copy  # noqa: E402
import re  # noqa: E402


class TestGenerationGate:
    def test_generation_gate_passes_on_recorded_reference(self, golden) -> None:  # type: ignore[no-untyped-def]
        """The committed recorded-generation fixture clears every documented floor."""
        result = gate_mod.evaluate_generation_gate(golden)
        assert result.passed, gate_mod.format_gate_table(result)
        # And every gated slice is actually present (no silently-missing slice).
        gated = {c.slice_name for c in result.checks}
        assert {"factual", "table", "synthesis", "not_in_doc"}.issubset(gated)

    def test_generation_gate_bites_on_dropped_citations(self, golden) -> None:  # type: ignore[no-untyped-def]
        """A generation regression that stops citing must FAIL the gate."""
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        for rec in fixture["records"]:
            rec["cited_spans"] = []
        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed
        assert "citation_correctness" in {c.metric for c in result.failures}

    def test_generation_gate_bites_on_corrupted_numbers(self, golden) -> None:  # type: ignore[no-untyped-def]
        """A regression that fabricates/corrupts numbers must FAIL the gate via the
        numeric-fidelity hardening of faithfulness — not just token overlap."""
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        for rec in fixture["records"]:
            if rec.get("predicted_answer"):
                rec["predicted_answer"] = re.sub(r"\d", "9", rec["predicted_answer"])
        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed
        assert "faithfulness" in {c.metric for c in result.failures}
