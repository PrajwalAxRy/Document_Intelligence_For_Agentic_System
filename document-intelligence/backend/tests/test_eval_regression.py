"""Eval regression gate — Milestone 6.3 (run via ``pytest -k regression``).

This is the pytest half of the CI regression gate. It runs the **hermetic**
retrieval eval (BM25-only degrade path, deterministic scorer, no LLM/keys/Qdrant)
over golden set v0.2 and asserts:

  1. Every gated per-slice + overall retrieval metric is within tolerance of the
     committed baseline (``eval/baselines/retrieval_baseline.json``) AND at/above
     the documented floor thresholds (``docs/eval_thresholds.md``). This is the
     same :func:`gate.evaluate_gate` the ``--gate`` CLI uses, so the two can never
     drift apart.

  2. **Seeded-regression proof**: a deliberately degraded retriever (returns no
     results) drives every gated metric below its floor, so the gate FAILS. The
     test PASSES by asserting the gate correctly bites — proving a quality drop is
     actually caught rather than silently accepted.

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


def _degraded_pipeline(question: str, item: GoldenItem) -> ItemResult:
    """A deliberately broken retriever: retrieves nothing for every item.

    With zero retrieved spans, recall@k / precision@k / mrr@k all collapse to 0
    (or None), which is below every documented floor — exactly the kind of quality
    regression the gate must catch.
    """
    from app.models.eval import RetrievalMetrics

    return ItemResult(
        item_id=item.id,
        category=item.category,
        retrieved_spans=[],
        retrieval=RetrievalMetrics(precision_at_k=0.0, recall_at_k=0.0, mrr_at_k=0.0),
    )


class TestSeededRegressionIsCaught:
    def test_degraded_retriever_fails_gate(self, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """Proof the gate bites: a degraded retriever must FAIL the gate."""
        report = run_eval.run_retrieval_report(golden, rerank=False, pipeline_fn=_degraded_pipeline)
        result = gate_mod.evaluate_gate(report, baseline=baseline)
        assert (
            not result.passed
        ), "Gate did NOT catch a deliberately degraded retriever — the gate is toothless."
        # And specifically the retrieval metrics must be the ones flagged.
        failed_metrics = {c.metric for c in result.failures}
        assert "recall_at_k" in failed_metrics
        assert "mrr_at_k" in failed_metrics

    def test_degraded_metrics_below_floor(self, golden) -> None:  # type: ignore[no-untyped-def]
        """The degraded run's per-slice recall is measurably below the floor."""
        report = run_eval.run_retrieval_report(golden, rerank=False, pipeline_fn=_degraded_pipeline)
        by_cat = {s.category.value: s.retrieval for s in report.slices}
        for slice_name, floors in gate_mod.RETRIEVAL_FLOORS.items():
            metrics = by_cat[slice_name]
            assert (metrics.recall_at_k or 0.0) < floors["recall_at_k"]


# ── The CLI --gate exit code contract is exercised via gate.evaluate_gate ─────


class TestGateExitContract:
    def test_gate_result_maps_to_exit_code(self, hermetic_report, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """Pass -> would exit 0; degraded -> would exit non-zero. This mirrors the
        exit-code logic in run_eval._run_gate without invoking sys.exit."""
        good = gate_mod.evaluate_gate(hermetic_report, baseline=baseline)
        assert good.passed  # -> exit 0

        bad_report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_degraded_pipeline
        )
        bad = gate_mod.evaluate_gate(bad_report, baseline=baseline)
        assert not bad.passed  # -> exit 1
