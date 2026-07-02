"""Regression-gate logic for the hermetic retrieval eval (Milestone 6.3).

This module is the single source of truth for how a retrieval :class:`EvalReport`
is judged against (a) the committed baseline in ``eval/baselines/retrieval_baseline.json``
and (b) the documented per-slice floor thresholds from ``docs/eval_thresholds.md``.

It is deliberately dependency-light and hermetic — it takes an already-computed
:class:`~app.models.eval.EvalReport` (produced by the BM25-only degrade path with
no keys) and returns a structured :class:`GateResult`. Both the ``--gate`` CLI mode
in ``run_eval.py`` and the pytest regression test import from here, so the gate
logic is tested and exercised through exactly one implementation.

What the gate enforces (hermetic PR gate):
  * The harness completed end-to-end (a report exists with all items scored).
  * Per-slice AND overall retrieval metrics (recall@k, precision@k, mrr@k) are
    ``>= baseline - tolerance`` (no silent drift) AND ``>= documented floor``.

What it intentionally does NOT enforce here:
  * Generation faithfulness / citation-generation floors that require a live LLM.
    Those stay in the offline/nightly path (see docs/eval_thresholds.md, "CI note").
    The deterministic citation *coverage* that is available hermetically is still
    reported by the harness; the retrieval gate is the hard PR blocker.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.eval import EvalReport, RetrievalMetrics

_EVAL_DIR = Path(__file__).parent
DEFAULT_BASELINE_PATH = _EVAL_DIR / "baselines" / "retrieval_baseline.json"

# Per-slice documented floor thresholds, mirroring docs/eval_thresholds.md
# (§ "Retrieval"). These are the HARD minimums independent of the baseline: even
# a re-captured baseline may never fall below these without an explicit doc + floor
# change. not_in_doc has no gold spans and is not gated on retrieval.
RETRIEVAL_FLOORS: dict[str, dict[str, float]] = {
    "factual": {"recall_at_k": 0.75, "precision_at_k": 0.15, "mrr_at_k": 0.50},
    "table": {"recall_at_k": 0.70, "precision_at_k": 0.15, "mrr_at_k": 0.45},
    "synthesis": {"recall_at_k": 0.65, "precision_at_k": 0.10, "mrr_at_k": 0.40},
}

# The metrics the gate compares, in display order.
_GATED_METRICS = ("recall_at_k", "precision_at_k", "mrr_at_k")


@dataclass
class MetricCheck:
    """One (slice, metric) comparison outcome."""

    slice_name: str
    metric: str
    actual: float | None
    baseline: float | None
    floor: float | None
    tolerance: float
    passed: bool
    reason: str = ""


@dataclass
class GateResult:
    """Aggregate outcome of the retrieval regression gate."""

    passed: bool
    checks: list[MetricCheck] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[MetricCheck]:
        return [c for c in self.checks if not c.passed]


def load_baseline(path: Path | None = None) -> dict:
    """Load the committed retrieval baseline JSON."""
    p = path or DEFAULT_BASELINE_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def _slice_metrics_from_report(report: EvalReport) -> dict[str, RetrievalMetrics]:
    """Map category name -> RetrievalMetrics for slices that have gold spans."""
    out: dict[str, RetrievalMetrics] = {}
    for s in report.slices:
        out[s.category.value] = s.retrieval
    return out


def _check_metric(
    slice_name: str,
    metric: str,
    actual: float | None,
    baseline: float | None,
    floor: float | None,
    tolerance: float,
) -> MetricCheck:
    # A gated metric that is missing when a baseline/floor expects it is a failure:
    # the harness must produce a comparable number (e.g. it silently returned no
    # results). not_in_doc slices are excluded before we ever get here.
    if actual is None:
        if baseline is None and floor is None:
            return MetricCheck(
                slice_name, metric, actual, baseline, floor, tolerance, True, "not gated"
            )
        return MetricCheck(
            slice_name,
            metric,
            actual,
            baseline,
            floor,
            tolerance,
            False,
            "metric missing from report (expected a value)",
        )

    reasons: list[str] = []
    ok = True
    if baseline is not None and actual < baseline - tolerance:
        ok = False
        reasons.append(f"below baseline {baseline:.3f}-tol({tolerance:.3f})")
    if floor is not None and actual < floor:
        ok = False
        reasons.append(f"below floor {floor:.3f}")
    return MetricCheck(
        slice_name, metric, actual, baseline, floor, tolerance, ok, "; ".join(reasons)
    )


def evaluate_gate(report: EvalReport, baseline: dict | None = None) -> GateResult:
    """Compare a hermetic retrieval report against baseline + documented floors.

    Returns a :class:`GateResult`; ``.passed`` is ``True`` iff every gated
    (slice, metric) is within tolerance of the baseline AND at/above its floor,
    and the harness produced results for all items with no hard errors.
    """
    base = baseline if baseline is not None else load_baseline()
    tolerance: float = float(base.get("tolerance", 0.05))
    base_slices: dict = base.get("slices", {})
    base_overall: dict = base.get("overall", {})

    result = GateResult(passed=True)

    # Harness-completes check: results present, no hard pipeline errors.
    if report.total_items == 0 or not report.results:
        result.passed = False
        result.notes.append("harness produced no results")
    if report.errors > 0:
        result.passed = False
        result.notes.append(f"{report.errors} item(s) errored in the pipeline")

    slice_metrics = _slice_metrics_from_report(report)

    # Per-slice checks (only slices that have gold spans / a floor or baseline entry).
    for slice_name in sorted(set(base_slices) | set(RETRIEVAL_FLOORS)):
        metrics = slice_metrics.get(slice_name)
        base_s = base_slices.get(slice_name, {})
        floors = RETRIEVAL_FLOORS.get(slice_name, {})
        for metric in _GATED_METRICS:
            actual = getattr(metrics, metric) if metrics is not None else None
            check = _check_metric(
                slice_name,
                metric,
                actual,
                base_s.get(metric),
                floors.get(metric),
                tolerance,
            )
            result.checks.append(check)
            if not check.passed:
                result.passed = False

    # Overall checks (baseline only; floors are per-slice by design).
    for metric in _GATED_METRICS:
        actual = getattr(report.retrieval, metric)
        check = _check_metric(
            "OVERALL", metric, actual, base_overall.get(metric), None, tolerance
        )
        result.checks.append(check)
        if not check.passed:
            result.passed = False

    return result


def format_gate_table(result: GateResult) -> str:
    """Render a human-readable pass/fail table for the CLI."""
    lines: list[str] = []
    lines.append(
        f"  {'slice':<12}{'metric':<14}{'actual':>8}{'baseline':>10}"
        f"{'floor':>8}{'status':>8}  reason"
    )
    for c in result.checks:
        actual = f"{c.actual:.3f}" if c.actual is not None else "n/a"
        base = f"{c.baseline:.3f}" if c.baseline is not None else "-"
        floor = f"{c.floor:.3f}" if c.floor is not None else "-"
        status = "PASS" if c.passed else "FAIL"
        lines.append(
            f"  {c.slice_name:<12}{c.metric:<14}{actual:>8}{base:>10}"
            f"{floor:>8}{status:>8}  {c.reason}"
        )
    for note in result.notes:
        lines.append(f"  [note] {note}")
    verdict = "GATE PASSED" if result.passed else "GATE FAILED"
    lines.append(f"  ==> {verdict}")
    return "\n".join(lines)
