"""Regression-gate logic for the hermetic retrieval eval (Milestone 6.3).

This module is the single source of truth for how a retrieval :class:`EvalReport`
is judged against (a) the committed baseline in ``eval/baselines/retrieval_baseline.json``
and (b) the documented per-slice floor thresholds from ``docs/eval_thresholds.md``.

It is deliberately dependency-light and hermetic — it takes an already-computed
:class:`~app.models.eval.EvalReport` (produced by the BM25-only degrade path with
no keys) and returns a structured :class:`GateResult`. Both the ``--gate`` CLI mode
in ``run_eval.py`` and the pytest regression test import from here, so the gate
logic is tested and exercised through exactly one implementation.

What the gate enforces (hermetic PR gate — both parts run on every PR):
  * **Retrieval** (:func:`evaluate_gate`): the harness completed end-to-end (a
    report exists with all items scored), and per-slice AND overall retrieval
    metrics (recall@k, precision@k, mrr@k) are ``>= baseline - tolerance`` (no
    silent drift) AND ``>= documented floor`` (:data:`RETRIEVAL_FLOORS`).
  * **Generation** (:func:`evaluate_generation_gate`): a hermetic
    fixture-integrity + numeric-fidelity gate over the committed recorded
    reference outputs (``eval/fixtures/recorded_generation_v0.2.json``). It has
    two signals:
      - a **per-item numeric-fidelity** check (the teeth): every answerable item
        whose gold answer asserts a figure must have that exact figure reproduced
        by the recorded answer, so a SINGLE corrupted financial number fails the
        build — independent of any slice average;
      - the per-slice generation floors (:data:`GENERATION_FLOORS`) as a secondary
        signal. On the committed reference fixture the recorded answer/spans ARE
        the gold answer/spans, so answer_relevance and citation_correctness are
        1.0 by construction — they are fixture-INTEGRITY checks (they only move if
        the committed fixture is hand-edited), NOT live generation-quality
        measures. The faithfulness floor still catches a broadly weakened scorer.
    Live generation-quality measurement requires a live-LLM run (see below), which
    is not built/enforced in CI.

What it intentionally does NOT enforce here:
  * A LIVE-LLM generation eval (the real agent answering end-to-end). That needs
    an Anthropic key, is a pending manual/nightly step, and is NOT yet wired into
    CI (see docs/eval_thresholds.md, "Live-LLM generation eval").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.eval import EvalReport, GoldenSet, RetrievalMetrics

_EVAL_DIR = Path(__file__).parent
DEFAULT_BASELINE_PATH = _EVAL_DIR / "baselines" / "retrieval_baseline.json"
DEFAULT_GENERATION_FIXTURE = _EVAL_DIR / "fixtures" / "recorded_generation_v0.2.json"
DEFAULT_GOLDEN_PATH = _EVAL_DIR / "golden" / "seed_v0.2.json"

# Per-slice documented floor thresholds, mirroring docs/eval_thresholds.md
# (§ "Retrieval"). These are the HARD minimums independent of the baseline: even
# a re-captured baseline may never fall below these without an explicit doc + floor
# change. not_in_doc has no gold spans and is not gated on retrieval.
RETRIEVAL_FLOORS: dict[str, dict[str, float]] = {
    "factual": {"recall_at_k": 0.55, "precision_at_k": 0.10, "mrr_at_k": 0.45},
    "table": {"recall_at_k": 0.70, "precision_at_k": 0.13, "mrr_at_k": 0.55},
    "synthesis": {"recall_at_k": 0.80, "precision_at_k": 0.15, "mrr_at_k": 0.60},
}

# The metrics the gate compares, in display order.
_GATED_METRICS = ("recall_at_k", "precision_at_k", "mrr_at_k")

# Per-slice documented floors for the HERMETIC generation gate (Milestone 6.3),
# mirroring docs/eval_thresholds.md § "Generation gate (hermetic)". These are the
# SECONDARY signal of the generation gate (the primary teeth are the per-item
# numeric-fidelity check, above). They are enforced against RECORDED generation
# outputs scored by the deterministic scorer (no live LLM). faithfulness floors
# are set below the reference (whose synthesis answers legitimately reason beyond
# a single excerpt). NOTE: on the committed reference fixture the recorded
# answer/spans ARE the gold answer/spans, so answer_relevance and
# citation_correctness are 1.0 BY CONSTRUCTION — they are fixture-integrity checks
# (they move only if the committed fixture is hand-edited, e.g. citations dropped),
# NOT live generation-quality measures. not_in_doc is scored on correct abstention
# (all three collapse to 1.0 iff abstained).
GENERATION_FLOORS: dict[str, dict[str, float]] = {
    "factual": {
        "faithfulness": 0.45,
        "answer_relevance": 0.85,
        "citation_correctness": 0.90,
    },
    "table": {
        "faithfulness": 0.50,
        "answer_relevance": 0.85,
        "citation_correctness": 0.90,
    },
    "synthesis": {
        # Floor lowered from 0.20 to 0.15: the real recorded-reference synthesis
        # faithfulness is 0.210 (numeric-hardened token overlap of multi-excerpt
        # gold answers), so a 0.20 floor sat on a 0.010 knife-edge. 0.15 keeps a
        # defensible ~0.06 margin below the real value while still catching a
        # broadly weakened scorer. Never set above the real recorded value.
        "faithfulness": 0.15,
        "answer_relevance": 0.85,
        "citation_correctness": 0.85,
    },
    "not_in_doc": {
        "faithfulness": 0.90,
        "answer_relevance": 0.90,
        "citation_correctness": 0.90,
    },
}

_GATED_GEN_METRICS = ("faithfulness", "answer_relevance", "citation_correctness")

# Per-item numeric-fidelity: independent of the slice-average faithfulness floor,
# EVERY answerable golden item is reconciled BOTH ways — every gold figure must be
# reproduced by the candidate (dropped/substituted figure fails) AND every figure
# the candidate asserts must appear in the gold answer or the item's context
# (fabricated EXTRA figure fails). This is the gate's real teeth: a single wrong or
# invented number in a single item fails the build even though the per-slice
# faithfulness AVERAGE would barely move (numeric error diluted across the slice).
# Comparison is exact and unit-aware (no "%" boundary tolerance on the gate side —
# a bare "54" does not satisfy a gold "54%"); see numeric_fidelity_two_way.
_NUMERIC_FIDELITY_FLOOR = 1.0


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
                slice_name,
                metric,
                actual,
                baseline,
                floor,
                tolerance,
                True,
                "not gated",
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
        check = _check_metric("OVERALL", metric, actual, base_overall.get(metric), None, tolerance)
        result.checks.append(check)
        if not check.passed:
            result.passed = False

    return result


# ── Hermetic generation gate (Milestone 6.3, option a) ──────────────────────────


def load_recorded_generation(path: Path | None = None) -> dict:
    """Load the committed recorded-generation fixture JSON."""
    p = path or DEFAULT_GENERATION_FIXTURE
    return json.loads(p.read_text(encoding="utf-8"))


def score_recorded_generation(
    golden: GoldenSet, fixture: dict
) -> dict[str, dict[str, float | None]]:
    """Score the recorded generation outputs with the DETERMINISTIC scorer.

    Returns ``{slice_name: {metric: value}}`` for the gated generation metrics,
    aggregated per category. Fully hermetic — no LLM, no keys.
    """
    from app.models.eval import ItemResult, SourceSpan
    from app.reasoning.eval_metrics import aggregate_generation, score_item

    by_id = {i.id: i for i in golden.items}
    buckets: dict[str, list[ItemResult]] = {}
    for rec in fixture.get("records", []):
        item = by_id.get(rec["item_id"])
        if item is None:
            continue
        spans = [SourceSpan(**s) for s in rec.get("cited_spans", [])]
        result = ItemResult(
            item_id=item.id,
            category=item.category,
            predicted_answer=rec.get("predicted_answer"),
            abstained=bool(rec.get("abstained")),
            retrieved_spans=spans,
            cited_spans=spans,
        )
        scored = score_item(item, result, retrieved_context=rec.get("context") or None)
        buckets.setdefault(item.category.value, []).append(scored)

    out: dict[str, dict[str, float | None]] = {}
    for cat, results in buckets.items():
        g = aggregate_generation(results)
        out[cat] = {
            "faithfulness": g.faithfulness,
            "answer_relevance": g.answer_relevance,
            "citation_correctness": g.citation_correctness,
        }
    return out


def check_numeric_fidelity_per_item(golden: GoldenSet, fixture: dict) -> list[MetricCheck]:
    """Per-ITEM numeric-fidelity check — the gate's teeth, in BOTH directions.

    For every answerable golden item that asserts any figure (in its gold
    ``expected_answer`` and/or its recorded ``predicted_answer``), the recorded
    candidate answer must be numerically reconciled with the gold both ways:

      * **expected ⊆ candidate** — every figure the GOLD answer asserts must be
        reproduced exactly by the candidate. Catches a DROPPED or SUBSTITUTED gold
        figure (e.g. "54%" silently changed to "55%").
      * **candidate ⊆ (expected ∪ context)** — every figure the CANDIDATE asserts
        must appear in the gold answer or the item's recorded context/excerpt.
        Catches a FABRICATED EXTRA figure the evidence never supports (e.g.
        "54% ... which is 300% better than random" — the invented "300%").

    Both directions compare figures exactly (unit-aware, no ``%`` boundary
    tolerance — finding 3): a bare candidate "54" does NOT satisfy a gold "54%",
    and a unit-suffixed figure ("768d") must match its unit exactly, so corrupting
    "768d" -> "111d" fails. Unlike the slice-average faithfulness floor this is
    charged per item, so a single wrong/fabricated figure in a single answer fails
    the gate rather than being diluted across the slice. Abstaining on an item that
    carries a gold figure is a failure (the gold figure is un-reproduced).

    Returns one :class:`MetricCheck` per checked item (``metric="numeric_fidelity"``,
    ``slice_name`` == the item id) so a failure is attributable to the exact item.
    """
    from app.reasoning.eval_metrics import (
        _numbers,
        numeric_fidelity_two_way,
    )  # hermetic helpers

    by_id = {i.id: i for i in golden.items}
    rec_by_id = {r["item_id"]: r for r in fixture.get("records", [])}

    checks: list[MetricCheck] = []
    for item_id, item in by_id.items():
        # not_in_doc / non-answerable items carry no expected figure to reconcile;
        # correct abstention is scored by the per-slice floor path instead.
        if item.category.value == "not_in_doc":
            continue

        rec = rec_by_id.get(item_id)
        candidate = (rec or {}).get("predicted_answer")
        abstained = bool((rec or {}).get("abstained"))
        context = " ".join(rec.get("context") or []) if rec else ""

        expected_nums = _numbers(item.expected_answer)
        candidate_nums = set() if abstained else _numbers(candidate)
        # Nothing to enforce only when NEITHER side asserts a figure.
        if not expected_nums and not candidate_nums:
            continue

        # Abstaining on an item whose gold answer asserts a figure fails outright:
        # the gold figure is not reproduced (there is nothing to reconcile).
        if abstained or not candidate:
            ok = not expected_nums  # only ok if there was no gold figure to drop
            missing_gold = expected_nums
            fabricated: set[str] = set()
        else:
            ok, missing_gold, fabricated = numeric_fidelity_two_way(
                item.expected_answer, candidate, context or None
            )

        reason = ""
        if not ok:
            parts: list[str] = []
            if abstained or not candidate:
                parts.append("answerable numeric item abstained/empty")
            if missing_gold:
                parts.append(f"gold figure(s) {sorted(missing_gold)} not reproduced in answer")
            if fabricated:
                parts.append(
                    f"fabricated figure(s) {sorted(fabricated)} not in gold answer or context"
                )
            reason = "; ".join(parts)
        checks.append(
            MetricCheck(
                slice_name=item_id,
                metric="numeric_fidelity",
                actual=1.0 if ok else 0.0,
                baseline=None,
                floor=_NUMERIC_FIDELITY_FLOOR,
                tolerance=0.0,
                passed=ok,
                reason=reason,
            )
        )
    return checks


def evaluate_generation_gate(golden: GoldenSet, fixture: dict | None = None) -> GateResult:
    """Hermetic generation gate over recorded outputs (M6.3, option a).

    Two independent signals, both hermetic (deterministic scorer, no LLM):

      1. **Per-item numeric fidelity** (:func:`check_numeric_fidelity_per_item`) —
         the gate's teeth. Every answerable item whose gold answer asserts a figure
         must have that exact figure reproduced by the recorded answer. A single
         corrupted financial number fails the gate, independent of any average.

      2. **Per-slice generation floors** (:data:`GENERATION_FLOORS`) — the secondary
         signal. The recorded fixture, scored deterministically and aggregated per
         slice, must clear each floor (faithfulness, answer_relevance,
         citation_correctness). On the committed reference fixture answer_relevance
         and citation_correctness are 1.0 by construction (the recorded answer/spans
         ARE the gold answer/spans), so they are fixture-INTEGRITY checks that only
         move if the committed fixture is hand-edited — not live generation-quality
         measures. The faithfulness floor still catches a broadly weakened scorer.

    ``.passed`` is ``True`` iff every per-item numeric check AND every per-slice
    floor holds.
    """
    fix = fixture if fixture is not None else load_recorded_generation()
    scored = score_recorded_generation(golden, fix)

    result = GateResult(passed=True)
    if not scored:
        result.passed = False
        result.notes.append("no recorded generation outputs scored")

    # (1) Per-item numeric-fidelity teeth (checked first so a single wrong figure is
    #     surfaced clearly at the top of the failure list).
    for check in check_numeric_fidelity_per_item(golden, fix):
        result.checks.append(check)
        if not check.passed:
            result.passed = False

    # (2) Per-slice generation floors (secondary signal).
    for slice_name in sorted(GENERATION_FLOORS):
        floors = GENERATION_FLOORS[slice_name]
        metrics = scored.get(slice_name, {})
        for metric in _GATED_GEN_METRICS:
            actual = metrics.get(metric)
            check = _check_metric(
                slice_name, metric, actual, None, floors.get(metric), tolerance=0.0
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
