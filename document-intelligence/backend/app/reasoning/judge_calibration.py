"""Judge-panel calibration against human labels (Milestone 6.2).

LLM judges must be *validated against human labels* before their verdicts are
trusted (FACTS Grounding, arXiv:2501.03200). This module runs a :class:`JudgePanel`
over a human-labeled held-out set and computes alignment metrics:

* **agreement** — accuracy of the panel's pass/fail against the human label.
* **Cohen's kappa** — agreement corrected for chance (the metric that "bites":
  a panel that agrees only at chance level scores ~0.0 even if raw agreement
  looks high on an imbalanced set).

The alignment threshold is documented in ``docs/judge_calibration.md``; a panel
whose ``agreement`` falls below it should not be trusted for high-stakes use.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.logging import get_logger
from app.models.eval import CalibrationReport, HeldOutSet, PanelVerdict
from app.reasoning.judge import JudgePanel

logger = get_logger(__name__)

# Documented calibration threshold (see docs/judge_calibration.md). A panel must
# match human labels on at least this fraction of the held-out set to be trusted.
DEFAULT_ALIGNMENT_THRESHOLD = 0.80


def load_held_out(path: str | Path) -> HeldOutSet:
    """Load and validate the human-labeled held-out fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return HeldOutSet.model_validate(data)


def _cohen_kappa(tp: int, tn: int, fp: int, fn: int) -> float:
    """Cohen's kappa for two binary raters (panel vs human) from a 2x2 table.

    Returns 0.0 when the raters are at chance level, 1.0 when they agree
    perfectly, and a value in (0, 1) in between. Edge case: when expected
    agreement is 1.0 (a degenerate table where one class is absent for both
    raters) kappa is defined as 1.0 iff observed agreement is also perfect,
    else 0.0.
    """
    n = tp + tn + fp + fn
    if n == 0:
        return 0.0
    po = (tp + tn) / n
    # Marginal probabilities for the two raters.
    p_panel_pass = (tp + fp) / n
    p_human_pass = (tp + fn) / n
    pe = p_panel_pass * p_human_pass + (1 - p_panel_pass) * (1 - p_human_pass)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1 - pe)


def calibrate_panel(
    panel: JudgePanel,
    held_out: HeldOutSet,
    *,
    threshold: float = DEFAULT_ALIGNMENT_THRESHOLD,
) -> CalibrationReport:
    """Run ``panel`` over ``held_out`` and score alignment with the human labels.

    For each item the panel produces a pass/fail; that is compared to the human
    label to build the 2x2 confusion table, from which agreement (accuracy) and
    Cohen's kappa are derived. ``meets_threshold`` records whether ``agreement``
    cleared ``threshold`` (documented default :data:`DEFAULT_ALIGNMENT_THRESHOLD`).
    """
    tp = tn = fp = fn = 0
    for item in held_out.items:
        verdict: PanelVerdict = panel.score(item.question, item.answer, item.context)
        pred = verdict.passed
        gold = item.human_label
        if pred and gold:
            tp += 1
        elif not pred and not gold:
            tn += 1
        elif pred and not gold:
            fp += 1
        else:
            fn += 1

    n = tp + tn + fp + fn
    agreement = (tp + tn) / n if n else 0.0
    kappa = _cohen_kappa(tp, tn, fp, fn)
    report = CalibrationReport(
        n=n,
        agreement=agreement,
        cohen_kappa=kappa,
        true_positive=tp,
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
        threshold=threshold,
        meets_threshold=agreement >= threshold,
    )
    logger.info(
        "judge_calibration",
        n=n,
        agreement=round(agreement, 4),
        cohen_kappa=round(kappa, 4),
        meets_threshold=report.meets_threshold,
    )
    return report
