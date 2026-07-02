"""Alert threshold logic (Milestone 7.1).

The DoD requires that an alert fires on a simulated citation-coverage drop. The
live alert is a Prometheus alerting rule (``infra/observability/alerts.yml``);
this module holds the *same* threshold condition in Python so it is unit-testable
without a running Alertmanager and so the API/tests share one source of truth for
the threshold.

Keep the numeric threshold here in sync with ``alerts.yml`` — the test
``test_observability`` asserts both the firing behaviour and that the config file
carries the matching number.
"""

from __future__ import annotations

from dataclasses import dataclass

# The citation-coverage floor. Below this mean coverage the system is silently
# dropping citations (an auditability regression) and an alert must fire. Every
# grounded claim should be cited, so a healthy system sits at ~1.0; 0.95 leaves a
# small margin for transient noise while still catching a real drop.
CITATION_COVERAGE_ALERT_THRESHOLD = 0.95


@dataclass(frozen=True)
class AlertEvaluation:
    """The result of evaluating an alert condition."""

    name: str
    firing: bool
    value: float
    threshold: float


def evaluate_citation_coverage_alert(
    coverage_rate: float,
    *,
    threshold: float = CITATION_COVERAGE_ALERT_THRESHOLD,
) -> AlertEvaluation:
    """Fire when the citation-coverage rate drops below ``threshold``.

    Mirrors the ``LowCitationCoverage`` Prometheus rule: the expression
    ``rhp_citation_coverage_rate < threshold`` firing is exactly ``coverage_rate <
    threshold`` here. Returns a structured :class:`AlertEvaluation` so callers can
    assert both the boolean and the observed value.
    """
    return AlertEvaluation(
        name="LowCitationCoverage",
        firing=coverage_rate < threshold,
        value=coverage_rate,
        threshold=threshold,
    )


__all__ = [
    "CITATION_COVERAGE_ALERT_THRESHOLD",
    "AlertEvaluation",
    "evaluate_citation_coverage_alert",
]
