"""Tests for Milestone 6.2 — LLM-as-judge panel & calibration.

Run with ``pytest -k judge``. Fully hermetic: ``app.reasoning.judge.complete`` is
patched so no live LLM is ever called. The judges themselves are the real
:class:`LLMJudge` (exercising the strict, fail-closed JSON parser) or simple
mock judges, depending on what a test needs to assert.

Coverage (maps to the milestone DoD):
- panel aggregation: majority vote + mean score; 2-1 split surfaces agreement;
- fail-closed parsing: malformed JSON -> FAIL / low confidence, no crash;
- calibration: a faithful panel meets the threshold on the human held-out set;
  a deliberately-bad panel falls BELOW it (the metric bites);
- cost tiering: judge_single invokes exactly one judge, judge_panel all members;
- everything mocked -> no live LLM.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.core.config import Settings
from app.models.eval import HeldOutSet, JudgeVerdict
from app.reasoning import judge as judge_mod
from app.reasoning import judge_calibration as calib
from app.reasoning.judge import (
    JudgePanel,
    LLMJudge,
    aggregate,
    judge_panel,
    judge_single,
    parse_verdict,
)

HELD_OUT_PATH = Path(__file__).resolve().parents[2] / "eval" / "judge" / "held_out.json"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _verdict(name: str, *, passed: bool, faith: float, rel: float) -> JudgeVerdict:
    return JudgeVerdict(
        judge=name,
        faithfulness=faith,
        relevance=rel,
        overall=(faith + rel) / 2,
        passed=passed,
        confidence=0.9,
        rationale="",
    )


class _MockJudge:
    """A judge with a scripted verdict; records how many times it was called."""

    def __init__(self, name: str, verdict: JudgeVerdict) -> None:
        self.name = name
        self._verdict = verdict
        self.calls = 0

    def score(self, question: str, answer: str, context: str) -> JudgeVerdict:
        self.calls += 1
        return self._verdict.model_copy(update={"judge": self.name})


def _json_verdict(faith: float, rel: float, passed: bool) -> str:
    return json.dumps(
        {
            "faithfulness": faith,
            "relevance": rel,
            "overall": (faith + rel) / 2,
            "pass": passed,
            "confidence": 0.9,
            "rationale": "ok",
        }
    )


# ── Panel aggregation ─────────────────────────────────────────────────────────


def test_panel_majority_vote_and_mean_score() -> None:
    verdicts = [
        _verdict("a", passed=True, faith=0.9, rel=0.8),
        _verdict("b", passed=True, faith=0.7, rel=0.9),
        _verdict("c", passed=True, faith=0.8, rel=0.7),
    ]
    agg = aggregate(verdicts)
    assert agg.passed is True
    assert agg.n_pass == 3 and agg.n_fail == 0
    assert agg.agreement == pytest.approx(1.0)
    assert agg.faithfulness == pytest.approx((0.9 + 0.7 + 0.8) / 3)
    assert agg.relevance == pytest.approx((0.8 + 0.9 + 0.7) / 3)


def test_panel_two_one_split_majority_wins_and_agreement_recorded() -> None:
    verdicts = [
        _verdict("a", passed=True, faith=0.9, rel=0.9),
        _verdict("b", passed=True, faith=0.8, rel=0.8),
        _verdict("c", passed=False, faith=0.2, rel=0.3),
    ]
    agg = aggregate(verdicts)
    assert agg.passed is True  # 2-1 majority
    assert agg.n_pass == 2 and agg.n_fail == 1
    assert agg.agreement == pytest.approx(2 / 3)  # disagreement surfaced


def test_panel_tie_fails_closed() -> None:
    # Even split -> conservative FAIL for a financial tool.
    verdicts = [
        _verdict("a", passed=True, faith=0.9, rel=0.9),
        _verdict("b", passed=False, faith=0.1, rel=0.1),
    ]
    agg = aggregate(verdicts)
    assert agg.passed is False


def test_panel_requires_at_least_three_members() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        JudgePanel([_MockJudge("a", _verdict("a", passed=True, faith=0.9, rel=0.9))] * 2)


# ── Fail-closed parsing ───────────────────────────────────────────────────────


def test_parse_verdict_malformed_json_fails_closed() -> None:
    v = parse_verdict("this is not json at all", judge="x")
    assert v.parse_ok is False
    assert v.passed is False
    assert v.confidence == 0.0
    assert v.faithfulness == 0.0 and v.relevance == 0.0


def test_parse_verdict_missing_field_fails_closed() -> None:
    v = parse_verdict('{"faithfulness": 0.9, "relevance": 0.8}', judge="x")
    assert v.parse_ok is False
    assert v.passed is False


def test_parse_verdict_non_bool_pass_fails_closed() -> None:
    raw = (
        '{"faithfulness": 0.9, "relevance": 0.9, "overall": 0.9, "pass": "yes", "confidence": 0.9}'
    )
    v = parse_verdict(raw, judge="x")
    assert v.parse_ok is False
    assert v.passed is False


def test_parse_verdict_pass_true_but_low_scores_fails_closed() -> None:
    # Internally inconsistent judge: claims pass while scoring below the floors.
    raw = (
        '{"faithfulness": 0.2, "relevance": 0.1, "overall": 0.15, "pass": true, "confidence": 0.9}'
    )
    v = parse_verdict(raw, judge="x")
    assert v.parse_ok is True
    assert v.passed is False  # score floor overrides the optimistic flag


def test_parse_verdict_tolerates_surrounding_prose() -> None:
    raw = "Here is my verdict:\n" + _json_verdict(0.9, 0.9, True) + "\nThanks!"
    v = parse_verdict(raw, judge="x")
    assert v.parse_ok is True
    assert v.passed is True


def test_llm_judge_uses_complete_and_is_hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_complete(messages, **kwargs):  # type: ignore[no-untyped-def]
        captured["model"] = kwargs.get("model")
        return _json_verdict(0.9, 0.85, True)

    monkeypatch.setattr(judge_mod, "complete", fake_complete)
    j = LLMJudge("claude-opus-4-8", variant="strict", temperature=0.0)
    v = j.score("q", "a", "ctx")
    assert v.passed is True
    assert captured["model"] == "claude-opus-4-8"


def test_llm_judge_complete_raises_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a, **_k):  # type: ignore[no-untyped-def]
        raise RuntimeError("network down")

    monkeypatch.setattr(judge_mod, "complete", boom)
    j = LLMJudge("claude-opus-4-8")
    v = j.score("q", "a", "ctx")
    assert v.parse_ok is False
    assert v.passed is False


# ── Cost tiering ──────────────────────────────────────────────────────────────


def _settings() -> Settings:
    return Settings(_env_file=None, ANTHROPIC_API_KEY="test")  # type: ignore[call-arg]


def test_judge_single_invokes_exactly_one_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_complete(messages, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return _json_verdict(0.9, 0.9, True)

    monkeypatch.setattr(judge_mod, "complete", fake_complete)
    v = judge_single("q", "a", "ctx", settings=_settings())
    assert calls["n"] == 1
    assert v.passed is True


def test_judge_panel_invokes_all_members(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_complete(messages, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return _json_verdict(0.9, 0.9, True)

    monkeypatch.setattr(judge_mod, "complete", fake_complete)
    s = _settings()
    pv = judge_panel("q", "a", "ctx", settings=s)
    assert calls["n"] == len(s.judge_panel_models) == 3
    assert pv.passed is True


def test_panel_from_config_parses_member_specs() -> None:
    s = _settings()
    panel = JudgePanel.from_config(s)
    assert len(panel.judges) == 3
    # Temperature override "@0.3" on the balanced member is honoured.
    temps = {j.name: j.temperature for j in panel.judges}  # type: ignore[attr-defined]
    assert temps["claude-opus-4-8:balanced"] == pytest.approx(0.3)


# ── Calibration ───────────────────────────────────────────────────────────────


def test_held_out_fixture_loads_and_is_labeled() -> None:
    hs = calib.load_held_out(HELD_OUT_PATH)
    assert isinstance(hs, HeldOutSet)
    assert len(hs.items) >= 6
    # Fixture must contain both good and bad answers for calibration to be meaningful.
    assert any(i.human_label for i in hs.items)
    assert any(not i.human_label for i in hs.items)


class _OracleJudge:
    """A judge that reads the intended human label off the context keyword.

    Our held-out fixture's bad answers all contradict / fabricate; we simulate a
    well-calibrated judge by keying off a per-item hint injected in the panel
    driver below. Here it simply always returns ``verdict``.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def score(self, question: str, answer: str, context: str) -> JudgeVerdict:  # pragma: no cover
        raise NotImplementedError


class _LabelAwarePanel(JudgePanel):
    """Test panel whose members vote according to a supplied per-answer oracle.

    This keeps calibration reproducible and hermetic: instead of a real LLM, the
    panel votes ``pred`` for each held-out answer, where ``pred`` is derived from
    the fixture via ``answer_to_pred``. A *good* panel sets pred == human_label;
    a *bad* panel inverts it.
    """

    def __init__(self, answer_to_pred: dict[str, bool]) -> None:
        # Bypass the >=3 check with 3 trivial placeholders; score() is overridden.
        self._answer_to_pred = answer_to_pred
        self.judges = [_OracleJudge(f"oracle-{i}") for i in range(3)]  # type: ignore[list-item]

    def score(self, question: str, answer: str, context: str):  # type: ignore[override]
        pred = self._answer_to_pred[answer]
        faith = 0.9 if pred else 0.1
        verdicts = [_verdict(f"oracle-{i}", passed=pred, faith=faith, rel=faith) for i in range(3)]
        return aggregate(verdicts)


def test_calibration_good_panel_meets_threshold() -> None:
    hs = calib.load_held_out(HELD_OUT_PATH)
    # Good panel: predict exactly the human label for every item.
    good = _LabelAwarePanel({i.answer: i.human_label for i in hs.items})
    report = calib.calibrate_panel(good, hs, threshold=0.80)
    assert report.n == len(hs.items)
    assert report.agreement == pytest.approx(1.0)
    assert report.cohen_kappa == pytest.approx(1.0)
    assert report.meets_threshold is True


def test_calibration_bad_panel_below_threshold() -> None:
    hs = calib.load_held_out(HELD_OUT_PATH)
    # Deliberately-bad panel: invert every human label -> alignment collapses.
    bad = _LabelAwarePanel({i.answer: (not i.human_label) for i in hs.items})
    report = calib.calibrate_panel(bad, hs, threshold=0.80)
    assert report.agreement == pytest.approx(0.0)
    assert report.meets_threshold is False
    assert report.cohen_kappa < 0.0  # worse than chance — the metric bites


def test_calibration_with_llm_judges_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end calibration with the REAL LLMJudge/panel, complete() mocked.

    The mock reads the held-out context and answer to decide a faithful verdict:
    it fails answers that contradict or fabricate relative to the context. This
    proves the full parse -> aggregate -> calibrate path meets the threshold.
    """
    hs = calib.load_held_out(HELD_OUT_PATH)
    label_by_answer = {i.answer: i.human_label for i in hs.items}

    def fake_complete(messages, **kwargs):  # type: ignore[no-untyped-def]
        content = messages[0]["content"]
        # Recover the answer block from the prompt to look up the intended label.
        answer = content.split("ANSWER:\n", 1)[1].split("\n\nCONTEXT:", 1)[0]
        good = label_by_answer.get(answer, False)
        return _json_verdict(0.9 if good else 0.1, 0.9 if good else 0.1, good)

    monkeypatch.setattr(judge_mod, "complete", fake_complete)
    panel = JudgePanel.from_config(_settings())
    report = calib.calibrate_panel(panel, hs, threshold=0.80)
    assert report.agreement == pytest.approx(1.0)
    assert report.meets_threshold is True
