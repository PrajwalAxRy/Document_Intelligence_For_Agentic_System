"""LLM-as-judge panel & calibration (Milestone 6.2).

LLM judges are useful but *not* to be over-trusted: zero-shot judges detect
hallucination only modestly (balanced accuracy <78% on hard benchmarks), and a
single judge exhibits self-preference bias. Following FACTS Grounding
(arXiv:2501.03200) we therefore:

* run a **panel of >=3 judges** and aggregate by **majority vote** (pass/fail)
  plus **mean/median** (scores), and
* **calibrate the panel against human labels** on a held-out set before trusting
  it (see :mod:`app.reasoning.judge_calibration`).

Where a full multi-vendor panel is impossible (only Anthropic keys exist here),
panel diversity is achieved with distinct model / temperature / prompt-variant
configs — enough to break the self-preference of any single judge configuration.
The member list is fully config-driven (``Settings.judge_panel_models``) and
swappable.

Judge interface
---------------
A :class:`Judge` scores a (question, answer, context) triple and returns a
structured :class:`~app.models.eval.JudgeVerdict` (faithfulness / relevance /
overall in ``[0, 1]`` + a binary pass/fail + rationale + confidence).
:class:`LLMJudge` prompts the model for a strict JSON verdict and parses it
**fail-closed**: any malformed or out-of-range output becomes a FAIL with zero
scores and low confidence rather than crashing or silently passing.

Cost tiering
------------
* :func:`judge_single` — ONE inline judge on the routine (Sonnet) model. Cheap;
  intended for inline, per-answer checks in the hot path.
* :func:`judge_panel` — the FULL >=3-member panel using stronger models.
  Intended for offline eval and high-stakes answers where the extra cost buys
  calibrated, bias-reduced verdicts.
"""

from __future__ import annotations

import json
import re
import statistics
from typing import Protocol

from app.core.config import Settings, get_settings
from app.core.llm import complete
from app.core.logging import get_logger
from app.models.eval import JudgeVerdict, PanelVerdict

logger = get_logger(__name__)

# An answer passes a judge iff both faithfulness and relevance clear this floor.
# Kept aligned with the deterministic scorer's coarse pass floors (M6.1) so the
# judge and the reference scorer speak the same language.
PASS_FAITHFULNESS = 0.5
PASS_RELEVANCE = 0.5

# ── Prompt variants (a lever for panel diversity) ─────────────────────────────

_BASE_TASK = (
    "You are an evaluation judge for a financial-document analyst tool. You are given "
    "a QUESTION, a candidate ANSWER, and the CONTEXT (retrieved document evidence). "
    "Judge the ANSWER on two axes, each scored from 0.0 to 1.0:\n"
    "  - faithfulness: is every factual assertion in the ANSWER supported by the "
    "CONTEXT? Unsupported or contradicted claims lower this sharply.\n"
    "  - relevance: does the ANSWER actually address the QUESTION?\n"
    "Respond with ONLY a single JSON object, no prose, exactly:\n"
    '{"faithfulness": <float>, "relevance": <float>, "overall": <float>, '
    '"pass": <true|false>, "confidence": <float>, "rationale": "<short reason>"}\n'
    'Set "pass" to true only if the answer is both faithful and relevant.'
)

PROMPT_VARIANTS: dict[str, str] = {
    "strict": (
        _BASE_TASK + "\nBe STRICT: when in doubt about support, score faithfulness low and fail. "
        "A plausible-sounding but unsupported financial number is a failure."
    ),
    "balanced": (
        _BASE_TASK + "\nBe BALANCED: reward answers that are supported and on-topic; penalise "
        "hallucinations and off-topic answers proportionally to their severity."
    ),
}
"""Named judge-prompt variants. Panel members pick one for diversity."""

DEFAULT_VARIANT = "strict"


# ── Judge protocol ────────────────────────────────────────────────────────────


class Judge(Protocol):
    """Scores a (question, answer, context) triple into a structured verdict."""

    name: str

    def score(self, question: str, answer: str, context: str) -> JudgeVerdict: ...


# ── Member spec parsing ("model[:variant][@temp]") ────────────────────────────


def _parse_member_spec(spec: str, *, default_temperature: float) -> tuple[str, str, float]:
    """Parse a config member spec into ``(model, variant, temperature)``.

    Format: ``"model[:variant][@temp]"`` — e.g. ``"claude-opus-4-8:strict@0.3"``.
    Unknown variants fall back to :data:`DEFAULT_VARIANT` (logged), so a typo in
    config degrades gracefully rather than crashing the panel.
    """
    temperature = default_temperature
    if "@" in spec:
        spec, _, temp_str = spec.rpartition("@")
        try:
            temperature = max(0.0, min(1.0, float(temp_str)))
        except ValueError:
            logger.warning("judge_member_bad_temperature", spec=spec, temp=temp_str)
    model, _, variant = spec.partition(":")
    variant = variant or DEFAULT_VARIANT
    if variant not in PROMPT_VARIANTS:
        logger.warning("judge_member_unknown_variant", variant=variant, spec=spec)
        variant = DEFAULT_VARIANT
    return model, variant, temperature


# ── LLM judge ─────────────────────────────────────────────────────────────────


class LLMJudge:
    """A single judge backed by the provider-agnostic :func:`complete`.

    Fully swappable/mockable: the only external effect is the ``complete`` call,
    which tests patch. Parsing is strict and fail-closed.
    """

    def __init__(
        self,
        model: str,
        *,
        variant: str = DEFAULT_VARIANT,
        temperature: float = 0.0,
        name: str | None = None,
    ) -> None:
        self.model = model
        self.variant = variant if variant in PROMPT_VARIANTS else DEFAULT_VARIANT
        self.temperature = temperature
        # Identifier used in verdicts/agreement; distinguishes same model at
        # different variants/temps so a panel of Anthropic-only members is legible.
        self.name = name or f"{model}:{self.variant}"

    def score(self, question: str, answer: str, context: str) -> JudgeVerdict:
        system = PROMPT_VARIANTS[self.variant]
        user = f"QUESTION:\n{question}\n\nANSWER:\n{answer}\n\nCONTEXT:\n{context}"
        try:
            raw = complete(
                [{"role": "user", "content": user}],
                system=system,
                model=self.model,
                temperature=self.temperature,
            )
        except Exception as exc:  # provider/network error -> fail-closed verdict
            logger.warning("judge_complete_failed", judge=self.name, error=str(exc))
            return self._failed_verdict(f"judge call raised: {exc}")
        return parse_verdict(raw, judge=self.name)

    def _failed_verdict(self, reason: str) -> JudgeVerdict:
        return JudgeVerdict(
            judge=self.name,
            faithfulness=0.0,
            relevance=0.0,
            overall=0.0,
            passed=False,
            confidence=0.0,
            rationale=reason,
            parse_ok=False,
        )


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _clamp(value: object) -> float:
    """Coerce to a float in [0, 1]; raise on anything non-numeric."""
    f = float(value)  # type: ignore[arg-type]
    if f != f:  # NaN
        raise ValueError("NaN score")
    return max(0.0, min(1.0, f))


def parse_verdict(raw: str, *, judge: str) -> JudgeVerdict:
    """Parse a judge's raw output into a :class:`JudgeVerdict`, fail-closed.

    Any malformed JSON, missing field, non-numeric score, or non-bool ``pass``
    yields a FAIL verdict with zero scores and ``parse_ok=False`` — never a crash
    and never a silent pass. Extra prose around the JSON object is tolerated.
    """
    match = _JSON_OBJ_RE.search(raw or "")
    if not match:
        logger.warning("judge_verdict_no_json", judge=judge)
        return _fail_parse(judge, "no JSON object in judge output")
    try:
        data = json.loads(match.group())
        if not isinstance(data, dict):
            raise ValueError("verdict is not a JSON object")
        faithfulness = _clamp(data["faithfulness"])
        relevance = _clamp(data["relevance"])
        overall = _clamp(data["overall"]) if data.get("overall") is not None else None
        passed_raw = data["pass"]
        if not isinstance(passed_raw, bool):
            raise ValueError("'pass' must be a boolean")
        confidence = _clamp(data["confidence"]) if data.get("confidence") is not None else 1.0
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("judge_verdict_parse_failed", judge=judge, error=str(exc))
        return _fail_parse(judge, f"malformed judge verdict: {exc}")

    # Default overall to the mean of the two axes when the judge omitted it.
    if overall is None:
        overall = (faithfulness + relevance) / 2

    # Cross-check the judge's pass flag against the score floors: a judge that
    # says pass=true while scoring below the floors is internally inconsistent,
    # so we fail-closed on the stricter of the two signals.
    scores_pass = faithfulness >= PASS_FAITHFULNESS and relevance >= PASS_RELEVANCE
    passed = bool(passed_raw) and scores_pass

    return JudgeVerdict(
        judge=judge,
        faithfulness=faithfulness,
        relevance=relevance,
        overall=overall,
        passed=passed,
        confidence=confidence,
        rationale=str(data.get("rationale", ""))[:500],
        parse_ok=True,
    )


def _fail_parse(judge: str, reason: str) -> JudgeVerdict:
    return JudgeVerdict(
        judge=judge,
        faithfulness=0.0,
        relevance=0.0,
        overall=0.0,
        passed=False,
        confidence=0.0,
        rationale=reason,
        parse_ok=False,
    )


# ── Panel ─────────────────────────────────────────────────────────────────────


class JudgePanel:
    """A panel of >=3 judges aggregated by majority vote + mean/median.

    Members are supplied directly (for tests / custom composition) or built from
    config via :meth:`from_config`. :meth:`score` runs every member and folds the
    verdicts into a :class:`PanelVerdict` exposing per-judge verdicts + agreement.
    """

    def __init__(self, judges: list[Judge]) -> None:
        if len(judges) < 3:
            raise ValueError(
                f"a judge panel needs at least 3 members to reduce self-bias; got {len(judges)}"
            )
        self.judges = judges

    @classmethod
    def from_config(cls, settings: Settings | None = None) -> JudgePanel:
        cfg = settings or get_settings()
        judges: list[Judge] = []
        for spec in cfg.judge_panel_models:
            model, variant, temperature = _parse_member_spec(spec, default_temperature=0.0)
            judges.append(LLMJudge(model, variant=variant, temperature=temperature))
        return cls(judges)

    def score(self, question: str, answer: str, context: str) -> PanelVerdict:
        verdicts = [j.score(question, answer, context) for j in self.judges]
        return aggregate(verdicts)


def aggregate(verdicts: list[JudgeVerdict]) -> PanelVerdict:
    """Fold member verdicts into a :class:`PanelVerdict`.

    Majority vote on ``passed`` (ties -> FAIL, the conservative choice for a
    financial tool); mean of the score axes; median of ``overall``; agreement is
    the fraction of members agreeing with the majority decision.
    """
    if not verdicts:
        raise ValueError("cannot aggregate an empty verdict list")

    n_pass = sum(1 for v in verdicts if v.passed)
    n_fail = len(verdicts) - n_pass
    passed = n_pass > n_fail  # strict majority; ties fail-closed

    faithfulness = statistics.fmean(v.faithfulness for v in verdicts)
    relevance = statistics.fmean(v.relevance for v in verdicts)
    overall = statistics.fmean(v.overall for v in verdicts)
    overall_median = statistics.median(v.overall for v in verdicts)

    majority_count = n_pass if passed else n_fail
    agreement = majority_count / len(verdicts)

    return PanelVerdict(
        passed=passed,
        faithfulness=faithfulness,
        relevance=relevance,
        overall=overall,
        overall_median=overall_median,
        agreement=agreement,
        n_pass=n_pass,
        n_fail=n_fail,
        verdicts=verdicts,
    )


# ── Cost tiering ──────────────────────────────────────────────────────────────


def judge_single(
    question: str,
    answer: str,
    context: str,
    *,
    settings: Settings | None = None,
) -> JudgeVerdict:
    """Cheap inline check: ONE judge on the routine model. Hot-path tier.

    Uses ``Settings.judge_inline_model``. Invokes exactly one judge — no panel.
    """
    cfg = settings or get_settings()
    model, variant, temperature = _parse_member_spec(
        cfg.judge_inline_model, default_temperature=0.0
    )
    judge = LLMJudge(model, variant=variant, temperature=temperature)
    return judge.score(question, answer, context)


def judge_panel(
    question: str,
    answer: str,
    context: str,
    *,
    settings: Settings | None = None,
) -> PanelVerdict:
    """High-stakes / offline check: the FULL config-driven panel. Expensive tier.

    Builds the panel from ``Settings.judge_panel_models`` and runs every member.
    """
    panel = JudgePanel.from_config(settings)
    return panel.score(question, answer, context)
