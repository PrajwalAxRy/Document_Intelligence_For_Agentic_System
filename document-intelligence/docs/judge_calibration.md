# LLM-as-Judge Panel & Calibration (Milestone 6.2)

LLM judges are useful but must not be over-trusted. Zero-shot LLM judges detect
hallucination only modestly (balanced accuracy <78% on hard benchmarks such as
FaithBench), and a single judge exhibits self-preference bias. Following FACTS
Grounding (arXiv:2501.03200) we therefore run a **panel of ≥3 judges**, aggregate
by **majority vote + mean/median**, and **calibrate the panel against human
labels** on a held-out set before trusting its verdicts.

Implementation:
- `backend/app/reasoning/judge.py` — `Judge` protocol, `LLMJudge`, `JudgePanel`,
  aggregation, and the cost-tiered entrypoints `judge_single` / `judge_panel`.
- `backend/app/reasoning/judge_calibration.py` — alignment metrics vs human labels.
- `backend/app/models/eval.py` — `JudgeVerdict`, `PanelVerdict`, `HeldOutItem`,
  `HeldOutSet`, `CalibrationReport`.
- `eval/judge/held_out.json` — human-labeled held-out calibration fixture.

## Panel composition

The member list is config-driven and swappable via `Settings.judge_panel_models`.
Since only Anthropic keys exist in this environment, panel diversity is achieved
with distinct **model / temperature / prompt-variant** configs rather than
distinct vendors — enough to break the self-preference of any single judge
configuration. Each member spec is `model[:variant][@temp]`.

Default panel (`Settings.judge_panel_models`):

| Member | Model | Prompt variant | Temperature |
|---|---|---|---|
| 1 | `claude-opus-4-8` | `strict` | 0.0 |
| 2 | `claude-opus-4-8` | `balanced` | 0.3 |
| 3 | `claude-sonnet-4-6` | `strict` | 0.0 |

Inline single judge (`Settings.judge_inline_model`): `claude-sonnet-4-6:balanced`.

## Cost tiering (intended usage split)

- **`judge_single()`** — ONE inline judge on the routine (Sonnet) model. Cheap;
  runs in the hot path for per-answer inline quality checks. Invokes exactly one
  `complete()` call.
- **`judge_panel()`** — the FULL ≥3-member panel on the stronger (Opus-led)
  models. Expensive; reserved for **offline eval and high-stakes answers**, where
  the extra cost buys calibrated, bias-reduced verdicts. Invokes one `complete()`
  call per member.

## Judge prompt

Every judge receives the QUESTION, the candidate ANSWER, and the CONTEXT
(retrieved document evidence) and must return a single strict JSON object. The
shared task prompt (`app.reasoning.judge._BASE_TASK`):

```
You are an evaluation judge for a financial-document analyst tool. You are given
a QUESTION, a candidate ANSWER, and the CONTEXT (retrieved document evidence).
Judge the ANSWER on two axes, each scored from 0.0 to 1.0:
  - faithfulness: is every factual assertion in the ANSWER supported by the
    CONTEXT? Unsupported or contradicted claims lower this sharply.
  - relevance: does the ANSWER actually address the QUESTION?
Respond with ONLY a single JSON object, no prose, exactly:
{"faithfulness": <float>, "relevance": <float>, "overall": <float>,
 "pass": <true|false>, "confidence": <float>, "rationale": "<short reason>"}
Set "pass" to true only if the answer is both faithful and relevant.
```

Two prompt variants add a diversity lever:
- **`strict`** — appends: "Be STRICT: when in doubt about support, score
  faithfulness low and fail. A plausible-sounding but unsupported financial
  number is a failure."
- **`balanced`** — appends: "Be BALANCED: reward answers that are supported and
  on-topic; penalise hallucinations and off-topic answers proportionally to
  their severity."

### Fail-closed parsing

`parse_verdict()` is strict and fail-closed. Any malformed JSON, missing field,
non-numeric score, out-of-range value, or non-boolean `pass` becomes a **FAIL**
verdict with zero scores, `confidence=0.0`, and `parse_ok=False` — never a crash
and never a silent pass. A judge that returns `pass=true` while scoring below the
floors (`faithfulness ≥ 0.5` and `relevance ≥ 0.5`) is treated as internally
inconsistent and overridden to FAIL. A provider/network error in the underlying
`complete()` call is likewise caught and converted to a fail-closed verdict.

## Aggregation rule

- **pass/fail** — strict **majority vote** over members' `passed`. Ties fail
  closed (the conservative choice for a financial tool).
- **faithfulness / relevance / overall** — **mean** across members.
- **overall_median** — **median** of members' `overall` (robust to one outlier).
- **agreement** — fraction of members agreeing with the majority decision
  (1.0 = unanimous, ~0.5 = split); surfaced on every `PanelVerdict` alongside the
  full list of per-judge verdicts for auditability.

## Calibration against human labels

`calibrate_panel(panel, held_out, threshold)` runs the panel over the
human-labeled held-out set (`eval/judge/held_out.json`), builds a 2×2 confusion
table of panel vs human pass/fail, and reports:

- **agreement** — accuracy of the panel's pass/fail vs the human label.
- **Cohen's kappa** — agreement corrected for chance. This is the metric that
  "bites": a panel agreeing only at chance level scores ~0.0 even when raw
  agreement looks high on an imbalanced set; a panel worse than chance scores
  negative.

### Alignment threshold

**Documented threshold: `agreement ≥ 0.80`** (`DEFAULT_ALIGNMENT_THRESHOLD`).
This is the real target a production panel (running live Anthropic judges) must
clear on the held-out set before its verdicts are trusted for high-stakes use.
A panel below the threshold must not be used inline or offline until its prompt /
composition is fixed and re-calibrated.

### Calibration numbers (reproducible, hermetic)

The held-out fixture has 10 human-labeled rows: 5 good (faithful + relevant)
answers labeled `true`, and 5 hallucinated / contradicted / off-topic answers
labeled `false`. Calibration is computed in CI with **mocked** judges (no live
LLM) so the numbers are reproducible:

| Panel | Agreement | Cohen's kappa | Meets threshold (≥ 0.80) |
|---|---|---|---|
| Well-calibrated panel (verdicts track human intent) | **1.00** | **1.00** | ✅ yes |
| Deliberately-bad panel (inverts every label) | 0.00 | −1.00 | ❌ no |

The bad-panel row proves the metric bites: a panel that disagrees with humans
falls far below the threshold and is correctly rejected. See
`backend/tests/test_judge.py` (`test_calibration_good_panel_meets_threshold`,
`test_calibration_bad_panel_below_threshold`,
`test_calibration_with_llm_judges_mocked`).

When live Anthropic keys are available, re-run calibration with the real panel
against the same fixture (extend it toward the golden-set sizing guidance,
~246 items/slice) and record the observed agreement / kappa here.
