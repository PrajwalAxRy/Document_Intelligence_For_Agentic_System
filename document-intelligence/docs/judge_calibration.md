# LLM-as-Judge Panel & Calibration (Milestone 6.2)

> 📚 **New here?** This is a deep-reference doc. For orientation, start with the
> [documentation index](00_README.md) and the beginner suite (docs 01–06). The judge
> panel is mapped in [04 · reasoning layer](04_FILE_BY_FILE_EXPLORER.md#-backendappreasoning--compose-grounded-answers).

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

### Calibration numbers (computed from FIXED judge-output fixtures — NOT live)

The held-out fixture has 10 human-labeled rows: 5 good (faithful + relevant)
answers labeled `true`, and 5 hallucinated / contradicted / off-topic answers
labeled `false`.

**These numbers are computed from FIXED, hand-authored judge output text — not a
live Claude panel.** An earlier version fed the gold human label straight into
the judge, so agreement was `1.00` *by construction* (tautological). It now
replays a small set of **frozen judge responses authored independently of the
human labels**, so the confusion matrix and the derived agreement / kappa are
genuinely non-trivial. The frozen judge gets 8 of 10 right — it wrongly PASSES one
hallucination (`ho-007`, a false positive) and wrongly FAILS one good answer
(`ho-005`, a false negative):

```
Human labels (id order):  T T F F T T F T F F
Frozen judge decision:    T T F F F T T T F F
                                  ^FN     ^FP
```

Hand-computed confusion matrix: **TP=4, TN=4, FP=1, FN=1** (n=10), which the test
asserts exactly:

| Panel (frozen judge outputs) | Agreement | Cohen's kappa | Meets threshold (≥ 0.80) |
|---|---|---|---|
| Realistic partially-aligned panel (8/10, 1 FP + 1 FN) | **0.80** | **0.60** | ✅ yes (at boundary) |
| Deliberately-bad panel (frozen outputs invert every label) | 0.00 | −1.00 | ❌ no |

A perfect `1.00 / 1.00` panel is *also* checked, but only as a boundary test of
the arithmetic (`test_calibration_perfect_panel_meets_threshold`); it is **not**
the reported calibration number, because a judge that always matches the gold
label is unrealistic. The bad-panel row proves the metric bites. See
`backend/tests/test_judge.py`
(`test_calibration_from_frozen_judge_outputs_is_not_tautological`,
`test_calibration_bad_panel_below_threshold`).

### Live alignment (PENDING — not yet run)

The number that actually validates the production panel — the **live Anthropic
panel's** agreement / kappa against this held-out set — is **not yet measured**.
It requires live keys and is a pending manual/nightly step (extend the fixture
toward the golden-set sizing guidance, ~246 items/slice, then record the observed
agreement / kappa here). Until then, the hermetic numbers above validate only the
parse → aggregate → calibrate *arithmetic*, not the live judge prompt's real
alignment with humans.
