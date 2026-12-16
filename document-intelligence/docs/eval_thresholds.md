# Eval Metric Thresholds (Milestone 6.1)

> 📚 **New here?** This is a deep-reference doc. For orientation, start with the
> [documentation index](00_README.md) and the beginner suite (docs 01–06); the eval
> harness is introduced in
> [03 · CI & the eval gate](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md#9-ci--the-eval-gate-how-quality-is-defended)
> and exercised in
> [06 · Exercise 2](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#exercise-2-break-retrieval-on-purpose-and-watch-the-metrics-move).

These are the **per-slice target thresholds** for the golden-set eval harness
(`eval/run_eval.py --full`). They define what "good enough" means for each
question category and become the **CI regression gate** in Milestone 6.3: a run
whose per-slice metric drops below the corresponding floor should fail the build.

## How metrics are computed

All numbers are in `[0, 1]`. The **deterministic scorer**
(`app.reasoning.eval_metrics.DeterministicScorer`) is the hermetic default used
in CI; the optional `RagasScorer` (enabled via the `eval-ragas` extra + an LLM
key) can be substituted for offline bake-offs but is never required.

| Metric | Meaning |
|---|---|
| `precision_at_k` | Fraction of retrieved spans (k=5) that hit a gold page. |
| `recall_at_k` | Fraction of gold pages retrieved within k=5. |
| `mrr_at_k` | Reciprocal rank of the first relevant retrieved span. |
| `faithfulness` | Fraction of the answer's salient tokens supported by retrieved context / gold excerpts. |
| `answer_relevance` | Token-overlap F1 between the predicted answer and the gold answer. |
| `context_precision` | Fraction of retrieved context that is relevant (gold-page). |
| `context_recall` | Fraction of gold context that was retrieved. |
| `citation_correctness` | Fraction of cited spans that resolve to a gold span (page + section). |

**Retrieval vs generation failures are reported separately.** A gold span that
was never retrieved is a *retrieval* failure and is never also charged to
generation — the generator cannot be blamed for evidence it never saw.

## The eval fixture and its chunking (why the gate can fail)

The gate is only meaningful if retrieving the WRONG content actually lowers the
metrics. The sample document `eval/sample_docs/tiger.txt` is a single unbroken
line with no blank lines, so a naive `text.split("\n\n")` yields exactly **one**
page-1 chunk — under which recall@5 / MRR@5 are pinned at `1.0` for any non-empty
retriever and a wrong-content retriever still "hits" page 1. That is green
theater.

To fix it, `eval/corpus.py` (`build_eval_chunks`) deterministically chunks the
same document into **40 chunks across 20 pages**: it partitions the body at the
document's own section headings, splits each section into fixed word windows, and
assigns **distinct, monotonic page numbers**. Every consumer — the `retrieval`
and `agent` pipelines in `run_eval.py`, `embedding_bakeoff.py`, and the
golden-span alignment — uses this one builder, so the gold pages recorded in
`seed_v0.2.json` stay valid. The golden `source_spans` pages were realigned to
where each excerpt actually lands via `eval/align_golden.py`; the verified
`expected_answer`s were left untouched. Under this layout the hermetic BM25
baseline is well below `1.0` (see below), so a wrong-chunk retrieval measurably
loses recall/MRR and the gate bites.

## Thresholds by slice

Floors are the **hard per-slice minimums**, set meaningfully **below** the real
hermetic baseline (captured in `eval/baselines/retrieval_baseline.json`) so
ordinary noise passes but a realistic regression fails. They should be
re-tightened once the production parser + chunker + real reranked retrieval are
wired in (the retrieval pipeline here uses the BM25-only degrade path and the
agent pipeline abstains without a live LLM key).

### Retrieval (applies to `retrieval` and `agent` pipelines)

Real hermetic BM25 baseline in parentheses (deterministic scorer, 36-item v0.2):

| Slice | recall@5 (baseline) | precision@5 (baseline) | MRR@5 (baseline) |
|---|---|---|---|
| factual | ≥ 0.55 (0.750) | ≥ 0.10 (0.150) | ≥ 0.45 (0.650) |
| table | ≥ 0.70 (0.923) | ≥ 0.13 (0.185) | ≥ 0.55 (0.718) |
| synthesis | ≥ 0.80 (0.938) | ≥ 0.15 (0.200) | ≥ 0.60 (0.713) |
| not_in_doc | n/a (no gold spans) | n/a | n/a |

Precision floors are low because k=5 with single-gold-page items caps precision
structurally; recall and MRR are the meaningful retrieval signals here.

### Generation gate (hermetic — fixture-integrity + numeric-fidelity, ENFORCED in CI)

This gate is **hermetic and enforced on every PR** (M6.3, option a). It is a
**fixture-integrity + numeric-fidelity gate**, not a live generation-quality
measure. It scores a committed **recorded reference-output fixture**
(`eval/fixtures/recorded_generation_v0.2.json`) with the deterministic scorer. It
has two signals:

**1. Per-item numeric fidelity — the teeth (bidirectional).** For every answerable
golden item that asserts any figure, the recorded answer is reconciled with the
gold **both ways**, charged **per item** (so a single wrong/invented figure in a
single item fails the build, independent of the diluting slice average):

- **expected ⊆ candidate** — every figure the gold `expected_answer` asserts must
  be reproduced by the candidate. Catches a **dropped** or **substituted** gold
  figure (e.g. `54%` silently changed to `55%`).
- **candidate ⊆ (expected ∪ context)** — every figure the candidate asserts must
  appear in the gold answer or the item's recorded context/excerpt. Catches a
  **fabricated EXTRA** figure the evidence never supports (e.g. `54% ... which is
  300% better than random` — the invented `300%`).

Comparison is **exact and unit-aware**. What this concretely catches:

| Corruption | Caught? |
|---|---|
| Bare-figure substitution (`54%` → `55%`) | yes (both directions) |
| Dropped gold figure (`54%` omitted) | yes (expected ⊆ candidate) |
| Fabricated extra figure (`300%` invented) | yes (candidate ⊆ evidence) |
| Fabricated NEGATIVE extra figure (`down -12% from expected`) | yes (the leading `-` sign is part of the figure, so `-12%` ≠ `12%` and an invented negative is caught; a `-` inside a model name like `text-embedding-3` is still not a sign) |
| Unit-suffixed corruption (`768d` → `111d`, `40pp` → `9pp`) | yes (units are extracted and matched exactly) |
| Bare vs percent (candidate `54` vs gold `54%`) | yes (a bare number is not the same claim as a percentage) |
| Date-day substitution (`December 20th` → `December 25th`) | yes (the ordinal day `20th` is extracted and matched exactly; the year is a separate figure) |
| Currency-symbol swap (`$0.01` → `EUR 0.01`, or `$` → `₹`) | yes (the leading currency symbol is preserved as part of the figure, so `$0.01` ≠ `0.01` ≠ `₹0.01`) |

What it does **NOT** catch: a wrong *word/relationship* with correct figures (e.g.
"higher" ↔ "lower" while the numbers are right) is out of scope for the numeric
check; a currency written as an ISO *word* on BOTH sides with the same amount
(`USD 5` vs `EUR 5`) is not distinguished (a word is not a symbol — only the amount
`5` is compared), though swapping a symbol for a word IS caught because the symbol
is present on one side only; and, as below, this is a hermetic fixture check, not a
live-generation-quality measure. A `%` written with a space in evidence (`54 %`) is
treated as the same figure as `54%` (the space is absorbed), so spaced-percent
evidence is not a false positive. See `gate.check_numeric_fidelity_per_item`,
`app.reasoning.eval_metrics.numeric_fidelity_two_way`, and
`test_generation_gate_bites_on_single_corrupted_number`,
`test_generation_gate_bites_on_fabricated_extra_number`,
`test_generation_gate_bites_on_unit_suffixed_corruption`.

**2. Per-slice generation floors — the secondary signal.** The recorded fixture,
scored deterministically and aggregated per slice, must clear each floor below.

Real recorded-reference numbers in parentheses (deterministic scorer, v0.2):

| Slice | faithfulness | answer_relevance | citation_correctness |
|---|---|---|---|
| factual | ≥ 0.45 (0.568) | ≥ 0.85 (1.00) | ≥ 0.90 (1.00) |
| table | ≥ 0.50 (0.614) | ≥ 0.85 (1.00) | ≥ 0.90 (1.00) |
| synthesis | ≥ 0.15 (0.210) | ≥ 0.85 (1.00) | ≥ 0.85 (1.00) |
| not_in_doc | ≥ 0.90 (1.00) | ≥ 0.90 (1.00) | ≥ 0.90 (1.00) |

The parenthetical numbers are the REAL recorded-reference aggregates computed NOW by
`gate.score_recorded_generation` over `eval/fixtures/recorded_generation_v0.2.json`
with the deterministic scorer. The synthesis faithfulness floor was lowered from
`0.20` to `0.15`: the real value is `0.210`, so a `0.20` floor sat on a `0.010`
knife-edge; `0.15` keeps a defensible ~0.06 margin below the real value while still
catching a broadly weakened scorer. No floor is set at or above its real value.

**Honest read of these numbers.** On the committed reference fixture the recorded
`predicted_answer` **IS** the gold `expected_answer` and the recorded
`cited_spans` **ARE** the gold spans. Therefore `answer_relevance` and
`citation_correctness` are `1.00` **by construction** — they are **fixture-
integrity checks** that only move if the committed fixture is hand-edited (e.g. a
test/regression that drops citations flips `citation_correctness` below its
floor). They are **NOT** live generation-quality measures. The `faithfulness`
value is the one non-tautological aggregate here (token-overlap of the gold answer
against its own excerpts, numeric-hardened); its floor is set below the reference
because synthesis answers legitimately reason beyond a single excerpt, and it
still catches a broadly weakened scorer. For `not_in_doc`, all three metrics
collapse to `1.0` iff the item was correctly **abstained**, so the ≥ 0.90 floor
means "at least 90% of not-in-doc items were correctly abstained." The floors are
mirrored in `gate.GENERATION_FLOORS`; the numeric-fidelity floor is `1.0` per
checked item.

**Live generation quality is NOT measured by this gate.** Because the recorded
answers are the gold answers, this hermetic gate can only prove fixture integrity
and numeric fidelity — it cannot tell you how good the *live* agent's answers are.
That requires the live-LLM run below, which is **not built/enforced in CI**.

**Faithfulness numeric hardening (scorer level).** Independently of the per-item
gate check above, the deterministic faithfulness metric is *not* pure
bag-of-tokens overlap: for any answer that asserts numbers, faithfulness is capped
by **numeric fidelity** — the fraction of the answer's numeric literals present in
the evidence. Numeric extraction is **unit-, currency-, and ordinal-aware**:
unit-suffixed figures (`768d`, `40pp`, `12bps`, `3.5x`, `54%`), currency-prefixed
figures (`$0.01`, `₹40cr`, `€5m`, `£12` — the symbol is preserved), and ordinal day
figures (`20th`, `3rd`, `1st`) are all extracted as figures, while digits embedded
in identifiers / hyphenated model names (`text-embedding-3`, `voyage-finance-2`) are
**not** treated as claims. The scorer-side check keeps the
`%` boundary tolerant (`40` ~ `40 %`) so a faithful answer that drops/keeps the
`%` is not penalised; the stricter `%`-distinguishing comparison is applied only on
the per-item **gate** side. A wrong-relationship or corrupted figure (bare or
unit-suffixed) that shares every other word with the evidence therefore scores
LOW, not high. See `_numeric_fidelity` / `_numbers` in
`backend/app/reasoning/eval_metrics.py` and
`test_wrong_number_is_caught_by_numeric_fidelity`,
`test_unit_suffixed_wrong_number_lowers_faithfulness`.

### Live-LLM generation eval (NOT built — manual/nightly, requires a key)

A generation eval that runs the **live agent** end-to-end (real LLM answers, not
recorded fixtures) against the golden set is **not currently wired into CI** and
has **no schedule trigger**. It requires a live Anthropic key and is a pending
manual/nightly step. Run it ad hoc with:

```bash
RUN_LIVE=1 ANTHROPIC_API_KEY=... python eval/run_eval.py --pipeline agent --scorer ragas
```

Until that job exists, live generation quality is validated only by the hermetic
recorded-output gate above (which enforces the deterministic floors) plus the
judge-panel calibration (see `docs/judge_calibration.md`).

## CI note (hermetic default)

In CI there is **no LLM key and no Qdrant**, so the `agent` pipeline abstains on
answerable items and the `retrieval` pipeline runs BM25-only. The **retrieval
gate** (baseline + floors) and the **hermetic generation gate** (recorded outputs
+ floors) are both enforced on every PR; the live-LLM generation eval above is
not. This keeps the PR gate fast and fully hermetic.

## The regression gate (Milestone 6.3)

The retrieval thresholds above are enforced automatically by the **regression
gate** on every push/PR:

```bash
python eval/run_eval.py --pipeline retrieval --gate
```

This runs **two** hermetic gates and **exits non-zero** if either breaches:

**A. Retrieval gate** — the BM25-degrade retrieval eval over golden v0.2 with the
deterministic scorer, comparing each per-slice + overall metric against:

1. **Committed baseline** — `eval/baselines/retrieval_baseline.json` captures the
   current hermetic numbers. A metric may not drop more than `tolerance` (default
   `0.05`) below its baseline value, catching silent drift even while still above
   the floor.
2. **Documented floors** — the per-slice recall@5 / precision@5 / MRR@5 minimums
   in the "Retrieval" table above (mirrored in `gate.RETRIEVAL_FLOORS`).

`not_in_doc` has no gold spans, so its retrieval metrics are null and not gated.

**B. Generation gate** — scores the recorded reference-output fixture
(`eval/fixtures/recorded_generation_v0.2.json`) with the deterministic scorer.
It (i) runs a **bidirectional per-item numeric-fidelity** check — a single
dropped, substituted, fabricated-extra, or corrupted unit-suffixed financial
figure in a single item fails the gate — and (ii) floor-checks each per-slice
generation metric against `gate.GENERATION_FLOORS` (the "Generation gate" table
above). Hermetic — no live LLM. As noted above, per-slice `answer_relevance` /
`citation_correctness` on this fixture are integrity checks (1.0 by construction),
not live generation-quality measures.

The gate logic lives in `eval/gate.py` and is shared verbatim by both the CLI
(`--gate`) and the pytest test (`pytest -k regression`,
`backend/tests/test_eval_regression.py`), so they can never diverge. The pytest
suite additionally includes **seeded-regression proofs** that assert the gates
actually bite: a wrong-content (nonempty-but-wrong-page) retriever and an
empty-output retriever both FAIL the retrieval gate; a dropped-citation fixture,
a SINGLE-number corruption in a single item (per-item numeric-fidelity teeth), a
FABRICATED-EXTRA number, a corrupted UNIT-SUFFIXED figure, and an all-digits
corruption all FAIL the generation gate.

The CI workflow (repo-root `.github/workflows/ci.yml`, `lint-and-test` job)
invokes the gate as an `Eval regression gate` step after the test step; a breach
fails the build. Because it is BM25-only, index-cached, and scores recorded
outputs, the step runs in well under a minute.

To move the baseline after an **intentional, reviewed** quality change:

```bash
python eval/run_eval.py --pipeline retrieval --update-baseline
```

This re-captures the numbers while preserving the tolerance and comments; commit
the diff so the change is auditable.
