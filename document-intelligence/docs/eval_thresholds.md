# Eval Metric Thresholds (Milestone 6.1)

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
| factual | ≥ 0.55 (0.667) | ≥ 0.10 (0.133) | ≥ 0.45 (0.578) |
| table | ≥ 0.70 (0.846) | ≥ 0.13 (0.169) | ≥ 0.55 (0.679) |
| synthesis | ≥ 0.80 (0.938) | ≥ 0.15 (0.200) | ≥ 0.60 (0.713) |
| not_in_doc | n/a (no gold spans) | n/a | n/a |

Precision floors are low because k=5 with single-gold-page items caps precision
structurally; recall and MRR are the meaningful retrieval signals here.

### Generation gate (hermetic — recorded outputs, ENFORCED in CI)

Unlike a live-LLM generation eval, this gate is **hermetic and enforced on every
PR** (M6.3, option a). It scores a committed **recorded reference-output fixture**
(`eval/fixtures/recorded_generation_v0.2.json`) with the deterministic scorer and
floor-checks each per-slice generation metric. A generation regression that drops
citations, fabricates/corrupts a number (caught by the numeric-fidelity guard,
below), or weakens the scorer pulls a metric below its floor and **fails the
build**.

Real recorded-reference numbers in parentheses:

| Slice | faithfulness | answer_relevance | citation_correctness |
|---|---|---|---|
| factual | ≥ 0.45 (0.579) | ≥ 0.85 (1.00) | ≥ 0.90 (1.00) |
| table | ≥ 0.50 (0.657) | ≥ 0.85 (1.00) | ≥ 0.90 (1.00) |
| synthesis | ≥ 0.20 (0.298) | ≥ 0.85 (1.00) | ≥ 0.85 (1.00) |
| not_in_doc | ≥ 0.90 (1.00) | ≥ 0.90 (1.00) | ≥ 0.90 (1.00) |

Faithfulness floors are lower than citation/relevance because the reference
synthesis answers legitimately reason beyond a single excerpt (so their
token-overlap faithfulness against one excerpt is modest); `citation_correctness`
and `answer_relevance` are the sharp signals. For `not_in_doc`, all three metrics
collapse to `1.0` iff the item was correctly **abstained**, so the ≥ 0.90 floor
means "at least 90% of not-in-doc items were correctly abstained." The floors are
mirrored in `gate.GENERATION_FLOORS`.

**Faithfulness numeric hardening.** The deterministic faithfulness metric is *not*
pure bag-of-tokens overlap: for any answer that asserts numbers, faithfulness is
capped by **numeric fidelity** — the fraction of the answer's numeric literals
present in the evidence (matching across the `%` boundary, e.g. `40` ~ `40 %`). A
wrong-relationship figure that shares every other word with the evidence therefore
scores LOW, not high. See `_numeric_fidelity` in
`backend/app/reasoning/eval_metrics.py` and
`test_wrong_number_is_caught_by_numeric_fidelity`.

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
(`eval/fixtures/recorded_generation_v0.2.json`) with the deterministic scorer and
floor-checks each per-slice generation metric against `gate.GENERATION_FLOORS`
(the "Generation gate" table above). Hermetic — no live LLM.

The gate logic lives in `eval/gate.py` and is shared verbatim by both the CLI
(`--gate`) and the pytest test (`pytest -k regression`,
`backend/tests/test_eval_regression.py`), so they can never diverge. The pytest
suite additionally includes **seeded-regression proofs** that assert the gates
actually bite: a wrong-content (nonempty-but-wrong-page) retriever and an
empty-output retriever both FAIL the retrieval gate; a dropped-citation and a
corrupted-number fixture both FAIL the generation gate.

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
