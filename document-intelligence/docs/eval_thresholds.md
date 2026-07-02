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

## Thresholds by slice

Thresholds are deliberately **conservative** for the current single-document
fixture (`tiger.txt`) and its coarse paragraph-based chunking. They should be
re-tightened once the production parser + chunker + real reranked retrieval are
wired into the harness (the retrieval pipeline here uses BM25-only fallback and
the agent pipeline degrades to abstention without a live LLM key).

### Retrieval (applies to `retrieval` and `agent` pipelines)

| Slice | recall@5 | precision@5 | MRR@5 |
|---|---|---|---|
| factual | ≥ 0.75 | ≥ 0.15 | ≥ 0.50 |
| table | ≥ 0.70 | ≥ 0.15 | ≥ 0.45 |
| synthesis | ≥ 0.65 | ≥ 0.10 | ≥ 0.40 |
| not_in_doc | n/a (no gold spans) | n/a | n/a |

Precision floors are low because k=5 with single-gold-page items caps precision
structurally; recall and MRR are the meaningful retrieval signals here.

### Generation (applies to the `agent` pipeline; requires a live LLM to be meaningful)

| Slice | faithfulness | answer_relevance | context_recall | citation_correctness |
|---|---|---|---|---|
| factual | ≥ 0.80 | ≥ 0.60 | ≥ 0.75 | ≥ 0.80 |
| table | ≥ 0.80 | ≥ 0.55 | ≥ 0.70 | ≥ 0.80 |
| synthesis | ≥ 0.70 | ≥ 0.45 | ≥ 0.65 | ≥ 0.70 |
| not_in_doc | ≥ 0.90 (correct-abstention rate) | ≥ 0.90 | n/a | ≥ 0.90 |

For `not_in_doc`, the generation metrics collapse to a single signal: the model
must **abstain**. `faithfulness`/`answer_relevance`/`citation_correctness` are all
`1.0` iff the item was correctly abstained, `0.0` otherwise, so the ≥ 0.90 floors
mean "at least 90% of not-in-doc items were correctly abstained."

## CI note (hermetic default)

In CI there is **no LLM key and no Qdrant**, so the `agent` pipeline abstains on
answerable items and the `retrieval` pipeline runs BM25-only. Under those
conditions the *generation* thresholds above are **not** enforced — only the
harness-completes-end-to-end and retrieval-thresholds checks apply. The
generation gate is enforced in the nightly/offline job (M6.3) where a live key is
available, or against recorded fixtures. This keeps the PR gate fast and green
while still protecting generation quality out of band.

## The regression gate (Milestone 6.3)

The retrieval thresholds above are enforced automatically by the **regression
gate** on every push/PR:

```bash
python eval/run_eval.py --pipeline retrieval --gate
```

This runs the hermetic BM25-degrade retrieval eval over golden v0.2 with the
deterministic scorer, then compares each per-slice + overall retrieval metric
against **two** references and **exits non-zero** if either is breached:

1. **Committed baseline** — `eval/baselines/retrieval_baseline.json` captures the
   current hermetic numbers. A metric may not drop more than `tolerance` (default
   `0.05`) below its baseline value, catching silent drift even while still above
   the floor.
2. **Documented floors** — the per-slice recall@5 / precision@5 / MRR@5 minimums
   in the "Retrieval" table above (mirrored in `gate.RETRIEVAL_FLOORS`).

`not_in_doc` has no gold spans, so its retrieval metrics are null and not gated.
The gate logic lives in `eval/gate.py` and is shared verbatim by both the CLI
(`--gate`) and the pytest test (`pytest -k regression`,
`backend/tests/test_eval_regression.py`), so they can never diverge. The pytest
suite additionally includes a **seeded-regression proof**: a deliberately
degraded retriever is run through the same gate and the test asserts the gate
FAILS — proving the gate actually bites.

The CI workflow (`.github/workflows/ci.yml`, `lint-and-test` job) invokes the
gate as an `Eval regression gate` step after the test step; a breach fails the
build. Because it is BM25-only and index-cached, the step runs in well under a
minute.

To move the baseline after an **intentional, reviewed** quality change:

```bash
python eval/run_eval.py --pipeline retrieval --update-baseline
```

This re-captures the numbers while preserving the tolerance and comments; commit
the diff so the change is auditable.
