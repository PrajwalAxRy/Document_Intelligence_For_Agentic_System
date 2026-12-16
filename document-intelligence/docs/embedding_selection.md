# Embedding Model Selection

> 📚 **New here?** This is a deep-reference doc. For orientation, start with the
> [documentation index](00_README.md) and the beginner suite (docs 01–06). The
> concept behind this decision is explained in
> [01 · Vector Embeddings](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#35-vector-embeddings)
> and the trade-off in
> [02 · API cost vs local models](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md#42-api-cost-vs-local-models).

**Decision:** `openai/text-embedding-3-large` (primary), `voyageai/voyage-finance-2` (challenger)

## Status

**Pending bake-off results on the labeled RHP golden set** — this remains an open
item awaiting live API keys (see `to_do_user.md`). The candidate table and criteria
below are decided; the results table at the bottom is a fill-in-the-blanks record to
complete after running the bake-off.

> The authoritative, enforced retrieval thresholds live in
> [`eval_thresholds.md`](eval_thresholds.md); the "Baseline Thresholds" section
> below is a summary of the Phase-3 gate for embedding-selection context — defer to
> `eval_thresholds.md` if the two ever differ.

Run the bake-off with live API keys before the Milestone 3.6 gate:

```bash
python eval/embedding_bakeoff.py --docs eval/sample_docs
```

The report is written to `eval/reports/embedding_bakeoff.json`.

## Candidates Evaluated

| Model | Provider | Dimension | Notes |
|---|---|---|---|
| `text-embedding-3-large` | OpenAI | 3072 | MTEB leader; strong on general English |
| `voyage-finance-2` | Voyage AI | 1024 | Finance-tuned; strong on regulatory/financial text |

## Selection Criteria

- **Primary metric:** Recall@5 on the labeled golden set (not MTEB rank)
- **Secondary metric:** MRR@5 on the same set
- **Tie-break:** Cost per million tokens (lower is better)

## Baseline Thresholds (Phase 3 regression gate)

The retrieval regression gate (`pytest -k retrieval_gate`) enforces:

| Metric | Minimum |
|---|---|
| BM25 Recall@5 | > 0.0 on the golden set (structural gate) |
| Dense Recall@5 | Recorded after bake-off; CI fails if it drops below baseline |
| Hybrid MRR@5 | Recorded after bake-off; CI fails if it drops below baseline |

## Instructions for Updating This Document

After running `python eval/embedding_bakeoff.py`:

1. Copy the `recommended` and metric values from `eval/reports/embedding_bakeoff.json`.
2. Update the table below with the actual numbers.
3. Set `EMBEDDING_PROVIDER` and model in `.env` to match the winner.
4. Commit this file: `docs: record embedding model selection with bake-off numbers`.

## Bake-Off Results (fill in after running)

| Model | Recall@5 | MRR@5 | Selected |
|---|---|---|---|
| `text-embedding-3-large` | TBD | TBD | |
| `voyage-finance-2` | TBD | TBD | |

**Selected model:** TBD

**Rationale:** TBD — fill in after bake-off.
