# Executive Summary — RHP Document Intelligence System

**One-line:** Build an internal, auditable analyst tool that (A) generates faithful, cited summaries of a
500-page Red Herring Prospectus and (B) lets analysts chat with the document using retrieval, web search, and a
calculator — with **every answer traceable to a page/section**.

---

## The Ask

An internal, low-volume, **quality-first** system (cloud APIs permitted) where correctness, numeric fidelity,
and auditability matter far more than latency or cost.

## The Recommendation

Not a basic RAG chatbot. Build a **structure-aware, hybrid-retrieval + reranking, agentic document-intelligence
pipeline** with a dedicated **numeric-fidelity layer** and a real **evaluation/guardrail harness** — plus a
*lightweight* entity/cross-reference layer (not a full knowledge graph).

## What Changed vs. the Initial Design (Draft1 → Draft2)

| Decision | Change | Why (evidence) |
|---|---|---|
| Ranking | **Add a cross-encoder reranker** after RRF fusion | Reranker alone: **+17pp MRR@3 / +12pp Recall@5** on financial QA (arXiv:2604.01733) |
| Sparse search | **Promote BM25 to co-primary** | BM25 beats dense retrieval on financial docs on all metrics except Recall@20 (arXiv:2604.01733) |
| HyDE | **Off by default** | Fabricates plausible-but-wrong numbers; underperforms plain dense (arXiv:2604.01733) |
| Knowledge graph | **Right-size to entity/cross-ref layer** | Full GraphRAG costs more, mainly helps multi-hop; overkill for one doc (arXiv:2502.11371) |
| Summarization | **Hierarchical + faithfulness-biased** | LLMs hallucinate about the *middle* of long docs (U-shaped bias, NAACL 2025) |
| Numbers | **NEW numeric-fidelity layer** (table-QA + calculator) | LLMs can't reliably free-hand financial numbers |
| Quality | **NEW eval + guardrail harness** | The actual demo→production gap; no way to catch regressions otherwise |

## Why It Matters

- **Trust:** every claim cites a page/section span or URL; "I don't know" is a valid answer, not a guess.
- **Correctness:** table extraction is *still error-prone even for frontier models* (arXiv:2603.18652) — a
  validation gate and numeric checks stop mis-parsed cells from corrupting answers.
- **Defensibility:** golden-set evaluation, a calibrated multi-judge panel, regression tests, and
  human-in-the-loop review make quality measurable and repeatable.

## Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Mis-parsed financial tables | Parser bake-off on labeled RHP pages + automated Parse QA gate + fallback parser |
| Wrong numbers in answers | Numeric-fidelity layer: table-QA on structured cells, calculator, reconciliation checks |
| Cross-document synthesis is weak (0.31–0.44 vs 0.84–0.91 single-doc) | Lean on agent planning + hierarchical summaries; surface synthesis confidence |
| Unverifiable / hallucinated claims | Citation enforcement + two-phase grounding acceptance + "I don't know" |
| Silent quality regressions on any change | Golden-set regression tests in CI + online monitoring |

## Bottom Line

More disciplined than a standard RAG stack, but for a dense financial document like an RHP it delivers the
**accuracy, numeric correctness, traceability, and defensibility** a production analyst tool requires. See
`Draft2.md` for the full architecture and `Build_Plan.md` for the phased rollout.
