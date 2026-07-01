# Phased Build Plan — RHP Document Intelligence System

**Goal:** ship an auditable, quality-first analyst tool incrementally, proving quality at each phase before
adding complexity. Each phase ends with a **gate** — measurable criteria that must pass before proceeding.

**Guiding principle:** build the evaluation harness *early* (Phase 0–1), not last. You cannot make quality
decisions (parser choice, embedding model, reranker on/off, HyDE on/off) without a golden set to measure them
against.

---

## Phase 0 — Foundations & Evaluation Scaffold

**Objective:** stand up the ground truth you'll measure everything against.

- Collect 3–5 representative RHPs; select ~15–25 pages covering dense tables, multi-column risk factors,
  footnotes, and restated financials.
- Build the **golden evaluation set**: labeled Q&A across factual lookup, table/numeric, cross-section
  synthesis, and "not in document" — each with the **correct source span**. Target ~200+ items/slice for
  high-risk categories.
- Stand up minimal experiment tracking (dataset versioning, run logging).

**Gate:** golden set reviewed and signed off by an analyst; eval runner executes end-to-end on a stub pipeline.

---

## Phase 1 — Parsing + Parse QA Gate

**Objective:** get trustworthy structure out of the PDF.

- **Parser bake-off** on the labeled pages: Mistral OCR (`mistral-ocr-4-0`), Gemini 3 Pro/Flash, LlamaParse
  Agentic, Docling, (optionally Reducto/Azure/Textract). Score table-cell accuracy, reading order, footnote
  linkage.
- Select **primary + fallback**; store multi-representation output (Markdown, JSON, tables, bboxes, OCR
  confidence, reading order).
- Build the **Parse QA gate**: table arithmetic reconciliation, coverage checks, confidence thresholds,
  primary-vs-fallback diff for review.

**Gate:** primary parser meets table-accuracy threshold on the labeled set; QA gate flags known-bad pages.

---

## Phase 2 — Baseline Retrieval (Chat MVP)

**Objective:** a working, cited chat over one RHP — deliberately simple.

- Structure-aware chunking with rich metadata + provenance (`page`, `section`, `parent`, `doc_version`,
  `parser`, bbox).
- Indexes: **dense + BM25**; fuse with **RRF**.
- **Embedding model selection** using the golden set (one strong general + one finance-tuned; do *not* pick
  from MTEB rank alone).
- Basic agent with `search_semantic`, `search_bm25`, `retrieve_page`; **citation enforcement** on every claim.

**Gate:** retrieval metrics (context precision/recall, MRR@k) beat a dense-only baseline; 100% of answers carry
valid citations.

---

## Phase 3 — Retrieval Quality: Reranker + Expansion

**Objective:** the biggest measured quality jump.

- Add **cross-encoder reranker** after RRF (e.g. Cohere Rerank 3.5 or open cross-encoder).
- Add **parent expansion**, **table expansion** (whole table, not row), **cross-reference following**.
- Add structural layer (Stage 2 tree + reference edges) to power expansion.
- Keep **HyDE off**; A/B it behind a flag only if a query slice shows benefit.

**Gate:** reranked pipeline shows material gain (target ~+10pp Recall@5 / MRR@3) over Phase 2 on the golden set.

---

## Phase 4 — Numeric-Fidelity Layer

**Objective:** stop wrong numbers — the highest-severity failure for a financial tool.

- **Table-QA** against structured, arithmetic-checked cells (not prose).
- **Calculator tool** for all arithmetic (ratios, growth, dilution, totals).
- **Unit/period/scale guards** (₹ lakh vs crore vs mn; fiscal periods) + reconciliation checks.

**Gate:** numeric slice of the golden set hits its accuracy target; no arithmetic performed by free-hand
generation.

---

## Phase 5 — Summarization (Part A)

**Objective:** faithful hierarchical summaries.

- Hierarchical summaries: section → chapter → document, with drill-back to sources.
- **Faithfulness-biased** prompting; explicit "omitted for space" over loose paraphrase.
- Grounding + citation on every summary claim.

**Gate:** faithfulness/groundedness score on summaries meets target; analyst spot-review passes.

---

## Phase 6 — Guardrails, Judge Panel & Web Search

**Objective:** production-grade trust and the full toolset.

- **Two-phase grounding acceptance** (fulfills request → fully grounded) + first-class **"I don't know"**.
- **LLM-as-judge panel (≥3 models)**, prompt validated against human labels; treat scores as calibrated, not
  absolute.
- Add **web search** as a *distinct, cited source class* (never silently overrides document facts).
- Tool-call budget + loop guard.

**Gate:** judge panel aligned with human labels on a held-out set; web vs. document sources clearly separated.

---

## Phase 7 — Productionize: Observability, HITL & Ops

**Objective:** operate and maintain it.

- **Regression tests in CI** on every change (parser, embeddings, prompts, model).
- **Online monitoring:** citation-coverage rate, "I don't know" rate, flagged-numeric rate, analyst feedback.
- **Human-in-the-loop review** for published summaries and high-stakes Q&A; capture edits as new golden labels.
- **Ops hygiene:** document versioning/reprocessing, PII/access control + audit logs, caching (parses,
  embeddings, summaries), reproducibility (pin model/parser/prompt versions per answer).

**Gate:** regression suite green; monitoring dashboards live; HITL loop feeding the golden set.

---

## Phase 8 (Optional) — Graph Escalation

**Objective:** only if the data demands it.

- Instrument chat logs for genuinely **multi-hop** queries (cross-subsidiary/related-party/litigation chains).
- If that demand is real and sustained, invest in a proper knowledge graph for multi-hop reasoning.

**Gate:** logged evidence of multi-hop demand + a measured lift from graph traversal on those queries.

---

## Sequencing Rationale

| Priority | Phases | Why first |
|---|---|---|
| **Must-have core** | 0 → 4 | Eval scaffold, trustworthy parsing, cited retrieval, reranker, correct numbers |
| **Product completeness** | 5 → 6 | Summaries + full guardrails/tools |
| **Production readiness** | 7 | Can't operate/maintain without it |
| **Conditional** | 8 | Only if usage data justifies the cost |

**Do not skip Phase 0.** Every later quality decision depends on having a golden set to measure against.

---

## Cost & Effort Estimates

**Assumptions & caveats:** rough order-of-magnitude only; assumes 1–2 engineers with RAG experience.
*Build effort* is calendar weeks of engineering. *Human-label effort* is analyst time (the real bottleneck in
Phases 0/5/7). *Run cost* is qualitative (Low/Med/High) — actual spend is modest given low volume and cloud
APIs; the dominant recurring costs are OCR/parsing per page and reranker/LLM calls per query. Revise once the
parser bake-off (Phase 1) fixes per-page pricing.

| Phase | Build effort | Analyst/label effort | Recurring run cost | Main cost driver |
|---|---|---|---|---|
| 0 — Foundations & eval scaffold | 1–2 wks | **High** (build golden set) | — | Analyst labeling time |
| 1 — Parsing + QA gate | 2–3 wks | Med (verify parse ground truth) | **Med–High** | OCR/parse per page; fallback re-parse |
| 2 — Baseline retrieval (chat MVP) | 2–3 wks | Low | Low | Embeddings (one-time) + LLM per query |
| 3 — Reranker + expansion | 1–2 wks | Low | **Med** | Reranker call per query |
| 4 — Numeric-fidelity layer | 2–3 wks | Med (numeric golden slice) | Low | Extra tool/LLM calls |
| 5 — Summarization (Part A) | 2–3 wks | Med (faithfulness review) | **Med** | Long-context LLM calls |
| 6 — Guardrails, judge panel, web | 2–3 wks | Med (judge calibration labels) | **Med–High** | 3-model judge panel + web search |
| 7 — Observability, HITL, ops | 2–4 wks | Ongoing (HITL review) | Low | Monitoring infra; caching *reduces* cost |
| 8 — Graph escalation (optional) | 3–5 wks | Med | **Med–High** | Graph construction + storage |

**Indicative totals for the must-have core (Phases 0–4):** ~8–13 engineer-weeks + concentrated analyst
labeling in Phase 0.
**Full product through production (Phases 0–7):** ~14–23 engineer-weeks.
**Phase 8** is additive and only undertaken if usage data justifies it.

**Cost-control levers (all cheap at low volume):** cache parses, embeddings, and section summaries; reserve the
3-model judge panel for offline eval + high-stakes answers (use a single judge inline); pin model/parser
versions to avoid surprise re-processing.
