# Document Intelligence Pipeline for a 500-Page Startup RHP — v2 (Production, Quality-First)

> **What changed from Draft1 and why.** Draft1 is a strong architecture. This revision keeps its spine
> (high-fidelity parsing → structural understanding → hierarchical chunking → hybrid retrieval → agentic
> reasoning) and hardens it into something you can put in front of analysts and *defend every answer*.
> The four biggest changes, each backed by 2025–2026 evidence, are:
>
> 1. **Add a cross-encoder reranker after fusion.** RRF alone is not enough. On a text-and-table financial
>    QA benchmark, a two-stage pipeline (hybrid retrieval + neural reranker) hit Recall@5 0.816 / MRR@3 0.605;
>    the reranker *alone* added **+17.2pp MRR@3 and +12.1pp Recall@5** over unreranked hybrid.
>    *(T2-RAGBench, arXiv:2604.01733, EACL 2026.)*
> 2. **Demote HyDE.** On financial text-and-table docs HyDE **consistently underperforms** plain dense
>    retrieval (Recall@5 0.544 vs 0.587) because LLM-generated pseudo-documents fabricate plausible-but-wrong
>    numbers and inject noise. Keep it behind a flag, off by default. *(arXiv:2604.01733.)*
> 3. **Right-size the graph.** Full GraphRAG has materially higher construction cost, latency, and storage,
>    and mainly helps *multi-hop reasoning*; plain RAG wins on single-hop factual lookups, and below ~100K
>    documents better chunking/embeddings/reranking is the correct fix rather than a heavy KG.
>    *(arXiv:2502.11371; practitioner threshold analysis.)* For a single RHP we build a **lightweight entity +
>    cross-reference layer**, not a full knowledge-graph platform.
> 4. **Add the two layers Draft1 was missing entirely: an evaluation/guardrail harness and a numeric-fidelity
>    layer.** These are non-negotiable for an auditable financial tool (details in Stages 9–11).

---

## 0. Scope, Assumptions, and Design Priorities

**Deployment context (drives every trade-off below):** internal analyst tool, low volume, **quality ≫
latency/cost**, cloud LLM/OCR APIs permitted, and **every answer must be auditable with page/section-level
citations**. Optimize for correctness, traceability, and reviewability — not throughput.

**Two products on one substrate:**

- **Part A — Summarization:** a faithful, hierarchical executive/section summary of the RHP.
- **Part B — Chat:** an agent that answers questions over the RHP with retrieval + web search + calculator,
  every claim grounded and cited.

Both sit on the same parsed, indexed representation. The hard part is not the LLM; it is **parsing fidelity,
retrieval quality, numeric correctness, and provable grounding.**

---

# High-Level Architecture

```text
                        ┌──────────────────────┐
                        │      PDF (500p)      │
                        └──────────┬───────────┘
                                   │
                    Stage 1: Document Reconstruction  ──►  [Parse QA gate]
                                   │
        Markdown · Structured JSON · Tables · Page Images · BBoxes · OCR confidence
                                   │
                    Stage 2: Structural Understanding (sections, refs, tables, footnotes)
                                   │
                    Stage 3: Entity + Cross-Reference Layer (lightweight graph)
                                   │
                    Stage 4: Structure-Aware Chunking + Hierarchical Summaries
                                   │
                    Stage 5: Indexing (Dense + BM25 + Parent + Entity + Page)
                                   │
                    Stage 6: Hybrid Retrieval → RRF Fusion → **Reranker**  ◄── NEW
                                   │
        ┌──────────────── Part A ─────────────────┐   ┌──────────────── Part B ─────────────┐
        │ Stage 8a: Hierarchical Summarization    │   │ Stage 7: Agentic Orchestration       │
        │ (section → chapter → document)          │   │ (tools: retrieve, tables, refs,      │
        │                                         │   │  entity, page, web, calculator)      │
        └──────────────────┬──────────────────────┘   └──────────────────┬───────────────────┘
                           │                                              │
                    Stage 10: Numeric-Fidelity Layer (table-QA, calc, unit/period checks)  ◄── NEW
                           │                                              │
                    Stage 9: Grounding & Verification (citation enforcement, "I don't know")
                           │
                    Stage 11: Evaluation + Observability harness (offline golden set + online)  ◄── NEW
                           │
              Executive Summary · Due Diligence · Cited Q&A · Reports
```

---

# Stage 1: Document Reconstruction

Still the most important stage: if the parser loses structure, no downstream algorithm recovers it. This is
especially acute for RHPs, which are table-dense.

**Reality check on parsing (2026):** *accurate table extraction from PDFs is not a solved problem.* On a
451-table benchmark, even the top-scoring Gemini 3 models exhibited errors on manual inspection — misaligned
spanning cells, altered values, incorrect header-cell associations. *(arXiv:2603.18652.)* This is exactly the
failure mode that silently corrupts financial answers, so **treat parser output as untrusted until validated.**

**Recommended stack (evaluate on YOUR documents before committing):**

- **Candidates to bench-off:** Mistral OCR (current model `mistral-ocr-4-0`, released 2026-06-23), Gemini 3
  Pro/Flash vision parsing (top table scores on recent benchmarks), LlamaParse Agentic (highest overall on
  LlamaIndex's ParseBench 2026 at ~84.9%, the only method competitive across all five dimensions), Docling,
  Reducto, Azure Document Intelligence, AWS Textract.
- **Selection method:** don't pick from leaderboards alone. Assemble ~15–25 representative RHP pages (dense
  financial tables, multi-column risk factors, footnotes, restated financials) with **human-verified ground
  truth**, and score candidates on table-cell accuracy, reading order, and footnote linkage. Pick primary +
  fallback from *your* results.
- **Primary + fallback + arbitration:** run a primary parser; on low OCR confidence or failed structural
  checks, re-parse with a second engine and flag the page for review.

**Store multiple representations (unchanged from Draft1, correct):** Markdown, structured JSON, bounding
boxes, table objects, figure metadata, page coordinates, OCR confidence, reading order. Markdown is one *view*,
not the canonical form.

### NEW — Parse QA Gate (blocks bad parses from poisoning everything downstream)

Automated post-parse validation before indexing:

- **Table integrity:** every numeric table's rows/columns reconcile (subtotals sum to totals; balance-sheet
  identities hold; "% of total" columns sum to ~100%). Flag cells that break arithmetic.
- **Coverage:** page count matches; no empty/garbled pages; reading order monotonic.
- **Confidence thresholds:** pages below an OCR-confidence floor are queued for the second parser or human
  review.
- **Cross-check:** for a sample, diff primary vs fallback parser; large divergences → human review.

**Why this matters:** for an auditable tool, a wrong number sourced from a mis-parsed cell is worse than "I
don't know." The gate is cheap insurance at low volume.

---

# Stage 2: Structural Understanding

Unchanged intent from Draft1 (this is where most RAG stops and yours should begin), with one clarification:
build the **document tree + reference edges** here (Document → Chapter → Section → Paragraph/Table/Footnote,
plus `references / continued_on / defines / belongs_to / cites` edges). This is lightweight, deterministic,
and high-value — it powers parent expansion and cross-reference following.

```text
Revenue ──references──► Note 14 ──contains──► Revenue Recognition Policy
```

Keep this layer. It is not "GraphRAG"; it is document structure, and it is cheap and reliable.

---

# Stage 3: Entity + Cross-Reference Layer (right-sized, not a full KG)

Draft1 proposed a full knowledge graph. **Revised recommendation:** build a *lightweight* entity and
cross-reference layer, and treat a heavy graph database as an optional, later add-on.

**Rationale from the research:** RAG and GraphRAG are **complementary, not one-better-than-the-other** — plain
RAG wins on single-hop, detail-oriented factual queries (the majority of RHP questions: "what is FY24 revenue,"
"who are the promoters"); GraphRAG helps on **multi-hop, reasoning-intensive** queries. But GraphRAG adds
materially higher indexing time, retrieval latency, and storage, and is sensitive to graph-construction quality.
Below ~100K documents, the correct fix is better chunking/embeddings/reranking, not a graph platform.
*(arXiv:2502.11371 + practitioner threshold analysis.)*

**So:** for a *single* 500-page document, extract entities (companies, directors, investors, subsidiaries,
competitors, laws, financial metrics, risks, products, locations, dates, contracts, shareholding) and store
them as structured metadata + a small relationship table. This answers "which investors have board seats?"
via entity lookup + cross-reference — without standing up and maintaining a full KG.

**Escalation trigger:** if analysts routinely ask genuinely multi-hop questions ("trace this related-party
transaction across the subsidiary chain and litigation"), *then* invest in a proper graph. Instrument the
chat logs (Stage 11) to detect this demand rather than assuming it up front.

---

# Stage 4: Structure-Aware Chunking + Hierarchical Summaries

Unchanged and correct: chunk by document structure, not fixed size; attach rich metadata; keep tables whole.

```json
{
  "page": 217,
  "section": "Risk Factors",
  "parent": "Legal Proceedings",
  "entities": ["SEBI", "Income Tax Department"],
  "references": ["Note 18"],
  "content_type": "paragraph",
  "doc_version": "rhp_2026_v1",
  "parser": "mistral-ocr-4-0"
}
```

Two additions:

- **Table chunks carry a serialized, arithmetic-checked table object** (not just Markdown), so the numeric
  layer (Stage 10) can compute against real cells.
- **Provenance metadata** (`doc_version`, `parser`, `page`, bounding box) on every chunk — this is what makes
  citations *traceable to a coordinate on a page*, which auditability requires.

Build hierarchical summaries (paragraph → section → chapter → document) for coarse-to-fine retrieval and for
Part A.

---

# Stage 5: Indexing

Maintain parallel indexes. **Elevate the sparse index from "also useful" to "co-primary."**

- **Dense vector index** — semantic retrieval. **Do not choose the embedding model from the MTEB
  leaderboard**: general-purpose benchmark rank has *limited correlation* with financial-domain performance
  (FinMTEB, arXiv:2502.10990, EMNLP 2025). Domain-adapted models generally beat general ones *of the same
  tier*, but a much stronger general model (e.g. a top current general embedder) can beat an older
  finance-specific one. **Action:** shortlist 2–3 (one strong general, one finance-tuned) and pick using your
  own labeled RHP query set (Stage 11). Note vendor benchmark numbers (e.g. voyage-finance-2 marketing figures)
  are directional at best — two such claims failed adversarial fact-checking as non-credible marketing.
- **Sparse index (BM25)** — **critical for RHPs, not optional.** On the T2-RAGBench financial benchmark, BM25
  *outperformed* dense retrieval (text-embedding-3-large) on every metric except Recall@20
  *(arXiv:2604.01733)*. RHP queries are full of exact tokens — regulation numbers, section IDs, ISINs, dates,
  percentages, legal references — where lexical match dominates.
- **Parent index** — map child chunks to enclosing sections for parent expansion.
- **Entity/cross-reference index** — from Stage 3.
- **Page index** — page-level mapping for citations and visual references.

---

# Stage 6: Hybrid Retrieval → Fusion → Reranking

The single most impactful upgrade over Draft1: **add a reranking stage after fusion.**

**Pipeline:**

1. **Query rewriting / multi-query** — expand the user question into several formulations. *(Keep.)*
2. **Dense search** — semantic recall.
3. **Sparse search (BM25)** — exact lexical recall (co-primary, see Stage 5).
4. **Reciprocal Rank Fusion (RRF)** — robustly merge dense + sparse (+ entity) result lists. *(Keep — but it
   is the fusion step, not the final ranker.)*
5. **NEW — Cross-encoder reranker** over the fused candidate pool (e.g. Cohere Rerank 3.5 or an open
   cross-encoder). This is where the measured gains come from: **+17.2pp MRR@3 / +12.1pp Recall@5** over
   unreranked hybrid on financial text-and-table QA *(arXiv:2604.01733)*; corroborated on AI-FinanceQA.
6. **Parent expansion** — expand a matched paragraph to its section when helpful. *(Keep.)*
7. **Table expansion** — return the whole table, not the matched row. *(Keep — essential for financials.)*
8. **Cross-reference expansion** — follow "See Note 24" edges from Stage 2. *(Keep.)*

**Demoted:**

- **HyDE — off by default.** On financial text-and-table retrieval it *consistently underperforms* plain dense
  retrieval because generated pseudo-documents fabricate plausible-but-wrong numbers and add noise
  *(arXiv:2604.01733)*. Keep it behind a feature flag for purely abstract/conceptual queries only, and prove
  it helps on your eval set before enabling.

**Known ceiling to design around:** SOTA financial RAG scores 0.84–0.91 on single-document factual extraction
but collapses to ~0.31–0.44 on **cross-document synthesis** *(FinNLP 2025)*. For questions that require
combining many sections (e.g. a full risk profile), lean on the agent's *planning + hierarchical summaries*,
not a single retrieval call — and be honest in the UI about synthesis confidence.

---

# Stage 7: Agentic Orchestration (Part B — Chat)

Give the LLM specialized tools and let it plan, rather than issuing one search. *(Draft1's design is good.)*

```text
search_semantic()   search_bm25()      search_tables()
follow_reference()  find_entity()      retrieve_page()
web_search()        calculate()        summarize_section()
```

Additions for production quality:

- **Web search is a distinct, cited source class.** RHP content and web content must be visibly separated in
  answers ("per the RHP, p.212" vs "per SEBI circular dated …, [url]"). Never let web results silently
  override document facts; prefer the document for anything stated in it.
- **Tool-call budget + loop guard** to prevent runaway agent loops.
- **Deterministic tools for deterministic work.** Any arithmetic goes through `calculate()` / the numeric layer
  (Stage 10), never free-hand token generation.
- **Every tool result carries provenance** (page, section, bbox, or URL) so the final answer can cite it.

---

# Stage 8: Reasoning + Summarization

## 8a. Long-Context Reasoning (Part B)

Organize retrieved evidence explicitly (executive summary → relevant sections → tables → footnotes → cross
references → evidence → reasoning) rather than dumping everything in one prompt. *(Keep.)*

## 8b. Hierarchical Summarization (Part A)

Build summaries bottom-up: section → chapter → document, with drill-back to sources. *(Keep — and now
evidence-backed.)*

**Why hierarchical, specifically:** long-form summarization shows a **U-shaped positional bias** — LLMs
summarize the beginning and end of a long document faithfully but **hallucinate more about the middle**, and
faithfulness degrades as input length grows *(NAACL 2025)*. Summarizing section-by-section keeps each input
short and evenly attended, then composing summaries sidesteps the middle-of-document blind spot.

**Manage the faithfulness↔informativeness trade-off** *(ACL 2025 findings)*: for a financial/legal audience,
bias prompts and selection toward **faithfulness** (no unsupported claims) over comprehensiveness, and make
"omitted for space" explicit rather than paraphrasing loosely.

---

# Stage 9: Grounding & Verification (auditability core)

Every substantive claim — in a summary or a chat answer — must be traceable to a source span.

- **Citation enforcement:** each claim carries `(page, section, [bbox])` or a web URL. A post-generation check
  verifies that cited spans were actually retrieved and support the claim; unsupported claims are dropped or
  re-retrieved.
- **Two-phase acceptance (adapted from FACTS Grounding, arXiv:2501.03200):** (1) disqualify a response that
  doesn't actually address the request; (2) accept only if fully grounded in provided context.
- **"I don't know" is a first-class output.** If evidence is weak or absent, say so and stop — do not
  interpolate. This is safer and more trustworthy for analysts than a confident guess.
- **Confidence surfacing:** mark low-confidence / unverifiable statements explicitly.

---

# Stage 10: Numeric-Fidelity Layer (NEW — critical for financials)

LLMs are unreliable at generating precise numbers (the same weakness that sinks HyDE). For an RHP tool, numeric
errors are the highest-severity failure. Add a dedicated layer:

- **Table-QA over structured cells, not prose.** Numeric questions resolve against the arithmetic-checked table
  objects from Stage 1/4, not against Markdown or the model's memory.
- **Calculator tool for all arithmetic** (growth rates, ratios, dilution, totals). The model chooses the
  formula; the tool computes the value.
- **Unit/period/scale guards:** enforce consistency of currency, units (₹ lakh vs ₹ crore vs ₹ mn), and
  fiscal period; flag mismatches.
- **Reconciliation checks:** cross-foot totals and check standard identities before returning a number; on
  failure, cite the source cells and flag rather than emit a possibly-wrong figure.

---

# Stage 11: Evaluation, Guardrails & Observability (NEW — the layer that makes it "production")

Draft1 had verification of individual answers (good) but no *system-level* evaluation. Without this you cannot
know if a parser swap, prompt change, or model upgrade improved or regressed quality.

**Golden evaluation set.**

- Build a labeled set of representative RHP questions (factual lookups, table/numeric, cross-section synthesis,
  "not in document") with human-verified answers *and* the correct source spans.
- **Size it for statistical signal:** for ~80% expected pass rate at 5% margin / 95% confidence, plan ~246
  items per slice; upsize high-risk categories (numeric, legal). *(Golden-dataset sizing guidance.)*

**Component-level metrics (evaluate retrieval and generation separately** so you can localize failures —
bad retrieval vs. model hallucination — *EvidentlyAI*):

- *Retrieval:* context precision / recall, hit-rate, MRR@k on the golden set.
- *Generation:* **faithfulness/groundedness**, answer relevance, citation correctness (RAGAS-style).

**LLM-as-judge — use, but don't over-trust:**

- Zero-shot LLM judges detect hallucination only modestly (balanced accuracy <78% on hard benchmarks like
  FaithBench) — so **calibrate the judge against human labels**, and use a **panel of ≥3 judge models** to
  reduce self-preference bias (both practices from FACTS Grounding, arXiv:2501.03200). **Validate the judge
  prompt** against a human-labeled held-out set before trusting scores.
- Keep a human in the loop for high-stakes outputs (see below).

**Regression testing & monitoring:**

- Run the golden set on every change (parser, embeddings, prompts, model) → block regressions in CI.
- Online: log retrievals, citations, tool calls, confidence, and analyst feedback (thumbs/edits). Track
  citation-coverage rate, "I don't know" rate, and flagged-numeric rate over time.

**Human-in-the-loop review:**

- For the *published* executive summary and any high-stakes Q&A, route through analyst review with the source
  spans shown inline for one-click verification. Capture edits as new golden-set labels (a virtuous loop).

---

# Stage 12: Operational Concerns (NEW — production hygiene)

Small but mandatory for a real deployment:

- **Versioning & reprocessing:** RHPs get amended (addenda/updated RHPs). Version every document, tie every
  index and citation to a `doc_version`, and support clean reprocessing when the parser or chunker is upgraded.
- **Security / PII / access control:** RHP drafts can be confidential pre-listing. Enforce access controls,
  audit logs of who asked what, and a clear data-handling policy for what is sent to which cloud API (allowed
  here, but document it for compliance).
- **Cost controls & caching:** cache parses, embeddings, section summaries, and repeated retrievals; parsing +
  reranking are the main cost drivers. Low volume makes this easy, but caching also improves latency and
  reproducibility.
- **Reproducibility:** pin model/parser versions; store prompts and tool versions with each answer so an audit
  can reconstruct exactly how a claim was produced.

---

# Overall Recommendation

For a 500-page startup RHP built as an **internal, auditable, quality-first** analyst tool, build a
**hybrid-retrieval + reranking, structure-aware, agentic document-intelligence system** with a **numeric-fidelity
layer** and a **real evaluation/guardrail harness** — and a **lightweight** entity/cross-reference layer rather
than a full knowledge-graph platform.

**Core principles (updated):**

- **High-fidelity parsing** with a *validation gate* — because table extraction is still error-prone even for
  frontier models; select the parser on your own labeled RHP pages.
- **Sparse + dense retrieval as co-primaries, fused with RRF, then reranked** — the reranker is where the
  measured accuracy gains are; RRF alone is insufficient.
- **HyDE off by default; graph right-sized** — both are evidence-based demotions for this document type/scale.
- **Hierarchical, faithfulness-biased summarization** — to beat the U-shaped middle-of-document hallucination
  effect.
- **Numeric fidelity via table-QA + calculator** — never free-hand financial numbers.
- **Evidence-first, citation-enforced answers with "I don't know"** — every claim traceable to a page/section
  span or URL.
- **A golden-set eval harness, calibrated LLM-judge panel, regression tests, HITL review, and observability** —
  the difference between a demo and a production system.

This is more complex than a standard RAG stack, and more disciplined than Draft1, but for dense financial
documents like an RHP it delivers the accuracy, numeric correctness, traceability, and defensibility a
production analyst tool requires.

---

## Appendix: Evidence Base (adversarially verified, 2024–2026)

| # | Finding | Source |
|---|---------|--------|
| 1 | Table extraction from PDFs is not solved; even top Gemini 3 models make cell/value/header errors | arXiv:2603.18652 |
| 2 | Two-stage hybrid + reranker: Recall@5 0.816, MRR@3 0.605; reranker alone +17.2pp MRR@3 / +12.1pp Recall@5 | arXiv:2604.01733 (EACL 2026) |
| 3 | BM25 beats dense (text-embedding-3-large) on all metrics except Recall@20 on financial docs | arXiv:2604.01733 |
| 4 | HyDE consistently underperforms plain dense retrieval on financial text+table (fabricates numbers) | arXiv:2604.01733 |
| 5 | RAG vs GraphRAG complementary: RAG for single-hop factual, GraphRAG for multi-hop; GraphRAG costs more | arXiv:2502.11371 |
| 6 | Below ~100K docs, fix chunking/embeddings/reranking before adopting GraphRAG | practitioner threshold analysis |
| 7 | MTEB rank poorly predicts financial performance; domain-adapted models generally win (tier-dependent) | arXiv:2502.10990 (FinMTEB, EMNLP 2025) |
| 8 | Financial RAG: 0.84–0.91 single-doc factual but ~0.31–0.44 cross-document synthesis | FinNLP 2025 |
| 9 | U-shaped positional bias: LLMs hallucinate more about the middle of long documents; faithfulness drops with length | NAACL 2025 |
| 10 | Faithfulness↔informativeness trade-off in long-doc summarization | ACL 2025 findings |
| 11 | FACTS Grounding two-phase eval; 3-judge panel to cut self-bias; validate judge prompt vs human labels | arXiv:2501.03200 (DeepMind) |
| 12 | Zero-shot LLM-as-judge hallucination detection is modest (balanced acc <78% on FaithBench) | EMNLP 2025 industry |
| 13 | Golden set sizing: ~246 items/slice for 80% pass, 5% margin, 95% confidence | golden-dataset guidance |
| 14 | Evaluate retrieval and generation separately to localize failures | EvidentlyAI RAG eval |
| 15 | Mistral OCR current model is `mistral-ocr-4-0` (2026-06-23); OCR 3 = `mistral-ocr-2512` (2025-12-17) | mistral.ai/news |

*Killed by adversarial verification (excluded): voyage-finance-2 vendor-marketing absolute NDCG figures
(non-credible / single-source marketing).*
