# Architecture Diagram — RHP Document Intelligence System

Two views: a **build-time pipeline** (PDF → indexed knowledge) and a **query-time flow** (question → cited
answer). New/hardened components vs. the initial design are marked `◄── NEW`.

---

## 1. Build-Time Pipeline (Ingestion & Indexing)

```text
                         ┌────────────────────────┐
                         │       RHP PDF (500p)    │
                         └───────────┬────────────┘
                                     │
                  ┌──────────────────▼───────────────────┐
                  │  STAGE 1  Document Reconstruction     │
                  │  Primary parser + fallback            │
                  │  → Markdown · JSON · Tables · BBoxes   │
                  │    · OCR confidence · Reading order    │
                  └──────────────────┬───────────────────┘
                                     │
                  ┌──────────────────▼───────────────────┐
                  │  PARSE QA GATE                 ◄── NEW │
                  │  table arithmetic · coverage ·        │
                  │  confidence floor · primary/fallback  │
                  │  diff → flag pages for human review    │
                  └──────────────────┬───────────────────┘
                                     │
       ┌─────────────────────────────┼─────────────────────────────┐
       ▼                             ▼                             ▼
┌──────────────┐          ┌────────────────────┐        ┌──────────────────┐
│ STAGE 2      │          │ STAGE 3            │        │ STAGE 4          │
│ Structure    │          │ Entity + Cross-Ref │        │ Structure-Aware  │
│ tree + ref   │          │ layer (lightweight,│        │ Chunking +       │
│ edges        │          │ NOT full KG) ◄──NEW│        │ Hierarchical     │
│              │          │                    │        │ Summaries        │
└──────┬───────┘          └─────────┬──────────┘        └────────┬─────────┘
       │                            │                            │
       └────────────────────────────┼────────────────────────────┘
                                     │
                  ┌──────────────────▼───────────────────┐
                  │  STAGE 5  Indexing (parallel)         │
                  │  Dense vector · BM25 (co-primary) ·   │
                  │  Parent · Entity/Cross-ref · Page      │
                  └──────────────────┬───────────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │   Indexed Knowledge Base │
                        │   (provenance on every   │
                        │    chunk: page/section/  │
                        │    bbox/doc_version)     │
                        └─────────────────────────┘
```

---

## 2. Query-Time Flow (Retrieval → Cited Answer)

```text
                          ┌───────────────────────┐
                          │     User Question      │
                          └───────────┬───────────┘
                                      │
                    ┌─────────────────▼──────────────────┐
                    │  STAGE 7  Agent Orchestrator        │
                    │  plans tools; loop + budget guard   │
                    └─────────────────┬──────────────────┘
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
  ┌───────────────┐          ┌──────────────────┐        ┌────────────────┐
  │ STAGE 6       │          │ Deterministic     │        │ Web Search      │
  │ Retrieval:    │          │ tools:            │        │ (distinct CITED │
  │ Dense + BM25  │          │ calculate()       │        │ source class —  │
  │   ↓ RRF fuse  │          │ find_entity()     │        │ never overrides │
  │   ↓ RERANK ◄NEW│         │ follow_reference()│        │ doc facts)      │
  │   ↓ parent/   │          │ retrieve_page()   │        │                 │
  │   table/xref  │          │                   │        │                 │
  │   expansion   │          │                   │        │                 │
  │ (HyDE OFF)    │          │                   │        │                 │
  └───────┬───────┘          └─────────┬─────────┘        └────────┬───────┘
          └───────────────────────────┼───────────────────────────┘
                                      ▼
                    ┌──────────────────────────────────────┐
                    │  STAGE 10  Numeric-Fidelity Layer ◄NEW│
                    │  table-QA on cells · calculator ·      │
                    │  unit/period guards · reconciliation   │
                    └─────────────────┬────────────────────┘
                                      ▼
              ┌────────────────────────────────────────────────┐
              │  STAGE 8  Reasoning / Hierarchical Summarization │
              │  (Part B answer  |  Part A summary)              │
              │  faithfulness-biased; drill-back to sources      │
              └─────────────────┬──────────────────────────────┘
                                ▼
              ┌────────────────────────────────────────────────┐
              │  STAGE 9  Grounding & Verification               │
              │  citation enforcement · two-phase acceptance ·   │
              │  "I don't know" if evidence weak                 │
              └─────────────────┬──────────────────────────────┘
                                ▼
                    ┌──────────────────────────┐
                    │  Cited Answer / Summary   │
                    │  (page/section/URL on     │
                    │   every claim)            │
                    └──────────────────────────┘
```

---

## 3. Cross-Cutting Layer (wraps everything)

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  STAGE 11  Evaluation + Guardrails + Observability            ◄── NEW      │
│  • Golden set (offline)   • Retrieval vs generation metrics                │
│  • 3-model judge panel (calibrated vs human labels)                        │
│  • Regression tests in CI • Online monitoring • Human-in-the-loop review   │
├──────────────────────────────────────────────────────────────────────────┤
│  STAGE 12  Operational Concerns                               ◄── NEW      │
│  • Doc versioning / reprocessing  • PII / access control / audit logs      │
│  • Caching (parses, embeddings, summaries)  • Reproducibility (pin vers.)  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Legend

| Marker | Meaning |
|---|---|
| `◄── NEW` | Added or materially hardened vs. the initial design (Draft1) |
| Stage N | Cross-references the numbered stages in `Draft2.md` |
| "co-primary" | BM25 weighted equally with dense retrieval (not a fallback) |
| "HyDE OFF" | Disabled by default; behind a flag, enable only if proven on eval set |

*Rendering note:* these are ASCII diagrams for portability in any Markdown viewer. If you want vector diagrams,
I can regenerate them as **Mermaid** (`flowchart`) blocks that render on GitHub/most Markdown tools.
