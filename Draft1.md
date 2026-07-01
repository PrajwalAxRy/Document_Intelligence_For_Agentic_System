# Document Intelligence Pipeline for a 500-Page Startup RHP

If the objective is **the highest possible quality**, not the cheapest or simplest implementation, I would not build a basic “RAG chatbot.”

I would build a **Document Intelligence Pipeline**: a system that first reconstructs the document into a rich, queryable knowledge representation, and only then lets an agent reason over it.

For a **500-page startup Red Herring Prospectus (RHP)**, this approach consistently outperforms traditional chunk-and-embed RAG because much of the important information is spread across sections such as:

* Financial statements
* Risk factors
* Litigation
* Promoters
* Use of proceeds
* Related-party transactions
* Footnotes
* Regulatory disclosures

---

# High-Level Architecture

```text
                               ┌──────────────────────┐
                               │      PDF (500p)      │
                               └──────────┬───────────┘
                                          │
                           Stage 1: Document Reconstruction
                                          │
                                          ▼
                        ┌─────────────────────────────────┐
                        │ Mistral OCR 4 / Docling Parser  │
                        └─────────────────────────────────┘
                                          │
              ┌───────────────┬──────────────┬──────────────┐
              │               │              │              │
              ▼               ▼              ▼              ▼
         Markdown        Structured JSON   Tables      Page Images
              │               │              │
              └───────────────┴──────────────┘
                              │
                              ▼
                  Stage 2: Structural Understanding
                              │
          ┌───────────────────────────────────────────┐
          │ Document Graph Construction               │
          │ • Sections                                │
          │ • References                              │
          │ • Tables                                  │
          │ • Footnotes                               │
          │ • Entities                                │
          │ • Cross-links                             │
          └───────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
  Knowledge Graph      Metadata Store         Page Index
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              │
                              ▼
                  Stage 3: Semantic Processing
                              │
      ┌────────────────────────────────────────────┐
      │ Hierarchical Chunking                      │
      │ Parent/Child Chunks                        │
      │ Table Chunks                               │
      │ Section Summaries                          │
      └────────────────────────────────────────────┘
                              │
             ┌────────────────┴───────────────┐
             ▼                                ▼
       Dense Embeddings                 Sparse Index
             │                                │
             └────────────────┬───────────────┘
                              ▼
                     Hybrid Retrieval Layer
                              │
      ┌────────────────────────────────────────────┐
      │ HyDE                                       │
      │ Multi-query                                │
      │ BM25                                       │
      │ Dense Search                               │
      │ Graph Traversal                            │
      │ Parent Expansion                           │
      │ Cross-reference Expansion                  │
      │ Table Expansion                            │
      └────────────────────────────────────────────┘
                              │
                              ▼
                      Agent Orchestrator
                              │
       ┌───────────────┬─────────────┬─────────────┐
       ▼               ▼             ▼             ▼
  Retrieval Tool   KG Tool     Web Search    Calculator
       │               │             │             │
       └───────────────┴─────────────┴─────────────┘
                              │
                              ▼
                 Long-context Reasoning LLM
                              │
                              ▼
      Executive Summary • Due Diligence • Q&A • Reports
```

---

# Stage 1: Document Reconstruction

This stage is arguably the most important. If the parser loses structure, no retrieval algorithm can recover it.

Recommended tools:

* **Primary:** Mistral OCR 4
* **Fallback:** Docling
* **Validation:** Compare structural consistency on a sample of documents

The output should not be just Markdown. Store multiple representations of the document:

* Markdown
* Structured JSON
* Bounding boxes
* Table objects
* Figure metadata
* Page coordinates
* OCR confidence
* Reading order

Markdown should be treated as one view of the document, not the canonical representation.

---

# Stage 2: Structural Understanding

This is where most RAG systems stop, but this is where your system should begin.

Create a graph where every document element is a node.

```text
Document
│
├── Chapter
│   │
│   ├── Section
│   │   │
│   │   ├── Paragraph
│   │   ├── Table
│   │   └── Figure
│   │
│   └── Footnote
│
└── Appendix
```

Then create relationship edges such as:

```text
references
mentions
continued_on
defines
explains
belongs_to
cites
```

Example:

```text
Revenue
   │
   └── references ──► Note 14

Note 14
   │
   └── contains ──► Revenue Recognition Policy
```

This allows the agent to traverse relationships instead of hoping embeddings capture them.

---

# Stage 3: Entity Extraction

Run an LLM-based extraction pass over the entire document.

Extract entities such as:

* Companies
* Directors
* Investors
* Subsidiaries
* Competitors
* Laws
* Financial metrics
* Risks
* Products
* Locations
* Dates
* Contracts
* Shareholding patterns

Store these entities in a knowledge graph.

Example:

```text
Founder
   │
   └── owns ──► Company A
                    │
                    └── invested by ──► Fund X
                                             │
                                             └── owns ──► 5%
```

This allows the agent to answer questions such as:

> Which investors have board seats?

without relying solely on semantic search.

---

# Stage 4: Intelligent Chunking

Avoid fixed-size chunks.

Instead, chunk according to document structure:

```text
Document
   ↓
Chapter
   ↓
Section
   ↓
Paragraph
   ↓
Table
   ↓
Footnote
```

Each chunk should include metadata such as:

```json
{
  "page": 217,
  "section": "Risk Factors",
  "parent": "Legal Proceedings",
  "entities": ["SEBI", "Income Tax Department"],
  "references": ["Note 18"]
}
```

Also create **hierarchical summaries**:

* Paragraph summary
* Section summary
* Chapter summary
* Document summary

This supports coarse-to-fine retrieval.

---

# Stage 5: Indexing

Maintain multiple indexes in parallel.

## Dense Vector Index

Use this for semantic retrieval.

Recommended embedding models should perform well on:

* Long-form retrieval
* Financial language
* Regulatory documents
* Table-heavy documents

## Sparse Index

Use BM25 or another sparse search system.

Sparse search is especially useful for:

* Regulation numbers
* Section IDs
* Exact terminology
* ISINs
* Dates
* Percentages
* Legal references

Dense retrieval alone often misses these.

## Parent Index

Map smaller chunks to larger enclosing structures.

```text
Paragraph
   ↓
Section
   ↓
Chapter
```

If a paragraph is retrieved, automatically expand to its parent section.

## Knowledge Graph

Index entities and relationships separately.

## Page Index

Maintain page-level mappings for citations and visual references.

---

# Stage 6: Hybrid Retrieval

This is where state-of-the-art systems differ from classic RAG.

For every user question, use multiple retrieval strategies.

## 1. Query Rewriting

Generate multiple formulations of the user question.

Example:

```text
Original question:
What legal risks exist?

Expanded queries:
- litigation
- ongoing lawsuits
- regulatory proceedings
- SEBI action
- tax disputes
- material legal proceedings
```

## 2. HyDE

Use HyDE to generate a hypothetical ideal answer and embed that instead of only embedding the raw question.

This often improves recall for abstract queries.

## 3. Dense Search

Retrieve semantically similar chunks.

## 4. Sparse Search

Retrieve exact lexical matches.

## 5. Graph Traversal

If a retrieved chunk references another section, automatically follow that reference.

Example:

```text
Risk Factor
   ↓
See Note 24
   ↓
Retrieve Note 24
```

## 6. Parent Expansion

Expand from paragraph to enclosing section when appropriate.

## 7. Table Expansion

If a retrieved chunk is part of a table, retrieve the entire table rather than only the matching row.

```text
Matched row
   ↓
Retrieve full table
```

## 8. Reciprocal Rank Fusion

Combine results from:

* Dense search
* Sparse search
* HyDE
* Graph traversal
* Metadata filtering

Use **Reciprocal Rank Fusion (RRF)** because it is robust and widely used for hybrid retrieval.

---

# Stage 7: Agentic Orchestration

Instead of a single retriever, give the LLM specialized tools.

Examples:

```python
search_semantic()
search_bm25()
search_tables()
follow_reference()
find_entity()
query_graph()
retrieve_page()
web_search()
calculate()
summarize_section()
```

The agent should plan its retrieval strategy rather than issuing one search.

Example workflow:

```text
Question
   ↓
Need financial data?
   ↓
Search tables
   ↓
Need Note 18?
   ↓
Traverse graph
   ↓
Need IPO regulation?
   ↓
Web search latest SEBI circular
   ↓
Produce answer
```

---

# Stage 8: Long-Context Reasoning

Use a long-context reasoning model to synthesize the retrieved evidence.

Rather than stuffing everything into one prompt, organize the context clearly:

```text
Executive Summary
   ↓
Relevant Sections
   ↓
Tables
   ↓
Footnotes
   ↓
Cross References
   ↓
Retrieved Evidence
   ↓
Reasoning
```

For summarization, build summaries hierarchically:

1. Summarize each section.
2. Summarize each chapter from its section summaries.
3. Produce a document summary from chapter summaries.
4. Allow the agent to drill back into source sections when more detail is needed.

This reduces context usage while preserving fidelity.

---

# Stage 9: Continuous Verification

A high-quality document intelligence system should verify its own outputs.

For each synthesized answer:

1. Check whether every claim is supported by retrieved evidence.
2. If supporting evidence is weak, trigger another retrieval iteration.
3. Include page numbers and section references for every substantive claim.
4. Surface confidence scores or indicate when information could not be verified.

---

# Overall Recommendation

For a 500-page startup RHP, build a **graph-augmented, hybrid retrieval, agentic document intelligence system** rather than a conventional RAG pipeline.

The core principles are:

* **High-fidelity parsing** using Mistral OCR 4 and structured JSON.
* **Knowledge graph construction** to capture entities and document relationships.
* **Hierarchical chunking and summarization** that respects document structure.
* **Multiple retrieval strategies**, including dense search, sparse search, HyDE, graph traversal, parent expansion, and table-aware retrieval.
* **Reciprocal Rank Fusion** to combine retrieval results.
* **Agentic orchestration** with specialized retrieval tools, calculators, and optional web search.
* **Evidence-first reasoning**, where every summary or answer is grounded in retrieved sections, tables, and footnotes with traceable citations.

This architecture is more complex than a standard RAG stack, but for dense financial documents like an RHP, it delivers substantially better accuracy, traceability, and analytical capability.
