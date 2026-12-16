# 01 · Conceptual Foundations & RAG Theory

> **New to AI/RAG? Start here.** This document assumes zero prior knowledge. It explains
> *what* Retrieval-Augmented Generation is, *why* document parsing is the make-or-break
> layer, and the vocabulary you'll see everywhere else in this repo. Every concept is tied
> back to a real file so you can go read the code that implements it.

**Reading order for the whole suite:**
1. **01 · Conceptual Foundations** ← you are here
2. [02 · Design Choices & Alternatives](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md)
3. [03 · Architecture & Data Flow](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md)
4. [04 · File-by-File Explorer](04_FILE_BY_FILE_EXPLORER.md)
5. [05 · Hot Functions Deep Dive](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md)
6. [06 · Onboarding, Debugging & Hands-On](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md)

---

## ⚠️ Important reality check before you begin

You were told this codebase **"uses Mistral OCR to process PDFs."** That is the *intended
design*, but **it is not what the code does today.** Read this carefully — it will save you
hours of confusion:

- **What ships and runs today:** a dependency-free **HTML / plain-text parser** built on
  Python's standard library (`backend/app/ingestion/parser.py`). It ingests the bundled
  sample document. No PDFs. No OCR. No external API calls.
- **Mistral OCR is deferred (designed, not built).** It is named in the configuration
  (`backend/app/core/config.py:56-66`) as the *future* primary parser, but its adapter does
  not exist. If you configure the system to use it, the code **deliberately raises
  `ParserNotImplementedError`** (`parser.py:441-465`) rather than silently doing the wrong
  thing.

So this repo is best understood as **"a production-grade RAG system architected *around* a
swappable OCR seam, with Mistral OCR as the planned parser."** Everything downstream of
parsing — chunking, indexing, retrieval, grounding, the API — is real, wired, and covered by
~600 tests. The OCR front door is a well-designed placeholder.

This document teaches Mistral OCR thoroughly (it's your learning goal and the design target),
but always flags clearly what is **[DESIGNED / DEFERRED]** versus **[SHIPS TODAY]**. See
[02 · Design Choices](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md#the-mistral-ocr-seam-designed-not-yet-built)
for the full analysis of why it was built this way.

---

## 1. What is RAG, in plain English?

Imagine you hire a brilliant analyst who has read millions of books but has **never seen the
specific 400-page financial document on your desk.** If you ask them "What was this company's
revenue last year?", they can only *guess* based on general knowledge — and a confident guess
about a number they've never seen is a **hallucination**.

**Retrieval-Augmented Generation (RAG)** fixes this with a simple idea: *before* the analyst
answers, you hand them the exact pages relevant to the question. Now they answer from the
document in front of them, not from memory.

RAG has two halves, and this repo maps to them exactly:

| Half | Plain English | Where it lives |
|------|---------------|----------------|
| **Retrieval** | "Find the pages that could answer this question." | `backend/app/retrieval/` |
| **Generation** | "Read those pages and write a cited answer." | `backend/app/reasoning/` |

The "augmented" part is the handoff: the retrieved text is *injected* into the language
model's prompt as context. The model is **augmented** with fresh, specific knowledge it didn't
have during training.

### Why this matters here specifically

This system reads **Red Herring Prospectuses (RHPs)** — the dense pre-IPO disclosure documents
companies file before listing on a stock exchange. An analyst using this tool needs answers
they can *trust with money*. So this codebase takes RAG further than most tutorials:

- **Every claim must cite a real page/section**, or it is dropped.
  ([grounding](#7-grounding-the-anti-hallucination-firewall))
- **"I don't know" is a valid, preferred answer** over a plausible guess. This is called
  **abstention** and it is a first-class outcome, not an error.
- **All arithmetic goes through a calculator**, never the language model's free-hand math.

These are enforced in code, not just hoped for. That discipline is what separates this repo
from a weekend RAG demo.

---

## 2. "Garbage In, Garbage Out": why parsing is the foundation

Here is the single most important idea in this entire document:

> **A RAG system can never be more accurate than the text it extracted from the source
> document.** If your parser turns the table cell `1,250` into `1250` merged with the next
> column as `12501,300`, then *no amount* of clever retrieval or a smarter language model can
> recover the truth. The error is baked in at step one.

This is the classic **"Garbage In, Garbage Out" (GIGO)** principle, and in RAG the *input*
stage is **document parsing / ingestion**. It is the least glamorous and most consequential
layer.

Financial documents make this brutally hard:
- **Tables everywhere.** A revenue figure means nothing without its row label ("Net profit"),
  column header ("FY2023"), and scale ("₹ in crore"). Lose any one and the number is
  dangerous.
- **Multi-column layouts, footnotes, cross-references** ("See Note 24 on page 212").
- **Scanned pages** where text is literally an image and must be recognized.

This is *why* the design reaches for a **layout-aware OCR model like Mistral OCR** instead of a
naive text extractor — a topic we cover in depth in [section 6](#6-deep-dive-mistral-ocr).
It's also why this repo has a **mandatory Parse QA gate**
(`backend/app/ingestion/parse_qa.py`) that refuses to index a parse whose table numbers don't
add up. GIGO is treated as a threat to defend against, not an afterthought.

---

## 3. The core concepts, one at a time

Each concept below is explained simply, then anchored to where it appears in the code.

### 3.1 OCR (Optical Character Recognition)

**What it is:** turning an *image* of text (a photo or scan of a page) into *machine-readable
characters*. When you photograph a receipt and your phone lets you copy the text, that's OCR.

**Why it's hard for documents:** basic OCR reads left-to-right and produces a flat stream of
characters. It doesn't know that two blocks of text are side-by-side columns, or that a grid
of numbers is a table. **Layout-aware OCR** (the modern, vision-model kind) understands the
2D *structure* of the page — see [Mistral OCR](#6-deep-dive-mistral-ocr).

**In this repo:** OCR is the **[DESIGNED / DEFERRED]** front door. The parser *contract* that
an OCR adapter must satisfy is the `Parser` protocol at `parser.py:46-60`. The shipping parser
today is HTML/text, not OCR (`parser.py:302-405`).

### 3.2 Multimodal / Vision Models

**What it is:** a "modality" is a type of data — text, images, audio. A **multimodal model**
handles more than one. A **vision-language model** can look at an *image* and reason about it
in *text*: "this region is a table with 3 columns; the header row says Year, Revenue,
Profit."

**Why it matters for parsing:** treating a PDF page as an *image* and asking a vision model
"transcribe this, preserving structure" is fundamentally more powerful than extracting the
raw character codes, because scanned pages have no character codes, and even digital PDFs
store text as disconnected fragments with (x, y) coordinates that a vision model can
reassemble into real reading order. **Mistral OCR is exactly this kind of model.**

### 3.3 Tokenization

**What it is:** language models don't see words or letters — they see **tokens**, which are
common chunks of text (roughly ¾ of a word on average). "Revenue grew" might be 3 tokens:
`Revenue`, ` grew`. Models have a **context window** measured in tokens — the maximum amount
of text they can consider at once.

**Why it matters:** you cannot stuff a 400-page prospectus into one prompt. That's the entire
reason RAG exists — you *retrieve* only the relevant few thousand tokens. It's also why we
**chunk** documents (next).

**In this repo:** token/character budgeting shows up as size limits, e.g. the chunker's
`max_chunk_chars=3000` (`chunking/chunker.py:60`) and the agent's compose fallback truncating
evidence to `[:400]` chars per passage (`reasoning/agent.py:380`).

### 3.4 Chunking

**What it is:** splitting a long document into smaller, retrievable pieces ("chunks"),
typically a few paragraphs each. Retrieval works on chunks, not whole documents.

**The naive way** (which this repo deliberately avoids): "split every 500 words." This
guillotines tables in half and severs sentences from their headings.

**The structure-aware way** (what this repo does, `chunking/chunker.py`): chunks respect the
document's *structure*. Key invariants from `chunker.py:1-9`:
- **Tables are never split** — each table is one chunk carrying its structured object.
- **Chunks don't cross section headings** — text stays with its section.
- **Every chunk carries full provenance metadata** — page, section, bounding box, node id.

The knobs you'll experiment with in [Exercise 1](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#exercise-1-change-the-chunk-overlap-and-watch-chunks-change)
are `max_chunk_chars` (chunk size ceiling) and `overlap_chars` (how much text repeats between
consecutive chunks so a sentence split across a boundary is still findable).

### 3.5 Vector Embeddings

**What it is:** an **embedding** is a list of numbers (a "vector", e.g. 1024 or 3072 of them)
that represents the *meaning* of a piece of text. The magic property: **texts with similar
meaning have vectors that are close together** in this high-dimensional space. "revenue
increased" and "sales grew" land near each other even though they share no words.

**Why it matters:** this is how *semantic* search works. Embed the question, embed every
chunk, and find the chunks whose vectors are nearest the question's vector. That's "dense"
retrieval.

**In this repo:**
- Embeddings are produced via `core/llm.py::embed()` and batched/cached in
  `indexing/pipeline.py::embed_texts()`.
- They're stored and searched in a **vector database** called **Qdrant** (`indexing/qdrant.py`,
  `retrieval/dense.py`).
- The choice of embedding *model* (general-purpose OpenAI vs. finance-tuned VoyageAI) is a
  real, documented decision — see [`docs/embedding_selection.md`](embedding_selection.md).
  (Fun fact: the bundled sample document is literally a web article *about* choosing embedding
  models.)

### 3.6 Metadata

**What it is:** data *about* the data. For a chunk, the text is the data; its page number,
section title, bounding box, source document version, and content type are **metadata**.

**Why it matters:** metadata is what makes an answer *auditable*. When the system says
"Revenue grew 24% [chunk-12]", metadata is what lets you click that citation and jump to
**page 212, Financial Statements, Note 24** with a highlighted box. No metadata, no
provenance, no trust.

**In this repo:** the metadata schema is `models/chunks.py::ChunkMetadata` (`chunks.py:18`).
Every retrieval result and every citation carries it end-to-end. This is a load-bearing part
of the architecture, not decoration.

### 3.7 RAG Retrieval (putting it together)

**What it is:** given a question, find the best chunks. The naive version is "embed and find
nearest vectors." This repo does something more robust called **hybrid retrieval**:

1. **Dense search** (semantic, vector-based) — great for paraphrases and concepts.
   (`retrieval/dense.py`)
2. **BM25 sparse search** (keyword-based, classic information retrieval) — great for *exact
   tokens* like an ISIN code, "Regulation 24", or a precise date. (`retrieval/sparse.py`,
   `indexing/bm25.py`)
3. **Fusion** — merge the two ranked lists with **Reciprocal Rank Fusion (RRF)**.
   (`retrieval/rrf.py`)
4. **Reranking** — a **cross-encoder** (Cohere) re-scores the merged shortlist by reading each
   chunk *together with* the question, which is more accurate than comparing vectors.
   (`retrieval/reranker.py`)
5. **Expansion** — pull in the parent section, the full table, or a cross-referenced note.
   (`retrieval/expansion.py`)

A critical design stance you'll see repeated: **BM25 is *co-primary*, not a fallback.** On
financial documents, exact-token matching often beats semantic search (you want the row that
literally says "ISIN INE0J1Y01017", not one that's "semantically similar"). Details in
[02 · Design Choices](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md) and the entrypoint
`retrieval/retriever.py::retrieve()` (deep-dived in
[05 · Hot Functions](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-2-retrieve)).

---

## 4. The two products this system delivers

Everything above serves two analyst-facing features:

- **Part A — Executive Summaries.** A faithful, cited summary of the whole document.
  (`reasoning/summarizer.py`, exposed via `GET /documents/{doc_id}/summary`.)
- **Part B — Grounded Chat.** Ask questions; get cited answers or an honest abstention.
  (`reasoning/agent.py`, exposed via `POST /chat` and the multi-turn `/sessions` routes.)

Both run through the same **grounding firewall** ([section 7](#7-grounding-the-anti-hallucination-firewall))
so neither can fabricate.

---

## 5. The "abstention is a feature" mindset

Most chatbots are optimized to *always answer*. This one is optimized to **never lie**. When
the retrieved evidence doesn't actually support an answer, the correct output is:

> *"I don't know — the document does not contain this information."*

This is called **abstention**, and it's implemented as a genuine, structured outcome
(`GroundedAnswer.abstained=True`, `models/grounding.py`). For a financial analyst, a confident
wrong number can cause a bad investment decision; an honest "I don't know" simply prompts them
to look elsewhere. The whole grounding layer ([section 7](#7-grounding-the-anti-hallucination-firewall))
is built to abstain rather than guess.

---

## 6. Deep dive: Mistral OCR

> **Status in this repo: [DESIGNED / DEFERRED].** Mistral OCR is the *intended* primary
> parser, named in config (`config.py:56-66`) and wired into the parser-selection seam
> (`parser.py:441-499`), but its adapter is **not implemented** — selecting it raises
> `ParserNotImplementedError`. Today the system parses HTML/text. This section teaches Mistral
> OCR as the design target and your learning goal.

### 6.1 What Mistral OCR is

**Mistral OCR** (model id `mistral-ocr-4-0`, per `config.py:57`) is a **document-understanding
API** from Mistral AI. You send it a document (typically a PDF or page image) and it returns
**structured Markdown** that preserves the document's *layout*: headings stay headings, tables
come back as Markdown tables, reading order is correct across multi-column pages, and figures
are described.

It is a **vision-language model** ([section 3.2](#32-multimodal--vision-models)) specialized
for documents — it *looks* at the page rather than scraping character codes.

### 6.2 How layout-aware parsing works (conceptually)

A traditional extractor sees a page as a bag of characters at (x, y) positions. A layout-aware
OCR model sees a page the way *you* do:

- **Headers vs. body.** It recognizes that a large bold line is a section title, not a
  sentence — so downstream chunking can keep text with its heading.
- **Tables as grids.** It reconstructs the *rows and columns*, so `1,250` is understood as
  "the cell at row 'Net profit', column 'FY2023'." This is the single hardest and most
  valuable capability for financial documents.
- **Reading order.** In a two-column page, it knows to read the whole left column before the
  right — not zig-zag across them.
- **Figures/images.** It can emit captions or descriptions instead of dropping them.

The output is clean Markdown, which is *ideal* input for chunking and embedding because it's
human-readable and structure-preserving.

### 6.3 Why not just use PyPDF (or a plain text extractor)?

`PyPDF` and similar libraries extract the character stream stored in a digital PDF. They are
fast, free, and local — but:

- **They fail completely on scanned PDFs** (image-only pages have no character stream to
  extract — you get nothing).
- **They mangle tables.** Cells arrive as a jumbled character stream with no row/column
  structure; the ₹1,250 in the "FY2023 Net profit" cell can end up concatenated with an
  unrelated number.
- **They lose reading order** on complex layouts.

For a document type where a single misread digit is a serious defect, the design chooses
**accuracy over speed/cost** (recall the repo's explicit priority: *quality > latency >
cost*). That trade-off — and the alternatives (Unstructured, LlamaIndex, PyMuPDF, Marker,
LayoutLM) — is analyzed in
[02 · Design Choices](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md#why-mistral-ocr-over-the-alternatives).

### 6.4 How it plugs into this codebase (the seam)

The clever architectural move is that **nothing downstream cares which parser ran.** Every
parser — the shipping HTML/text one, and the future Mistral one — must satisfy the same
`Parser` protocol (`parser.py:46-60`) and return the same `ParsedDocument` object
(`models/document.py:96`). So when the Mistral adapter is finally built, it "slots in" via
config with **zero changes** to chunking, indexing, retrieval, or the API.

```text
raw bytes ──► get_parser(settings) ──► Parser.parse() ──► ParsedDocument ──► (everything downstream)
                      │
                      ├─ "auto"  → HTMLParser / TextParser   [SHIPS TODAY]
                      ├─ "html"  → HTMLParser                 [SHIPS TODAY]
                      ├─ "text"  → TextParser                 [SHIPS TODAY]
                      └─ "mistral" / "docling" → raise ParserNotImplementedError   [DEFERRED]
```

See `parser.py::get_parser()` (`parser.py:472-499`) for the exact resolution logic, deep-dived
in [05 · Hot Functions](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-1-get_parser--resolve_parser_by_name).

---

## 7. Grounding: the anti-hallucination firewall

This is the intellectual heart of the repo, so it's worth understanding conceptually now (the
code is deep-dived in [05 · Hot Functions](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-3-ground_answer)).

The language model is asked to write its answer as **one claim per line, each ending with the
chunk id(s) it's based on**:

```text
Revenue grew 24% in FY23. [chunk-12]
The company operates three plants. [chunk-4][chunk-7]
```

Then `grounding.py::ground_answer()` acts as a firewall. For **every** claim:

1. **Structural check (deterministic):** does the cited chunk id actually exist in what was
   retrieved? No citation, or a made-up citation → **dropped**.
2. **Support check (LLM entailment):** does that chunk's text *actually support* the claim? A
   strict YES/NO verifier decides; anything hedged fails **closed** (treated as unsupported).
3. **Numeric fidelity (deterministic, never trusts the LLM on numbers):** every number in the
   claim must appear *verbatim* in the cited span, or come from the calculator. This catches
   "Revenue was 999 crore" cited to a span that says 100 crore — even if the LLM's own verifier
   was fooled.

If too few claims survive, the whole answer becomes an **abstention**. This is why the system
can be trusted: fabrication is *structurally* very hard to sneak past.

The subtlest part is numeric fidelity — distinguishing "120 crore" from "120 lakh" (a 100×
error), catching metric swaps ("profit" vs "revenue"), wrong-year attribution, and
count-vs-percentage reframes. That logic lives in `reasoning/numeric_text.py` and is the most
carefully-tested file in the repo.

---

## 8. Confidentiality & reproducibility (why the "boring" parts exist)

Two more themes you'll see throughout, because RHPs are **confidential pre-listing material
(MNPI — Material Non-Public Information)**:

- **Auth is on by default.** Access is bearer-token authenticated and scoped per-document
  (`api/security.py`). The config *refuses to boot* with auth off outside development
  (`config.py:207-213`).
- **Every answer carries a reproducibility manifest** (`core/versioning.py`) pinning the exact
  model, parser, and prompt versions used — so any answer can be reproduced and audited later.

---

## 9. Beginner-friendly glossary

Terms you'll encounter across this repo, in plain language. (Bold terms link to a fuller
explanation above where one exists.)

| Term | Plain-English meaning |
|------|-----------------------|
| **RHP** | Red Herring Prospectus — a company's pre-IPO disclosure document. The input this system reads. |
| **RAG** | Retrieval-Augmented Generation. Retrieve relevant text, then generate an answer from it. |
| **Ingestion** | The whole "raw file → parsed, stored, validated document" pipeline. `app/ingestion/`. |
| **Parser** | Component that turns raw bytes into a structured `ParsedDocument`. Today: HTML/text. Designed: Mistral OCR. |
| **OCR** | Optical Character Recognition — turning an image of text into machine-readable text. |
| **Layout-aware OCR** | OCR that also recovers structure: headings, tables, reading order. (Mistral OCR.) |
| **Multimodal / vision model** | A model that understands images as well as text. |
| **Token** | The unit of text a language model processes (~¾ of a word). |
| **Context window** | Max tokens a model can consider at once. The reason RAG (and chunking) exist. |
| **Chunk** | A small, retrievable piece of a document, with provenance metadata. `models/chunks.py`. |
| **Chunking** | Splitting a document into chunks. Here it's *structure-aware*. `chunking/chunker.py`. |
| **Overlap** | Text repeated between consecutive chunks so boundary-straddling info is still findable. |
| **Embedding / vector** | A list of numbers representing a text's meaning; similar meanings → nearby vectors. |
| **Dense search** | Semantic search using embedding similarity. `retrieval/dense.py`. |
| **Sparse search / BM25** | Classic keyword-relevance search; strong on exact tokens. `retrieval/sparse.py`. |
| **Hybrid retrieval** | Combining dense + sparse results. Here, BM25 is *co-primary*, not a fallback. |
| **RRF** | Reciprocal Rank Fusion — the formula that merges two ranked lists. `retrieval/rrf.py`. |
| **Reranker / cross-encoder** | A model that re-scores a shortlist by reading each chunk *with* the question. `retrieval/reranker.py`. |
| **Expansion** | Adding parent sections / full tables / cross-referenced notes to results. `retrieval/expansion.py`. |
| **Qdrant** | The vector database that stores and searches embeddings. `indexing/qdrant.py`. |
| **HyDE** | "Hypothetical Document Embeddings" — a retrieval trick kept **OFF** here (it fabricates numbers). `retrieval/expansion.py:36`. |
| **Metadata** | Data about a chunk (page, section, bbox, version). Enables auditable citations. |
| **Provenance** | The traceable origin of a piece of information (which page/section/cell). |
| **Grounding** | Enforcing that every claim is cited to, and supported by, retrieved evidence. `reasoning/grounding.py`. |
| **Citation** | A resolvable pointer from a claim to its source (chunk id → page/section/bbox). `models/grounding.py`. |
| **Abstention** | The honest "I don't know" outcome when evidence is insufficient. A feature, not a bug. |
| **Hallucination** | A model confidently stating something false/unsupported. The enemy. |
| **Numeric fidelity** | Deterministic checks that numbers in an answer exactly match the source (scale, metric, year). `reasoning/numeric_text.py`. |
| **Calculator tool** | The *only* path for arithmetic; the model never does free-hand math. `reasoning/tools.py::calculate`. |
| **Agent** | The tool-calling loop that plans retrieval and composes the chat answer. `reasoning/agent.py`. |
| **Tool** | A provenance-bearing function the agent can call (search, calculate, web, …). `reasoning/tools.py`. |
| **Tool budget** | A hard cap on tool calls per question so the agent can't loop forever. `config.py:139`. |
| **Parse QA gate** | Mandatory post-parse validation (do table numbers add up?) before indexing. `ingestion/parse_qa.py`. |
| **Source class** | Whether a citation is `document`, `web`, or `calculation`. Web can never override a document fact. `models/grounding.py:30`. |
| **Version manifest** | The pinned model/parser/prompt versions stamped on every answer for reproducibility. `core/versioning.py`. |
| **Golden set** | Hand-labeled Q&A examples used to measure quality. `eval/golden/`. |
| **Eval harness / gate** | Automated quality measurement + a CI check that fails on regressions. `eval/`. |
| **LLM-as-judge** | Using a panel of models to score answer quality against human labels. `reasoning/judge.py`. |
| **MNPI** | Material Non-Public Information — why auth and audit are on by default. |
| **Idempotent** | Doing the same operation twice has the same effect as once (e.g. re-ingesting identical bytes). |
| **Hermetic test** | A test that needs no network, keys, or databases — runs fully in-process. |

---

**Next:** [02 · Design Choices & Alternatives](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md) —
*why* this system was built the way it was, and what it chose *not* to do.
