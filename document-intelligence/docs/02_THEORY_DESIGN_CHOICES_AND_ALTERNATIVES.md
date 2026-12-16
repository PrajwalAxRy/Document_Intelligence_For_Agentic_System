# 02 · Theory, Design Choices & Alternatives

> **Prerequisite:** read [01 · Conceptual Foundations](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md)
> first for vocabulary. This document answers the engineer's question: **"Why is it built
> *this* way and not some other way?"** — with the trade-offs made explicit.

---

## 1. What this repo is fundamentally trying to achieve

Strip away the code and the goal is one sentence:

> **Let a financial analyst get answers from a confidential 400-page prospectus that they can
> trust with real money — where every answer is traceable to a page, and "I don't know" is
> preferred over a confident guess.**

That goal dictates an explicit, load-bearing priority ranking, stated in `CLAUDE.md` and the
`README.md`:

> **quality > latency > cost**

Almost every design decision below is a direct consequence of that ordering. When you see a
choice that's slower or more expensive than the obvious alternative, it's usually buying
*accuracy* or *auditability* — and that's considered a good trade here. A generic chatbot
optimizes for latency and cost; this system optimizes for **not being wrong**.

Three non-negotiable engineering commitments fall out of the goal:

1. **Faithfulness is enforced in code, not requested in a prompt.** Prompts can be ignored by
   a model; the grounding gate (`reasoning/grounding.py`) *drops* unsupported claims
   deterministically.
2. **Provenance is end-to-end.** Every chunk, result, and citation carries page/section/bbox
   metadata (`models/chunks.py::ChunkMetadata`) so any answer resolves back to the source.
3. **Everything is measurable.** A golden set + eval harness + CI gate (`eval/`) means quality
   claims are numbers, not vibes. (See [`docs/eval_thresholds.md`](eval_thresholds.md).)

---

## 2. The big architectural bets (and why)

| Bet | The safe/common alternative | Why this repo bets differently |
|-----|------------------------------|-------------------------------|
| **Layout-aware OCR** (Mistral, designed) | `PyPDF` plain-text extraction | Tables and scanned pages are where financial documents live; naive extraction mangles them. Quality > cost. |
| **BM25 is co-primary** with dense | Dense-only semantic search | Exact tokens (ISINs, "Regulation 24", dates) are *lexical*; semantic search misses them. |
| **Cross-encoder reranking** (Cohere) | Trust the vector similarity order | Reading each chunk *with* the question is far more accurate than comparing pre-computed vectors. |
| **Deterministic grounding gate** | Trust the LLM to cite honestly | LLMs hallucinate citations and numbers; a code firewall doesn't. |
| **Calculator-only arithmetic** | Let the LLM compute | LLMs make arithmetic errors silently; a Decimal calculator doesn't. |
| **HyDE OFF** | HyDE ON (a popular boost) | HyDE fabricates plausible numbers on financial docs — actively dangerous here. `expansion.py:36-48`. |
| **Mandatory Parse QA gate** | Index whatever the parser emits | A wrong number from a mis-parsed cell is worse than "I don't know". `ingestion/parse_qa.py`. |
| **Abstention is first-class** | Always produce an answer | For money decisions, an honest gap beats a confident fabrication. |

The rest of this document unpacks the most important of these.

---

## 3. The Mistral OCR seam (designed, not yet built)

### 3.1 What is actually in the repo today

Repeating the [reality check from doc 01](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#️-important-reality-check-before-you-begin)
because it governs this whole document:

- **[SHIPS TODAY]** `HTMLParser` + `TextParser` in `ingestion/parser.py` — stdlib-only,
  offline, deterministic. Good enough to make the *entire rest of the pipeline* real and
  testable without any API keys.
- **[DESIGNED / DEFERRED]** Mistral OCR (`mistral-ocr-4-0`) and Docling, named in
  `config.py:56-66`, refused loudly by `parser.py::resolve_parser_by_name()` (`parser.py:448-469`)
  with `ParserNotImplementedError` until their adapters land.

### 3.2 Why build the seam before the parser?

This is a genuinely good engineering pattern worth learning from. Rather than block *all*
progress on getting Mistral API keys and building an OCR adapter, the author:

1. Defined the **contract** every parser must satisfy (`Parser` protocol, `parser.py:46-60`)
   and the **output type** it must produce (`ParsedDocument`, `models/document.py:96`).
2. Shipped a *real* parser satisfying that contract so the downstream 90% of the system
   (chunking → indexing → retrieval → grounding → API) could be built, tested, and hardened
   *now*.
3. Made the unbuilt parsers **fail loudly, never silently** — selecting `mistral` raises
   rather than quietly falling back to HTML and mis-attributing provenance (`parser.py:459-465`).

The payoff: when the OCR adapter is built, it's a drop-in. **Nothing downstream changes.** The
same swappable-seam pattern is used for the reranker (`retrieval/reranker.py:88-101`), the
web-search provider (`reasoning/tools.py:91-116`), and the LLM provider (`core/llm.py`) — it's
a house style, and a good one to internalize.

> **Failure-mode note:** because "fail loudly" is the rule, a common beginner confusion is
> setting `PRIMARY_PARSER=mistral` in `.env` and getting a `ParserNotImplementedError` at
> ingest. That's *by design* — see
> [06 · Debugging](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#common-gotchas).

### 3.3 Why Mistral OCR over the alternatives?

This is the comparison your learning goal is really about. Here's how Mistral OCR (the design
target) stacks up against the popular document-parsing options, judged by the repo's
*quality > latency > cost* lens.

| Option | What it is | Strengths | Weaknesses | Verdict for RHPs |
|--------|-----------|-----------|------------|------------------|
| **PyPDF / pdfminer** | Pure-Python text-stream extraction | Free, fast, local, no keys | **Dies on scanned PDFs**; mangles tables; loses reading order | ❌ Unsafe: financial tables are the whole point |
| **PyMuPDF (fitz)** | C-backed PDF extraction + rendering | Very fast, gets text + coordinates + images | Still character-stream based; table *structure* not recovered; no OCR on scans by itself | ⚠️ Great for digital-only, no-table docs; not enough alone |
| **Unstructured.io** | Library that partitions docs into typed elements | Handles many formats; element types; open-source | Table quality variable; heavier dependency footprint; still needs an OCR backend for scans | ⚠️ Reasonable general choice; less specialized on financial tables |
| **LlamaIndex parsers / LlamaParse** | Parsing within the LlamaIndex RAG framework | Turnkey RAG integration; LlamaParse is LLM-based and table-aware | Couples you to a framework; LlamaParse is a paid API too | ⚠️ Fine if you adopt the framework; this repo stays framework-light |
| **Marker** | PDF→Markdown via a deep-learning pipeline | Excellent Markdown, good tables, open-source, local GPU | Needs a GPU to be fast; setup heavier; quality below top hosted vision models on hard layouts | ✅ Strong *local* alternative — the main "if we can't use a hosted API" fallback |
| **LayoutLM / LayoutLMv3** | Transformer that jointly models text + layout + image | Powerful for document *understanding* tasks (classification, extraction) | It's a *model to fine-tune*, not a turnkey OCR-to-Markdown service; you'd build a lot around it | ⚠️ Overkill as a parser; more a research/extraction tool |
| **Docling** | IBM's document-conversion toolkit (the repo's configured *fallback*) | Strong structure/table extraction, open-source | Newer; another dependency; also unbuilt here | ✅ Sensible fallback (why it's `fallback_parser` in `config.py:66`) |
| **Mistral OCR** (`mistral-ocr-4-0`) | Hosted vision-language OCR → structured Markdown | Best-in-class layout + table fidelity; handles scans; clean Markdown output; simple API | Paid API; network latency; sends document bytes to a third party (a real concern for MNPI) | ✅ **Chosen primary** — highest accuracy on exactly the hard cases (tables, scans) |

**The reasoning in one line:** for a document type where a single misread digit is a serious
defect, the design pays for the most accurate table/scan handling available (hosted vision
OCR), and keeps a strong open-source fallback (Docling) configured for when the hosted route
isn't allowed.

### 3.4 The elephant in the room: sending MNPI to a third party

There's an unresolved tension worth naming: RHPs are confidential, yet Mistral OCR is a
*hosted* API — using it means transmitting confidential document bytes to Mistral. For a real
deployment, that's a compliance decision, and it's exactly why a capable **local** parser
(Docling, or Marker on a GPU) matters as a fallback. The seam design means an organization
can choose the local route by config alone. This trade-off (accuracy vs. data-residency) is
the kind of thing to raise with stakeholders before flipping `PRIMARY_PARSER=mistral`.

---

## 4. Trade-off analysis: the recurring tensions

### 4.1 Latency vs. accuracy

The pipeline is deliberately *deep* — dense **and** BM25, then RRF, then a cross-encoder
rerank, then expansion (`retrieval/retriever.py:110-171`). Each stage adds latency and the
rerank adds a network call. A latency-first system would stop after dense search. This one
doesn't, because a missed relevant chunk means either a wrong answer or an abstention — both
worse than being 300ms slower. **Accuracy wins by policy.**

The same tension appears in grounding: the support check makes an LLM entailment call *per
claim* (`grounding.py:551-571`). That's expensive. It's kept because trusting the generator's
self-citation is how hallucinations survive.

### 4.2 API cost vs. local models

The design leans on hosted APIs at every quality-critical step: Mistral OCR (parsing),
OpenAI/VoyageAI (embeddings), Cohere (rerank), Anthropic (generation + judging). This is the
*quality > cost* priority in action — hosted frontier models are usually more accurate than
what you can run locally.

But the seams mean you're **not locked in**: providers are swappable by config
(`core/llm.py`, `retrieval/reranker.py`, embedding provider in `config.py:81-84`). An
organization optimizing for cost or data-residency can swap in local models (Marker/Docling
for parsing, a local embedding model, a local reranker) without rewriting the pipeline. The
architecture keeps the *option* open; the defaults choose quality.

### 4.3 Loss of visual context vs. Markdown formatting

Converting a rich visual page to Markdown text is lossy — you lose exact pixel positions,
colors, and some visual grouping cues. The design accepts this because:

- Markdown is **structure-preserving enough** (headings, tables, lists survive) for retrieval
  and grounding to work well, and it's what embeddings and chunking consume naturally.
- The lost visual precision is **partially recovered via bounding boxes** (`bbox` on
  `ParsedBlock`/`ParsedTable`/`ChunkMetadata`), so a citation can still point at a *region* of
  the page even though the working representation is text.

So it's a pragmatic middle ground: work in text (easy, robust), but carry enough coordinate
metadata to render a visual citation. (Today the HTML parser produces `total_pages=1` and no
page images, so the frontend's `CitationViewer` degrades gracefully to page/section/excerpt —
see `frontend/src/components/CitationViewer.tsx`.)

---

## 5. Strengths of this design

- **Hallucination is structurally hard.** The grounding gate + numeric fidelity + calculator-
  only arithmetic form a defense-in-depth that a prompt-only system can't match. This is the
  standout strength.
- **Auditability is total.** Provenance metadata + version manifests mean any answer, weeks
  later, can be traced to its exact source and reproduced with the exact model/prompt versions.
- **Swappable everything.** Parser, reranker, embedder, LLM, web provider, caches, and stores
  are all behind protocols — the system is a set of interchangeable parts, not a monolith.
- **Genuinely testable without infrastructure.** ~600 hermetic tests run with no keys, no
  Qdrant, no network (`backend/tests/conftest.py`). The LLM is reached only through
  `core/llm.py`, so tests drive the whole agent/grounding loop by monkeypatching two functions.
- **Measurable quality.** The eval harness deterministically chunks the sample doc so
  wrong-content retrieval actually *loses* recall (no "green theater"), and the CI gate fails
  on regressions (`eval/gate.py`).

---

## 6. Bottlenecks & known limitations (be honest with yourself)

- **The headline feature isn't wired.** Mistral OCR / PDF ingestion is deferred; today the
  system parses an HTML/text sample. Everything downstream is real, but "point it at a PDF"
  does not work yet.
- **The sample document is a stand-in.** `eval/sample_docs/tiger.html` is a TimescaleDB web
  article about embedding models, not a real RHP (real RHPs are confidential MNPI). The eval
  corpus *synthesizes* section headings and page numbers over it (`eval/corpus.py`). So eval
  numbers measure the *plumbing*, not real-RHP accuracy.
- **In-memory stores.** Document store, conversation store, audit store, and review store are
  in-memory (`ingestion/store.py`, `conversation/store.py`, `core/audit.py`). Postgres-backed
  versions are a deferred infra swap — restart = data gone.
- **Generation-quality evals need live keys + human labels.** The hermetic gate covers
  retrieval and numeric fidelity deterministically, but true faithfulness/relevance scoring
  and judge calibration are deferred (`to_do_user.md` §C/§D; [`docs/judge_calibration.md`](judge_calibration.md)).
- **BM25 index is in-memory and per-process.** Fine at this scale; a large corpus would want a
  persistent sparse index.

---

## 7. Edge-case failure modes the design anticipates

The code is unusually thoughtful about how things go *wrong*. Worth knowing these exist:

| Failure | How the system handles it | Where |
|---------|---------------------------|-------|
| **Corrupted / empty upload** | Ingest raises `ValueError` on empty bytes; Parse QA flags zero-coverage/garbled pages | `ingestion/service.py:80`, `parse_qa.py:129`, `:243` |
| **Table that doesn't add up** | Parse QA cross-foots totals; a hard arithmetic contradiction marks the version `needs_review` and **blocks indexing** | `parse_qa.py:288-359` |
| **Retrieval backend down (Qdrant)** | Tools return `degraded=True` (not empty), so an outage isn't mistaken for "not in document" | `reasoning/tools.py:210-231`, `:247-264` |
| **LLM outage mid-answer** | Agent degrades to a graceful abstention, marks `llm_degraded=True` | `reasoning/agent.py:273-279` |
| **Agent looping forever** | Hard tool budget (`agent_max_tool_calls=12`) forces a final compose | `agent.py:241-244`, `config.py:139` |
| **Model fabricates a number** | Numeric-fidelity gate drops it even if the LLM verifier said YES | `grounding.py:719-765`, `numeric_text.py` |
| **Web contradicts the document** | Web is a separate source class, attached only after grounding, never overrides | `agent.py:188-214`, `models/grounding.py:30` |
| **Duplicate re-ingest** | Content-addressed versioning makes it idempotent (same bytes → same version, no re-parse) | `ingestion/service.py:29-32`, `:88-92` |
| **Misconfigured provider** | Fails fast at wiring (unknown reranker/parser/web provider raises) | `reranker.py:96-101`, `parser.py:466-469`, `tools.py:112-116` |
| **Rate limits on embeddings** | Exponential-backoff retry (3 attempts) around the embed call | `indexing/pipeline.py:74` |

Notably **absent** (because OCR isn't wired): real handling of huge PDFs, OCR rate limits, and
per-page image threading. Those become relevant when the Mistral adapter lands.

---

## 8. Future architectural improvements (a roadmap for the curious)

Grounded in what's deferred (`to_do_user.md`) and what the seams invite:

1. **Build the Mistral OCR adapter** — the obvious next step. Implement a `MistralOCRParser`
   satisfying the `Parser` protocol, register it in `_OFFLINE_PARSERS`'s live counterpart, flip
   `PRIMARY_PARSER=mistral`. Add PDF handling + page-image threading so citations can render
   highlighted regions. (See [Exercise 3](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#exercise-3-add-a-fake-parser-behind-the-seam).)
2. **Persistent stores** — swap the in-memory document/conversation/audit/review stores for
   Postgres-backed implementations behind their existing protocols; add migrations.
3. **Real web-search provider** — implement a `WebSearchProvider` (`tools.py:69-75`) and enable
   the flag; the source-class separation already guarantees it can't override document facts.
4. **Live judge calibration** — run the LLM-as-judge panel against human labels to calibrate
   thresholds (`reasoning/judge_calibration.py`, [`docs/judge_calibration.md`](judge_calibration.md)).
5. **Redis cache backend** — the `Cache` protocol already anticipates it (`core/cache.py`);
   add a `RedisCache` for cross-process sharing.
6. **Local-model profile** — a config preset using Marker/Docling + local embeddings + local
   rerank for a fully on-prem, MNPI-safe deployment.

---

## 9. Where to read the design decisions in the authors' own words

This repo ships its own architecture-decision docs. The beginner suite (01–06) links *into*
them as deep references:

- [`docs/embedding_selection.md`](embedding_selection.md) — general vs. domain-specific
  embedding model choice (the sample doc's own topic!).
- [`docs/eval_thresholds.md`](eval_thresholds.md) — the exact quality floors the CI gate
  enforces and *why*.
- [`docs/judge_calibration.md`](judge_calibration.md) — how LLM-as-judge is kept honest.
- [`docs/data_handling.md`](data_handling.md) — confidentiality, PII, redaction.
- [`docs/redteam.md`](redteam.md) — adversarial testing of the guardrails.
- [`docs/runbook.md`](runbook.md) — operating the system.

---

**Next:** [03 · Architecture & Data Flow](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md) — the
full map, with a Mermaid diagram tracing a document from upload to cited answer.
