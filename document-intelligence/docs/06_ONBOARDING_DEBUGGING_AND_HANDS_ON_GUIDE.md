# 06 · Onboarding, Debugging & Hands-On Guide

> **Purpose:** get you from "just cloned this" to "confidently modifying the pipeline." A
> reading order, a setup guide, a practical debugging playbook (with real breakpoints in the
> [hot functions](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md)), and three hands-on exercises. The
> commands here are the ones **verified working on the project maintainer's Windows box** —
> where they differ from the README, that's called out.

---

## 1. A reading order to master this codebase

Don't read files alphabetically. Follow the *data flow*. Here's a path that builds
understanding layer by layer:

**Day 1 — the mental model (no code yet)**
1. This suite, docs [01](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md) →
   [02](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md) →
   [03](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md). Internalize the pipeline and the
   Mistral-OCR-is-deferred reality.
2. `CLAUDE.md` and `README.md` at the repo root — the maintainer's own framing.

**Day 2 — the contracts, then the entrypoints**
3. `backend/app/models/document.py` and `models/chunks.py` — the two data shapes everything
   passes around. Read these *before* the logic; they're the vocabulary.
4. `backend/app/ingestion/parser.py` — see the OCR seam
   ([hot fn 1](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-1-get_parser--resolve_parser_by_name))
   and the shipping HTML/text parser.
5. `backend/app/ingestion/service.py` — how a document becomes stored + validated.

**Day 3 — retrieval and reasoning (the heart)**
6. `backend/app/retrieval/retriever.py` → `rrf.py` → `reranker.py` → `expansion.py`.
7. `backend/app/reasoning/agent.py` → `tools.py` → `grounding.py`. Read the docstrings — they
   are unusually complete.
8. Skim `backend/app/reasoning/numeric_text.py` — don't try to absorb it all; just understand
   *what* it protects against ([hot fn 10](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-10-numbers_co_occur_in_a_clause)).

**Day 4 — the edges**
9. `backend/app/api/` (routers + `security.py` + `dependencies.py`) — the HTTP surface.
10. `eval/run_eval.py` + `eval/gate.py` — how quality is measured.
11. Pick one test file matching a layer you like (e.g. `tests/test_grounding.py`) and read it —
    tests are the best usage examples in this repo.

**Rule of thumb:** when a file overwhelms you, read its **module docstring** and its **function
docstrings** first. This codebase documents *why*, not just *what* — that's where the
understanding is.

---

## 2. Local setup

### 2.1 Prerequisites

- **Python 3.14** (the venv is already at `backend/.venv`).
- **[uv](https://github.com/astral-sh/uv)** (the package manager the project uses).
- Optional: Docker + Docker Compose (only needed for the full stack with Qdrant/Postgres).
- API keys — see next section. **You need none of them to run the tests.**

### 2.2 Configuring API keys

Copy the template and fill in what you have:

```bash
cd /c/Projects/Document_Intelligence/document-intelligence
cp .env.example .env
# edit .env
```

**What each key unlocks** (from `.env.example` and `core/config.py`):

| Key | Required? | Unlocks | Without it |
|-----|-----------|---------|-----------|
| `ANTHROPIC_API_KEY` | **Yes, to boot** | Generation + judging | App refuses to start |
| `OPENAI_API_KEY` | No | Dense/semantic embeddings | Dense search degrades; BM25 carries retrieval |
| `COHERE_API_KEY` | No | Cross-encoder rerank | Rerank stage skipped |
| `MISTRAL_API_KEY` | No | **[DEFERRED]** OCR — not wired yet | HTML/text parser runs |
| `VOYAGEAI_API_KEY` | No | Finance-tuned embeddings (alt provider) | Use OpenAI or degrade |

> **You do not need any keys to explore, run tests, or do the exercises below** — the test
> suite injects dummy keys automatically (`backend/tests/conftest.py`) and the eval harness
> runs BM25-only when embeddings are unavailable.

### 2.3 Running the tests (the important part)

From `CLAUDE.md`, there are two equivalent entrypoints. **Heads-up from real experience on this
box:** `uv run ...` may try to re-sync dependencies from PyPI, and if the network/TLS is
restricted it fails with an `invalid peer certificate` error before any test runs. The
reliable form on this machine is the **direct venv Python**:

```bash
cd backend

# ✅ Verified-working on this box (no dependency re-sync):
./.venv/Scripts/python.exe -m pytest -q            # full suite: 604 passed, 4 skipped
./.venv/Scripts/python.exe -m pytest tests/test_grounding.py     # one file
./.venv/Scripts/python.exe -m pytest -k numeric                  # by keyword

# Per README (works if uv can reach PyPI):
uv run pytest
```

The 4 skipped tests are **live-key-gated** (they need `RUN_LIVE=1` + real keys) — that's
expected, not a failure. If you see failures instead, something is genuinely broken; read the
first traceback, not the last.

Lint/type (same substitution applies if `uv run` can't sync):

```bash
./.venv/Scripts/python.exe -m ruff check .
./.venv/Scripts/python.exe -m black --check .
./.venv/Scripts/python.exe -m mypy app
```

### 2.4 Running the eval harness (see real retrieval numbers)

From the project subtree root (`document-intelligence/`):

```bash
python eval/run_eval.py --pipeline retrieval
```

`run_eval.py` re-execs itself under `backend/.venv`, so it works from a bare shell. A **verified
real run** produced (with no embeddings key, so BM25-only):

```
slice         n       P     R   MRR
factual       8   0.150 0.750 0.650
table        13   0.185 0.923 0.718
synthesis     8   0.200 0.938 0.713
OVERALL      36   0.179 0.879 0.698
```

That overall **recall@k ≈ 0.879 / MRR ≈ 0.698** is your baseline to compare against in
[Exercise 2](#exercise-2-break-retrieval-on-purpose-and-watch-the-metrics-move). (Precision
looks low because the hermetic corpus has few relevant chunks per question — recall/MRR are the
signals that matter here; see [`docs/eval_thresholds.md`](eval_thresholds.md).)

### 2.5 The offline demo (ingest → chunk → index, no server)

```bash
cd backend
./.venv/Scripts/python.exe scripts/seed.py --skip-index    # ingest + chunk the sample doc
```

`seed.py` degrades gracefully: it completes ingest + chunk even when Qdrant / an embeddings key
is absent, and reports what it couldn't index. This is the fastest way to watch the ingestion
pipeline run end to end.

### 2.6 (Optional) The full stack

```bash
export ANTHROPIC_API_KEY=sk-ant-...
docker-compose -f infra/docker-compose.yml up --build
#   backend  → http://localhost:8000  (OpenAPI docs at /docs)
#   frontend → http://localhost:5173
```

You don't need this for any exercise below.

---

## 3. Practical debugging guide

### 3.1 The one fact that makes debugging easy

**The LLM is reached only through `backend/app/core/llm.py`.** So to make the *entire* agent +
grounding pipeline deterministic in a debugger or test, you monkeypatch `llm.complete` and
`llm.tool_call`. Every test in the repo does this — copy the pattern from
`tests/test_agent.py` or `tests/test_grounding.py`.

### 3.2 Where to set breakpoints (by what you're investigating)

| Symptom / question | Breakpoint | Why |
|--------------------|-----------|-----|
| "Which parser ran? Why did `mistral` error?" | `ingestion/parser.py:489` (`get_parser`) | See the config-driven branch taken |
| "Why was my document flagged `needs_review`?" | `ingestion/parse_qa.py:157` (`passed = ...`) | Inspect `all_issues` — which check failed |
| "Are my chunks the shape I expect?" | `chunking/chunker.py:118` (chunk append loop) | Inspect each `Chunk` + its metadata |
| "Why did retrieval miss the right chunk?" | `retrieval/retriever.py:144` (after `rrf_fuse`) | Compare `dense_results` vs `sparse_results` vs `fused` |
| "Why did the agent stop / loop?" | `reasoning/agent.py:260` (`forced = ...`) | Watch `tool_calls_used` vs `budget` |
| "Why did my answer abstain / drop a claim?" | `reasoning/grounding.py:691` (per-claim loop) | Step through structural → support → numeric gates |
| "Why was a *number* dropped?" | `reasoning/numeric_text.py:979` (`ambiguous = ...`) | The subtle metric-swap/scale logic |
| "Why a 401/403?" | `api/security.py:185` (`get_current_principal`) | Inspect token resolution + scope |

### 3.3 Inspecting intermediate outputs

- **Structured logs are your friend.** The system logs JSON events at every stage:
  `ingest_done`, `parse_qa_done`, `retrieve_done`, `agent_done`, `grounding_accept` /
  `grounding_abstain`. In the verified eval run you can literally see
  `retrieve_done dense_hits=0 sparse_hits=30 final=10` per query. Set `LOG_LEVEL=DEBUG` in
  `.env` for more.
- **Dump a `ParsedDocument`** in a REPL to see what the parser extracted:
  ```bash
  cd backend
  ./.venv/Scripts/python.exe -c "
  from app.ingestion.parser import get_parser
  raw = open('../eval/sample_docs/tiger.html','rb').read()
  doc = get_parser('tiger.html', raw).parse(raw, doc_id='tiger', doc_version='v1', filename='tiger.html')
  print('pages', doc.total_pages, 'blocks', len(doc.all_blocks()), 'tables', len(doc.all_tables()))
  print(doc.all_blocks()[0])
  "
  ```
- **Watch the agent's tool calls:** every call is recorded as a `ToolCallRecord` on the returned
  `AgentAnswer.tool_calls` (with a `provenance_summary`). Print that list to see exactly what
  the agent did and in what order.
- **Trace an API request:** each request is wrapped in `core/tracing.py::request_trace()`, which
  emits a `RequestTrace` with retrieval hits, tool calls, citation coverage, and abstention. Grep
  logs for the `request_id`.

### 3.4 Common gotchas

- **`uv run` fails with a TLS/certificate error** → use `./.venv/Scripts/python.exe -m ...`
  instead (§2.3). The deps are already installed in the venv; you don't need a re-sync.
- **`ParserNotImplementedError` on ingest** → you set `PRIMARY_PARSER=mistral`/`docling`. That's
  **by design** (the adapter isn't built). Use `auto`/`html`/`text`
  (`parser.py:441-465`).
- **App won't boot** → `ANTHROPIC_API_KEY` is missing, or you set `AUTH_ENABLED=false` /
  `AUTH_DEV_BYPASS=true` with `ENVIRONMENT` not `development` (the validator refuses it,
  `config.py:207-219`).
- **Dense search returns nothing / logs `dense_search_failed`** → no OpenAI key or Qdrant not
  running. Retrieval still works via BM25 (co-primary). This is graceful degradation, not a bug.
- **"Where are the PDFs?"** → there are none yet. The sample doc is `tiger.html`, a TimescaleDB
  web article standing in for a real (confidential) RHP. PDF/OCR is the deferred design target.
- **A test seems flaky** → it isn't; the suite is hermetic. A "flaky" result usually means you
  left real keys in the environment and a test hit the network. Guard live paths with
  `RUN_LIVE`.

---

## 4. Hands-on exercises

Each exercise is self-contained, uses the real code, and has an "expected result" so you know
it worked. Do them in order. **Revert your changes after each** (`git checkout -- <file>`).

### Exercise 1 — Change the chunk overlap and watch chunks change

**Goal:** feel how chunking parameters shape retrieval inputs
([hot fn 5](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md#hot-function-5-chunk_document)).

**Steps:**
1. Run this to see the *current* chunking of the sample doc:
   ```bash
   cd backend
   ./.venv/Scripts/python.exe -c "
   from app.ingestion.parser import get_parser
   from app.structure.tree import build_tree
   from app.chunking.chunker import chunk_document
   raw = open('../eval/sample_docs/tiger.html','rb').read()
   doc = get_parser('tiger.html', raw).parse(raw, doc_id='tiger', doc_version='v1', filename='tiger.html')
   tree = build_tree(doc)
   for mc, ov in [(3000,200),(800,0),(800,400)]:
       chunks,_ = chunk_document(doc, tree, max_chunk_chars=mc, overlap_chars=ov)
       print(f'max_chunk_chars={mc:>4} overlap={ov:>3} -> {len(chunks):>3} chunks; '
             f'first char_count={chunks[0].metadata.char_count if chunks else 0}')
   "
   ```
2. **Observe:** smaller `max_chunk_chars` → *more* chunks; larger `overlap_chars` → *more*
   chunks still (text repeats across boundaries).
3. **Now push it:** add `(500, 500)` to the list. Overlap equals chunk size. Notice it **doesn't
   hang** — the loop guard at `chunker.py:200-202` (`start = end - overlap_chars if ... else
   end`) prevents the infinite loop that a naive implementation would hit.

**What you learned:** the trade-off — more overlap means a boundary-straddling sentence is more
findable, but you store and embed more (redundant) text. And you saw a real edge case
(overlap ≥ chunk size) handled defensively. **Revert:** you didn't edit a file, so nothing to
undo.

---

### Exercise 2 — Break retrieval on purpose and watch the metrics move

**Goal:** prove to yourself the eval harness has *teeth* (no "green theater") and see how RRF
weighting affects results.

**Steps:**
1. Capture the baseline (from `document-intelligence/`):
   ```bash
   python eval/run_eval.py --pipeline retrieval
   ```
   Note the OVERALL line (baseline ≈ `R 0.879  MRR 0.698`).
2. Open `backend/app/retrieval/rrf.py`. Change the smoothing constant from `_K = 60` to
   `_K = 1` (this over-weights top ranks and distorts fusion).
3. Re-run the eval. **Observe** the OVERALL recall/MRR shift — the harness *measures* the change
   rather than blindly passing.
4. **Revert** `rrf.py` (`git checkout -- backend/app/retrieval/rrf.py`) and, for a bigger
   effect, try instead editing `retrieval/retriever.py` to search the *wrong* way: temporarily
   set `candidates = 1` at `retriever.py:125`. Re-run — recall should drop noticeably because
   there's almost nothing to fuse/rerank.

**What you learned:** the eval numbers are real signals tied to retrieval behavior; the corpus
is deterministically chunked (`eval/corpus.py`) so wrong retrieval genuinely loses recall. This
is exactly the property that lets the CI gate (`eval/gate.py`) catch regressions. **Revert all
edits.**

---

### Exercise 3 — Add a fake parser behind the seam

**Goal:** experience *why* the OCR seam is powerful — add a new parser with **zero downstream
changes**, mirroring exactly how a real `MistralOCRParser` would be added.

**Steps:**
1. Open `backend/app/ingestion/parser.py`. Add a tiny parser class near `TextParser`:
   ```python
   class ShoutParser:
       """Demo parser: like TextParser but UPPERCASES everything. Satisfies the Parser protocol."""
       name = "shout"

       def parse(self, raw: bytes, *, doc_id: str, doc_version: str, filename: str) -> ParsedDocument:
           doc = TextParser().parse(raw, doc_id=doc_id, doc_version=doc_version, filename=filename)
           for page in doc.pages:
               for block in page.blocks:
                   block.text = block.text.upper()
           return doc
   ```
2. Register it so config can select it — add to `_OFFLINE_PARSERS` (`parser.py:428-431`):
   ```python
   _OFFLINE_PARSERS: dict[str, type[Parser]] = {
       "html": HTMLParser,
       "text": TextParser,
       "shout": ShoutParser,   # <-- add
   }
   ```
3. Prove it works via the config-driven path (no downstream code touched):
   ```bash
   cd backend
   ./.venv/Scripts/python.exe -c "
   from app.ingestion.parser import resolve_parser_by_name
   p = resolve_parser_by_name('shout')
   doc = p.parse(b'hello world\n\nsecond paragraph', doc_id='d', doc_version='v1', filename='x.txt')
   print(doc.parser, '->', doc.all_blocks()[0].text)
   "
   # expected:  shout -> HELLO WORLD
   ```
4. **Contrast with the deferred parsers:** now run the same with `resolve_parser_by_name('mistral')`
   — you'll get `ParserNotImplementedError`. That's the difference between a *built* adapter and
   a *declared-but-deferred* one.

**What you learned:** adding a parser is purely local — implement the `Parser` protocol, register
it, done. Chunking, indexing, retrieval, and grounding never knew a new parser appeared. This is
*exactly* the work required to wire up Mistral OCR (plus PDF handling + the API call inside
`parse()`). You've now done the shape of the repo's most-wanted future feature. **Revert:**
`git checkout -- backend/app/ingestion/parser.py`.

---

## 5. Where to go next

- **Understand the guardrails deeply:** re-read
  [05 · Hot Functions](05_HOT_FUNCTIONS_AND_CODE_DEEP_DIVE.md), especially `ground_answer` and
  `numbers_co_occur_in_a_clause`, then read `tests/test_grounding.py` and `tests/test_numeric.py`
  to see the both-directions tests.
- **Understand the quality bar:** [`docs/eval_thresholds.md`](eval_thresholds.md) and
  [`docs/judge_calibration.md`](judge_calibration.md).
- **Understand the confidentiality posture:** [`docs/data_handling.md`](data_handling.md) and
  [`docs/redteam.md`](redteam.md).
- **Operate it:** [`docs/runbook.md`](runbook.md).
- **Contribute the headline feature:** build the `MistralOCRParser` adapter (Exercise 3 is the
  template) and the PDF ingest path. See what's deferred in `to_do_user.md` §C/§D and
  [02 · Future Improvements](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md#8-future-architectural-improvements-a-roadmap-for-the-curious).

---

**You've reached the end of the suite.** Loop back to
[01 · Conceptual Foundations](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md) any time you hit a
term you're unsure of — the [glossary](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#9-beginner-friendly-glossary)
is there for exactly that. Happy hacking. 🐯
