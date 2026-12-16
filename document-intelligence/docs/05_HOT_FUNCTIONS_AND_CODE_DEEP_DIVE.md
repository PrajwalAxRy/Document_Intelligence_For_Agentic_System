# 05 · Hot Functions & Code Deep Dive

> **Purpose:** the ~12 functions that carry the system. For each: where it lives (file:line),
> what goes in and comes out, a walk through the non-trivial logic, and the edge cases it
> handles. Read [03 · Architecture](03_REPOSITORY_ARCHITECTURE_AND_DATA_FLOW.md) first so you
> know where each sits in the pipeline. Line numbers are current as of writing; if they drift,
> search for the function name.

**The tour, in pipeline order:**
1. [`get_parser` / `resolve_parser_by_name`](#hot-function-1-get_parser--resolve_parser_by_name) — the OCR seam
2. [`ingest_document`](#hot-function-2-ingest_document) — the ingest entrypoint
3. [`run_parse_qa`](#hot-function-3-run_parse_qa) — the mandatory QA gate
4. [`build_tree`](#hot-function-4-build_tree) — the document outline
5. [`chunk_document`](#hot-function-5-chunk_document) — structure-aware chunking
6. [`retrieve`](#hot-function-6-retrieve) — hybrid retrieval
7. [`rrf_fuse`](#hot-function-7-rrf_fuse) — rank fusion
8. [`run_agent`](#hot-function-8-run_agent) — the agent loop
9. [`ground_answer`](#hot-function-9-ground_answer) — the anti-hallucination firewall
10. [`numbers_co_occur_in_a_clause`](#hot-function-10-numbers_co_occur_in_a_clause) — numeric fidelity
11. [`calculate`](#hot-function-11-calculate) — the only arithmetic path
12. [`build_executive_summary`](#hot-function-12-build_executive_summary) — Part A
13. [`get_current_principal`](#hot-function-13-get_current_principal) — auth

---

## Hot function 1 — `get_parser` / `resolve_parser_by_name`

**File:** `backend/app/ingestion/parser.py:472` and `:448`

**Why it's hot:** this is the **OCR seam** — the single decision point that today routes to the
HTML/text parser and tomorrow will route to Mistral OCR. Understanding it dissolves the
confusion about "where's the Mistral OCR?".

**Input:** a `filename`, the raw `bytes`, and optional `settings`.
**Output:** a `Parser` instance — or a raised exception.

**Logic walk (`get_parser`, `:472-499`):**
```python
if settings is not None:
    primary = getattr(settings, "primary_parser", None)      # e.g. "auto" (default)
    if isinstance(primary, str) and primary.strip():
        key = primary.strip().lower()
        if key == "auto":                                    # content-detect HTML vs text
            return _auto_detect(filename, raw)
        return resolve_parser_by_name(key)                   # force a named parser
return _auto_detect(filename, raw)                           # no settings → auto
```
- `"auto"` (the shipped default) → `_auto_detect()` sniffs the bytes/filename: HTML-looking →
  `HTMLParser`, else `TextParser` (`:502-506`).
- `"html"` / `"text"` → **force** that parser.
- `"mistral"` / `"docling"` → `resolve_parser_by_name` raises **`ParserNotImplementedError`**
  (`:459-465`) — a clear, loud error.
- Anything else → `ValueError` (unknown parser).

**Edge cases handled:**
- **Never a silent wrong parser.** Selecting an unbuilt live parser fails loudly rather than
  quietly parsing as HTML and mis-stamping provenance — the whole reason this indirection
  exists.
- **`_is_html` heuristic** (`:416-420`) checks the extension *and* sniffs the first 4KB for
  `<!doctype html`, `<html`, `<body`, or `<table>` so an HTML file without an extension is still
  detected.

**Beginner takeaway:** to "add Mistral OCR," you write a `MistralOCRParser` class satisfying
the `Parser` protocol (`:46-60`) and register it here. Nothing downstream changes. That's the
payoff of the seam. Try the safe version in
[Exercise 3](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#exercise-3-add-a-fake-parser-behind-the-seam).

---

## Hot function 2 — `ingest_document`

**File:** `backend/app/ingestion/service.py:49`

**Why it's hot:** the front door for all ingestion; it enforces idempotency and the mandatory
QA gate.

**Input:** `raw: bytes`, `filename`, a `DocumentStore`, optional `parser`/`settings`.
**Output:** `(doc_version, StoredDocument)`.

**Logic walk:**
1. **Reject empties** — `if not raw: raise ValueError` (`:80`).
2. **Content-address the version** — `doc_version = _content_version(raw)` → `v-<16 hex of
   sha256>` (`:85`, `:29-32`). This is the idempotency key.
3. **Idempotent short-circuit** — if the store already has this version, return it; no re-parse
   (`:88-92`).
4. **Invalidate stale cache scope** for the new version (`:97`).
5. **Select + run parser** through the content-addressed parse cache (`:103-117`) — identical
   bytes + same parser reuse the parsed artifact.
6. **Mandatory Parse QA** — `run_parse_qa(parsed, ...)` (`:121`). Compute `hard_block` (gate
   failed *and* `parse_qa_block_on_fail`) and `indexable = not hard_block` (`:125-131`).
7. **Store** the `StoredDocument` with `needs_review`/`indexable` flags + metadata (`:133-151`).

**Edge cases handled:**
- **Idempotency at two levels** — store-level (step 3) *and* parse-cache-level (step 5).
- **Fail-safe indexing** — a hard-failed parse is stored but `indexable=False`, so
  `qdrant.guard_indexable()` later refuses it. The gate actually blocks indexing, not just by
  accident.
- **Warnings vs. errors** — page warnings set `needs_review` but do *not* block indexing; only
  hard errors do.

---

## Hot function 3 — `run_parse_qa`

**File:** `backend/app/ingestion/parse_qa.py:102`

**Why it's hot:** the guardrail that keeps mis-parsed numbers out of the index. GIGO defense.

**Input:** a `ParsedDocument`, a `confidence_floor`.
**Output:** a `ParseQAReport` (`passed`, per-page `needs_review`, per-table reconciliation,
flat issue list).

**Logic walk:**
- **Coverage** — zero pages / no page objects is a hard `error` (`:129-140`); per page it checks
  empty, garbled, and reading-order (`_coverage_issues`, `:183`).
- **Confidence** — blocks below the floor are `warning`s (`_confidence_issues`, `:264`).
- **Table arithmetic** — `_reconcile_table` (`:288`) cross-foots labelled total rows/columns
  against their components and checks %-of-total *share* columns sum to ~100. All arithmetic
  delegates to `reasoning/numeric.reconcile_total` (Decimal) — never free-hand (`:399`).
- **Verdict** — `passed = not any(error-severity issue)` (`:157`).

**Edge cases handled (this is where the subtlety lives):**
- **Rate columns are not shares.** "Growth %", "YoY %", "Margin %" are per-row rates and must
  **not** be cross-footed against 100 — doing so would wrongly block a clean financials table.
  `_PERCENT_RATE_RE` (`:89`) excludes them; only genuine share columns (`_PERCENT_SHARE_RE`,
  `:76`) are checked.
- **Garble detection** (`_looks_garbled`, `:243`) — long text that's mostly non-alphanumeric is
  flagged as possible OCR mojibake.
- **Reading-order inversion** (`:251`) tolerates a single duplicate/zero but catches a genuine
  out-of-order jump.
- **Rounding tolerance** — totals within `Decimal("0.5")`, percentages within `1.0`pp, so
  reported-rounding doesn't false-fail (`:64-66`).

---

## Hot function 4 — `build_tree`

**File:** `backend/app/structure/tree.py:123`

**Why it's hot:** turns a flat list of blocks into the hierarchy everything else relies on
(section paths, parent expansion, cross-refs).

**Input:** a `ParsedDocument`.
**Output:** a `DocumentTree` (nodes dict, root id, reference edges).

**Logic walk:**
- Walks blocks in reading order maintaining a **heading-level stack**: an `h2` after an `h1`
  becomes its child; a later `h1` pops back up. Paragraphs/tables/footnotes attach to the
  current heading.
- Extracts **cross-reference edges** from text patterns ("See Note 24", "continued on…") via
  `_extract_reference_edges` (`:63`), normalizing anchors ("Note 24" → `note-24`).
- **Two-pass resolution:** edges to not-yet-seen targets get placeholder ids, resolved later
  (`_resolve_unresolved_edges`, `:104`).
- **Propagates page ranges** up the tree post-order so each node's `page_end` covers its
  children (`_propagate_page_ends`, `:274`).

**Edge cases:** headings h5/h6 map down to h4 (`parser.py:94-95`); missing nodes are skipped;
unresolved xref targets simply don't expand rather than crashing.

---

## Hot function 5 — `chunk_document`

**File:** `backend/app/chunking/chunker.py:55`

**Why it's hot:** chunk quality caps retrieval quality. The knobs here are what
[Exercise 1](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md#exercise-1-change-the-chunk-overlap-and-watch-chunks-change)
has you tune.

**Input:** a `ParsedDocument`, its `DocumentTree`, optional `entity_store`,
`max_chunk_chars=3000`, `overlap_chars=200`.
**Output:** `(list[Chunk], ParentMap)`.

**Logic walk:**
- **BFS the tree** from the root (`:81-96`). Only **leaf-content** nodes produce chunks.
- **Tables** → one chunk each via `_make_table_chunk` (`:125`), carrying the structured
  `ParsedTable` object — **never split**.
- **Paragraphs/footnotes** → `_split_text` (`:160`): slice into ≤`max_chunk_chars` windows,
  preferring a sentence boundary (last `.` past the halfway point, `:176-178`), then advance
  `start = end - overlap_chars` so consecutive chunks **overlap** (`:200`).
- Every chunk gets full `ChunkMetadata` (page, section, section_path, node_id, entities,
  references, bbox, char_count) and its ancestor chain in the `ParentMap`.

**Edge cases handled:**
- **Overlap can't stall.** If `end - overlap_chars <= start`, it jumps to `end` and breaks
  (`:200-202`) — no infinite loop when `overlap_chars ≥ max_chunk_chars` (an important thing to
  know before you crank the overlap knob in Exercise 1).
- **Whitespace-only nodes** are skipped (`:107`).
- **Table with no cells** falls back to the node text or is dropped if empty (`:136-138`).

**Invariants enforced (from `:1-9`):** tables never split, chunks respect section boundaries,
full provenance on every chunk, complete coverage.

---

## Hot function 6 — `retrieve`

**File:** `backend/app/retrieval/retriever.py:41` (uncached body at `:110`)

**Why it's hot:** the retrieval entrypoint — the whole "find the right chunks" pipeline.

**Input:** `query`, `doc_version`, a `chunk_map`, a `bm25_index`, `top_k=10`, plus toggles
(`rerank`, `expand`) and injectable handles (`qdrant_client`, `reranker`) for testing.
**Output:** ranked `list[SearchResult]` with full provenance.

**Logic walk (`_retrieve_uncached`, `:110-171`):**
1. `assert_hyde_off(cfg)` — **non-negotiable guard** that HyDE is disabled (`:74`).
2. Fetch `candidates = top_k * 3` (`:125`) so rerank/expand have material to work with.
3. **Dense search** (`:128-138`) — wrapped in try/except: a Qdrant/embeddings failure logs a
   warning and yields `[]` rather than crashing.
4. **BM25 search** (`:141`) — co-primary, always runs (pure in-memory).
5. **RRF fusion** of the two lists (`:144`) — see next function.
6. **Rerank** (`:147-155`) — Cohere cross-encoder if enabled; on failure, fall back to the
   RRF top-k.
7. **Expand** (`:158-159`) — parent/table/xref.

The outer `retrieve()` (`:41`) wraps this in `cached_retrieve` keyed by `(doc_version,
normalized query, top_k, rerank, expand)`.

**Edge cases handled:**
- **Graceful degradation** — dense failure (no OpenAI key, Qdrant down) doesn't sink the query;
  BM25 carries it. This is exactly what the verified eval run showed: `dense_hits=0` with
  `sparse_hits=30`, still returning results.
- **Rerank failure isolated** — a Cohere outage falls back to fused order.
- **HyDE guard uses a real `raise`**, not `assert`, so it survives `python -O`.

---

## Hot function 7 — `rrf_fuse`

**File:** `backend/app/retrieval/rrf.py:17`

**Why it's hot:** the elegant little formula that lets dense and BM25 be *co-primary* without
one drowning the other.

**Input:** a list of ranked `SearchResult` lists, `top_k`, smoothing `k=60`.
**Output:** one merged, deduped, RRF-sorted list labelled `source="hybrid"`.

**Logic walk:**
```python
for ranked_list in result_lists:
    for rank, result in enumerate(ranked_list, start=1):
        scores[cid] += 1.0 / (k + rank)     # a chunk's score sums its 1/(k+rank) across lists
        meta.setdefault(cid, result)        # keep provenance from the first list to contain it
fused = sorted(scores.items(), by score desc)[:top_k]
```
**Why it works:** a chunk ranked #1 in BM25 and #1 in dense scores `2/(60+1)`; a chunk that's #1
in only one list scores `1/61`. Rank *position* matters, raw scores (which aren't comparable
across dense/BM25) don't. A chunk absent from a list simply contributes nothing from it
(≈ infinite rank).

**Edge cases:** duplicates across lists are merged by `chunk_id`; the smoothing constant `k=60`
(the standard value) dampens the influence of very high ranks.

---

## Hot function 8 — `run_agent`

**File:** `backend/app/reasoning/agent.py:217`

**Why it's hot:** the Part-B orchestrator — the loop that plans retrieval, does math via tools,
and hands off to grounding.

**Input:** a `question`, a `ToolContext` (chunk_map, indexes, tree, entities, tables, web
provider), optional settings/system/model.
**Output:** a fully-structured `AgentAnswer`.

**Logic walk:**
1. **Budget setup** — `budget = agent_max_tool_calls` (default 12), `max_iterations = budget +
   1` (one extra to compose after being told to stop) (`:241-244`).
2. **The loop** (`:259-315`): each iteration calls `llm.tool_call(...)`.
   - **String response** → the model composed a final answer; break (`:282-284`).
   - **Tool response** → `dispatch(name, ctx, args)` runs the tool; results accumulate
     (`:298-303`); a degraded tool sets `retrieval_degraded` (`:306-307`); calc results are
     captured and their `[calc-N]` markers surfaced into the transcript (`:308-314`).
   - **Budget bite** (`:260-263`, `:294-296`): once `tool_calls_used >= budget`, inject the
     "stop and answer now" instruction; if the model tries *another* tool anyway, break and
     compose from what's gathered.
3. **LLM outage** — the `tool_call` is wrapped in try/except; a failure sets `llm_degraded` and
   breaks (`:273-279`) → graceful abstention, not a crash.
4. **Compose fallback** (`:321-327`) — if the loop ended with no answer, `_compose_fallback`
   writes one from gathered evidence (or empty → grounding abstains).
5. **Ground** — `grounding.ground_answer(final_text, doc_results, calc_results=…)` (`:328-330`).
6. **Attach web citations** — only web facts the model referenced via `[web-N]`, after grounding
   (`_attach_web_citations`, `:331`).
7. **Return** `AgentAnswer` stamped with a `VersionManifest` (`:346-360`).

**Edge cases handled:**
- **Runaway prevention** — the budget guarantees termination.
- **degraded vs. abstention** — an infra outage (`retrieval_degraded`/`llm_degraded`) is
  reported distinctly from a confident "not in document", so an outage is never mistaken for
  evidence of absence.
- **Web can't leak in** — web results are collected separately and only ever attached as
  `source_class=web` *after* document grounding; never fed to `ground_answer` as document
  evidence.

---

## Hot function 9 — `ground_answer`

**File:** `backend/app/reasoning/grounding.py:629`

**Why it's hot:** **the anti-hallucination firewall.** If you understand one function in this
repo, make it this one.

**Input:** the generated `answer` (one cited claim per line), the retrieved `results`, optional
`calc_results`.
**Output:** a `GroundedAnswer` — surviving cited claims, or a first-class abstention.

**Logic walk:**
- **Phase 1 — fulfilment** (`:678-683`): `parse_claims` splits the answer into
  `(text, [markers])`. No substantive claims → abstain.
- **Phase 2 — per claim** (`:691-781`):
  1. **Structural check** (`structural_check`, `:516`) — do the cited chunk ids resolve to
     *actually retrieved* spans? No markers → dropped `uncited`; unresolvable markers → dropped
     `unresolved`.
  2. **Support check** (`support_check`, `:551`) — an LLM entailment call asks, strictly, "does
     this evidence support this claim? YES/NO + confidence." Parsing is **fail-closed**: the
     verdict line must be *exactly* `YES`, and a YES without a confidence strictly above the
     floor is treated as unsupported (`_parse_support_response`, `:574`).
  3. **Numeric-fidelity gate** (`_numbers_all_accounted`, `:316`) — applied **regardless of the
     judge's verdict**, because the judge is the weakest link on numbers. Every numeric literal
     in the claim must appear verbatim in the cited span *or* be the exact value of a
     referenced calc.
  4. **Decision** (`:728-781`): supported + numbers-accounted → keep; unsupported but
     calc-backed + accounted → keep via calculation; else → drop.
- **Abstention heuristic** (`:783-809`): abstain if nothing survives, or fewer than
  `MIN_GROUNDED_FRACTION=0.5` of claims survived, or mean confidence <
  `MIN_MEAN_CONFIDENCE=0.5`.

**Edge cases handled:**
- **Fabricated number with a lenient judge** — "Revenue was 999 crore [chunk-1]" against a span
  saying 100 crore is dropped even if the LLM verifier said YES (`:754-765`). This is the
  crown-jewel guarantee.
- **Full text, not excerpt** — support is checked against the full retrieved span, not the
  truncated display excerpt (`:697-703`), so a claim supported beyond the excerpt cutoff isn't
  wrongly dropped.
- **Calc linkage is explicit** — a claim borrows a computed value only by citing the exact
  `[calc-N]` that produced it *and* asserting that value; no "any value matches any calc"
  pooling (`_referenced_calcs`, `:290`; `_calc_matches_claim`, `:504`).

---

## Hot function 10 — `numbers_co_occur_in_a_clause`

**File:** `backend/app/reasoning/numeric_text.py:918`

**Why it's hot:** the deepest numeric-fidelity check — shared by **both** grounding and the
summarizer, so the two can never diverge. This is the subtlest logic in the codebase; the
module docstrings are worth reading in full.

**Input:** the `claim_text` and the `evidence_text`.
**Output:** `bool` — does every figure the claim asserts co-occur with its label (and fiscal
period) inside a *single clause* of the evidence?

**Why whole-span membership isn't enough:** a span "Revenue was 120 crore and profit was 20
crore" would wrongly support "Profit was 120 crore" — because `120` appears *somewhere* and
"profit" appears *somewhere else*. The fix is clause-level attribution.

**Logic walk:**
1. Extract the claim's **typed figures** (value + unit-kind), **label-head anchors** (metric
   words, minus qualifiers/hedges), and **fiscal periods** (`:954-963`).
2. **Ambiguity check** (`:979`): count distinct metric figures in the span across *all* kinds
   (`_candidate_metric_figure_count`). If ≤1, the span is unambiguous → fall to the lenient
   whole-span check (`_whole_span_supports`, `:1021`).
3. **Positional lists** (`:991-993`): detect "A and B were X and Y respectively" constructions
   (`_detect_positional_list`) and require the claim's label to bind to the *positionally
   correct* figure.
4. **Strict clause gate** (`:1002-1018`): otherwise split the evidence into clauses (`clauses`,
   `:731`) and require, for every claim figure, one clause containing that exact figure (value
   AND kind), the claim's label-head anchors, and a compatible period.

**Edge cases handled (a sampler — each has a both-directions test):**
- **Metric swap** — profit⇄revenue sharing a figure → dropped.
- **Wrong-year** — "120 crore in FY23" against "…120 crore in FY22 and 150 crore in FY23" →
  dropped.
- **Scale** — "120 crore" ≠ "120 lakh" (100× error) via the separate scale gate; but "120
  crore" ≡ "120 Cr" (spelled vs. abbreviated) survives (`units.parse_scale`).
- **Count vs. percentage** — "EBITDA margin was 120%" ≠ span "EBITDA was 120 crore" (typed-kind
  distinguishes `%` from bare).
- **Faithful paraphrase tolerated** — "It reported revenue of 120 crore" / "The Company's
  revenue was 120 crore" / "Total revenue was 120 crore" all still bind (qualifier/hedge/
  reporting-verb words are stripped from the label head, `:365-437`).
- **Label-internal "and"** — "Property, plant and equipment was 450 crore" is *not* shredded
  into false coordination (`_split_on_coordinating_and`, `:701`).
- **Fiscal-year digits don't leak** — `FY23` never contributes a spurious `23`
  (`strip_fiscal_years`, `:92`).

> If you change anything here, the repo's rule is: **every change needs a both-directions
> test** (one that should pass, one that should fail). This file is why the grounding gate can
> be trusted on numbers.

---

## Hot function 11 — `calculate`

**File:** `backend/app/reasoning/tools.py:453` (delegates to `reasoning/numeric.py`)

**Why it's hot:** the **only** arithmetic path. The model never does free-hand math into a
grounded answer.

**Input:** an `expression` string (numbers the model read from cited cells), optional `unit`,
optional `operand_provenance` (source-cell bindings).
**Output:** a `ToolOutput` carrying a deterministic `CalcResult`, or a refusal.

**Logic walk:**
- Coerce provenance dicts fail-soft (`_parse_operand_provenance`, `:429`) — a garbled
  provenance record is skipped, never crashes the calc.
- Route to `numeric.calculate(...)` which evaluates the expression **exactly** (Decimal) via a
  safe evaluator.
- **`NumericGuardError`** (unit mismatch, div-by-zero, …) → a refusal `ToolOutput` with
  `provenance_summary="calc:flagged:<kind>"` (`:483-489`).
- **`ValueError`** (disallowed/malformed expression) → a refusal, no arithmetic done
  (`:490-498`).

**Edge cases handled:**
- **A calc citation attests only the deterministic operation** — "this expression yields this
  value" — not that the operands are document-grounded. Groundedness of the operands is enforced
  *separately* by `ground_answer` (a free-hand operand that never appears in cited evidence
  can't survive). The docstring (`:473-478`) is explicit about this division of responsibility.
- **Flagged calcs are never collected** as admissible (`agent.py:_collect_calc`, `:133`), so an
  unsafe figure can't become citable.

---

## Hot function 12 — `build_executive_summary`

**File:** `backend/app/reasoning/summarizer.py:353`

**Why it's hot:** Part A — the faithful, cited summary — with the same "trust nothing" rigor as
chat.

**Input:** a `HierarchicalSummaryStore` (pre-built section/chapter/document summaries).
**Output:** an `ExecutiveSummary` (overview + sections + surviving cited claims + coverage).

**Logic walk:**
1. Gather the **faithfulness pool** — the claims already existing in the underlying grounded
   summaries (`:371`).
2. Ask the LLM to compose (`_compose_exec_summary`, `:270`) reusing only those facts (JSON out,
   parsed defensively).
3. For **each composed claim** (`:392-403`): drop if non-substantive; drop if no resolvable
   citation; drop if not `_supported_by_pool`.
4. `_supported_by_pool` (`:226`) is **two-stage, fail-closed**: a cheap deterministic prefilter
   (lexical overlap + clause-level numeric co-occurrence) finds candidate source claims, then
   the **same LLM entailment backstop** grounding uses must confirm one entails the composed
   claim.
5. Compute citation coverage over survivors (`:421`).

**Edge cases handled:**
- **Polarity/antonym blindness closed** — the prefilter can't see a negation flip ("is NOT
  profitable" vs. "is profitable"), so the entailment backstop is required before keeping a
  claim (`:236-244`).
- **The free-flowing overview is explicitly ungrounded** — `overview_grounded=False` (`:442`)
  so no caller treats it as audited; the audited content is the per-section `cited_claims`.
- **Metric-swap protection** reuses `numbers_co_occur_in_a_clause` — the same
  [hot function 10](#hot-function-10-numbers_co_occur_in_a_clause).

---

## Hot function 13 — `get_current_principal`

**File:** `backend/app/api/security.py:185`

**Why it's hot:** the auth gate on every request — the reason confidential RHPs stay
confidential.

**Input:** the request's `Authorization` header (via FastAPI), the principal provider, audit
store, settings.
**Output:** a `Principal` (id + roles + allowed doc ids), or a raised 401.

**Logic walk:**
- If `auth_enabled=False` **and** environment is development → return a dev admin (`:185+`).
- If `auth_dev_bypass` and no token → dev admin (local convenience only).
- Otherwise: extract the bearer token (`_extract_bearer`, `:175`), resolve it via the provider
  using **constant-time HMAC comparison** (`:115`), audit the outcome. Missing/invalid → 401,
  with an audited failure (`_audit_auth_failure`, `:236`).

**Edge cases handled:**
- **Tokens never stored in plaintext** — only salted SHA-256 hashes (`hash_token`, `:52`); logs
  record a non-reversible fingerprint (`redact_secret`).
- **Deny-by-default authorization** — `authorize_document` (`:255`) and `ScopedDocumentStore`
  (`:327`) ensure out-of-scope documents can't even be *probed* via citation resolution (they
  404, not 403, so existence doesn't leak).
- **Insecure modes refused outside dev** — enforced upstream by `config.py`'s validator, so
  this function can trust the environment invariant.

---

## How the hot functions chain together

```
ingest_document ─► get_parser ─► (Parser) ─► run_parse_qa ─► store
                                                              │
build_tree ─► chunk_document ─► embed ─► Qdrant + BM25 ◄──────┘

run_agent ─► retrieve ─► rrf_fuse ─► (rerank/expand)
        └─► calculate (tool)
        └─► ground_answer ─► numbers_co_occur_in_a_clause
                          └─► AgentAnswer  (or abstention)

build_executive_summary ─► support_check + numbers_co_occur_in_a_clause  (shared with grounding)

get_current_principal  guards every API entrypoint above.
```

**Next:** [06 · Onboarding, Debugging & Hands-On](06_ONBOARDING_DEBUGGING_AND_HANDS_ON_GUIDE.md)
— get it running, set breakpoints in these exact functions, and do three guided exercises.
