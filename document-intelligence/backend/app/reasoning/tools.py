"""Agent tool layer — provenance-bearing tools for the Part B orchestrator (Milestone 4.4).

Every tool here returns results that carry **resolvable provenance** — a
document ``chunk_id``/page/section/bbox, a table cell reference, or (for web
results) a URL. The agent (:mod:`app.reasoning.agent`) plans over these tools via
native tool-calling; the grounding layer then enforces that only cited claims
survive into the final answer.

Design contract (Draft2 §Part B / Stage 9-11)
---------------------------------------------
- **BM25 is co-primary**, not a fallback: ``search_semantic`` (dense) and
  ``search_bm25`` (sparse) are separate first-class tools.
- **ALL arithmetic goes through** :mod:`app.reasoning.numeric` / table-QA. The
  ``calculate`` tool is the ONLY arithmetic path — the model chooses the formula,
  the deterministic calculator computes the value. No free-hand LLM math.
- **Web search is a DISTINCT cited source class.** It lives behind a swappable
  :class:`WebSearchProvider` (mirroring the reranker pattern). Results are tagged
  ``source_class=web`` and carry a URL; they are never merged into the document
  result stream and can never silently override a document fact. The default
  :class:`NullWebSearchProvider` returns nothing, so the system runs with no key.
- **Every tool result is provenance-bearing**; the agent records a compact
  provenance summary per call for the audit trail.

Each tool is a plain callable ``(ctx: ToolContext, **args) -> ToolOutput`` and is
registered in :data:`TOOLS` alongside its Anthropic tool-definition schema
(:data:`TOOL_DEFINITIONS`), so the set exposed to the model and the set the agent
can dispatch never drift apart.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.core.metrics import get_metrics
from app.indexing.bm25 import BM25Index
from app.models.chunks import Chunk, ChunkType
from app.models.document import ParsedDocument, ParsedTable
from app.models.entities import EntityStore, EntityType
from app.models.grounding import Citation, SourceClass
from app.models.numeric import CalcResult, CellProvenance, NumericGuardError, TableAnswer
from app.models.retrieval import SearchResult
from app.models.structure import DocumentTree
from app.reasoning import numeric, table_qa

log = get_logger(__name__)


# ── Web search: swappable provider (mirrors the Reranker pattern) ─────────────


@dataclass(frozen=True)
class WebResult:
    """A single web-search hit — a DISTINCT cited source class.

    Carries a resolvable URL (its provenance) and is tagged ``source_class=web``
    so it can never be confused with, or silently override, a document fact.
    """

    title: str
    url: str
    snippet: str
    source_class: SourceClass = SourceClass.web


@runtime_checkable
class WebSearchProvider(Protocol):
    """Protocol for all web-search implementations (swappable via config)."""

    def search(self, query: str, *, top_k: int = 5) -> list[WebResult]:
        """Return up to ``top_k`` web results, each carrying a URL."""
        ...


class NullWebSearchProvider:
    """Default provider: returns no results.

    Lets the whole system run with no web-search key. When web search is disabled
    (the default) the agent simply has no external facts to draw on — it answers
    from the document or abstains, never fabricates.
    """

    def search(self, query: str, *, top_k: int = 5) -> list[WebResult]:  # noqa: ARG002
        log.debug("web_search_null", query_len=len(query))
        return []


def get_web_search_provider(settings: Settings | None = None) -> WebSearchProvider:
    """Resolve the configured web-search provider.

    Only the null provider ships by default (no key required). A real provider is
    wired the same way the reranker is — a single config change plus an adapter
    satisfying :class:`WebSearchProvider`. Web search stays disabled unless
    ``web_search_enabled`` is explicitly turned on.

    Fail-fast when misconfigured: if web search is ENABLED but the configured
    provider name is unknown/unimplemented, this raises rather than silently
    returning the null (no-op) provider. A silent no-op would look identical to a
    genuine "the web had nothing", masking a config error. When web search is
    DISABLED, the null provider is the correct, intended behaviour.
    """
    cfg = settings or get_settings()
    if not cfg.web_search_enabled:
        return NullWebSearchProvider()
    if cfg.web_search_provider == "null":
        return NullWebSearchProvider()
    # Web search is enabled but no adapter matches the configured provider name.
    # Fail loudly so the misconfiguration is caught, not masked as empty results.
    raise ValueError(
        "web_search_enabled=True but web_search_provider="
        f"{cfg.web_search_provider!r} is unknown/unimplemented. Configure a "
        "supported provider (currently only 'null') or disable web search."
    )


# ── Tool context + output ──────────────────────────────────────────────────────


@dataclass
class ToolContext:
    """Everything the tools need to resolve a query against one document version.

    All heavy/external handles (Qdrant client, BM25 index, tree, entity store,
    tables) are injected here so tools stay pure above the infra boundary and
    tests can supply in-memory fixtures. Any handle may be ``None``; the
    corresponding tool then returns an empty, non-crashing result.
    """

    doc_version: str
    settings: Settings
    chunk_map: dict[str, Chunk] = field(default_factory=dict)
    bm25_index: BM25Index | None = None
    tree: DocumentTree | None = None
    entity_store: EntityStore | None = None
    tables: dict[str, ParsedTable] = field(default_factory=dict)
    document: ParsedDocument | None = None
    web_provider: WebSearchProvider | None = None
    qdrant_client: Any | None = None


@dataclass
class ToolOutput:
    """Structured, provenance-bearing result of a single tool call.

    ``results`` are document-sourced :class:`SearchResult` objects (usable
    directly by the grounding layer). ``web_results`` are kept SEPARATE so web
    facts never merge into the document stream. ``text`` is a compact rendering
    for the model transcript, and ``provenance_summary`` is the audit-trail note.
    """

    results: list[SearchResult] = field(default_factory=list)
    web_results: list[WebResult] = field(default_factory=list)
    calc: CalcResult | TableAnswer | None = None
    text: str = ""
    provenance_summary: str = ""
    ok: bool = True
    error: str | None = None
    # Distinguishes an INFRA OUTAGE (backend unreachable/misconfigured) from a
    # clean not-in-document result. An empty ``results`` with ``degraded=True``
    # means retrieval could not run — the agent must NOT read that as "the
    # document does not contain this" and must not treat it as a confident
    # abstention signal.
    degraded: bool = False


# ── Rendering helpers ─────────────────────────────────────────────────────────


def _render_result(r: SearchResult) -> str:
    md = r.metadata
    loc = f"page {md.page_start}" + (f"–{md.page_end}" if md.page_end != md.page_start else "")
    if md.section:
        loc += f", {md.section}"
    excerpt = r.text.strip().replace("\n", " ")
    if len(excerpt) > 400:
        excerpt = excerpt[:400].rstrip() + "…"
    return f"[{r.chunk_id}] ({loc}) {excerpt}"


def _render_results(results: list[SearchResult]) -> str:
    if not results:
        return "No matching document passages found."
    return "\n".join(_render_result(r) for r in results)


def _provenance_summary(results: list[SearchResult]) -> str:
    if not results:
        return "no results"
    return "chunks=" + ",".join(r.chunk_id for r in results[:8])


# ── Retrieval tools ───────────────────────────────────────────────────────────


def search_semantic(ctx: ToolContext, *, query: str, top_k: int = 8) -> ToolOutput:
    """Dense semantic search over the indexed document (Qdrant)."""
    from app.retrieval.dense import dense_search

    try:
        results = dense_search(
            query,
            ctx.doc_version,
            top_k=top_k,
            settings=ctx.settings,
            client=ctx.qdrant_client,
        )
    except Exception as exc:  # Qdrant unavailable / misconfigured — degrade, don't crash.
        # An infra outage here (wrong collection, auth failure, unreachable
        # Qdrant) would otherwise masquerade as an empty, not-in-document result
        # and thus as a clean abstention. Surface it as an explicit degraded
        # signal — on the ToolOutput, in the metrics registry, and at warning with
        # the error CLASS — so a masked outage is observable, not silent.
        get_metrics().record_retrieval_degraded()
        log.warning(
            "search_semantic_degraded",
            error_class=type(exc).__name__,
            error=str(exc),
        )
        return ToolOutput(
            text=(
                "Semantic search is temporarily unavailable (retrieval backend "
                "degraded); this is NOT evidence that the document lacks the answer."
            ),
            provenance_summary="degraded",
            ok=False,
            error=str(exc),
            degraded=True,
        )
    return ToolOutput(
        results=results,
        text=_render_results(results),
        provenance_summary=_provenance_summary(results),
    )


def search_bm25(ctx: ToolContext, *, query: str, top_k: int = 8) -> ToolOutput:
    """BM25 sparse search — co-primary with dense; best for exact tokens.

    Exact-token queries (ISINs, "Regulation X", dates) resolve here even when
    dense retrieval misses them.
    """
    from app.retrieval.sparse import bm25_search

    if ctx.bm25_index is None:
        # BM25 is co-primary; an absent index is a wiring/infra gap, not evidence
        # the document lacks the answer. Surface it as degraded (like
        # search_semantic's backend-failure path) — on the ToolOutput, in the
        # metrics registry, and at warning — so a masked co-primary outage is
        # observable, not silently read as a clean not-in-document abstention.
        get_metrics().record_retrieval_degraded()
        log.warning("search_bm25_degraded", reason="no bm25 index")
        return ToolOutput(
            text=(
                "BM25 search is unavailable (no sparse index; retrieval backend "
                "degraded); this is NOT evidence that the document lacks the answer."
            ),
            provenance_summary="degraded",
            ok=False,
            error="no bm25 index",
            degraded=True,
        )
    results = bm25_search(query, ctx.bm25_index, ctx.chunk_map, top_k=top_k)
    return ToolOutput(
        results=results,
        text=_render_results(results),
        provenance_summary=_provenance_summary(results),
    )


def search_tables(ctx: ToolContext, *, query: str, top_k: int = 8) -> ToolOutput:
    """Search restricted to table chunks — the entry point for table-QA.

    Uses BM25 over the corpus and filters to table chunks so the model can locate
    the right table before routing numbers through ``calculate``.
    """
    from app.retrieval.sparse import bm25_search

    if ctx.bm25_index is None:
        # Symmetric with search_bm25: falling back to an unscored chunk_map scan
        # when the sparse index is absent is a degraded retrieval path, not a clean
        # result. Emit degraded (metric + warning + flag) so a masked co-primary
        # outage is observable rather than read as a confident table hit.
        get_metrics().record_retrieval_degraded()
        log.warning("search_tables_degraded", reason="no bm25 index")
        table_chunks = [
            SearchResult.from_chunk(c, score=0.0, source="tables")
            for c in ctx.chunk_map.values()
            if c.is_table
        ][:top_k]
        return ToolOutput(
            results=table_chunks,
            text=_render_results(table_chunks),
            provenance_summary=_provenance_summary(table_chunks),
            degraded=True,
        )
    raw = bm25_search(query, ctx.bm25_index, ctx.chunk_map, top_k=top_k * 3)
    results = [r for r in raw if r.metadata.content_type == ChunkType.table][:top_k]
    return ToolOutput(
        results=results,
        text=_render_results(results),
        provenance_summary=_provenance_summary(results),
    )


def follow_reference(ctx: ToolContext, *, chunk_id: str) -> ToolOutput:
    """Follow cross-reference edges ("See Note 24") from a chunk to its targets.

    Resolves outgoing :class:`~app.models.structure.ReferenceEdge` entries via the
    DocumentTree and returns the chunk(s) at each target node.
    """
    if ctx.tree is None:
        return ToolOutput(
            text="Cross-reference following is unavailable (no document tree).",
            provenance_summary="unavailable",
            ok=False,
            error="no tree",
        )
    chunk = ctx.chunk_map.get(chunk_id)
    if chunk is None or not chunk.metadata.node_id:
        return ToolOutput(
            text=f"No resolvable node for chunk {chunk_id!r}.",
            provenance_summary="no node",
            ok=False,
            error="unresolved chunk",
        )
    node_id = chunk.metadata.node_id
    results: list[SearchResult] = []
    for edge in ctx.tree.outgoing_edges(node_id):
        for c in ctx.chunk_map.values():
            if c.metadata.node_id == edge.target_id:
                results.append(SearchResult.from_chunk(c, score=0.0, source="xref"))
                break
    return ToolOutput(
        results=results,
        text=_render_results(results),
        provenance_summary=_provenance_summary(results),
    )


def find_entity(ctx: ToolContext, *, name: str, entity_type: str | None = None) -> ToolOutput:
    """Look up an entity (company, director, investor, …) with source provenance."""
    from app.structure.entities import find_entity as _find_entity

    if ctx.entity_store is None:
        return ToolOutput(
            text="Entity lookup is unavailable (no entity store).",
            provenance_summary="unavailable",
            ok=False,
            error="no entity store",
        )
    etype: EntityType | None = None
    if entity_type:
        try:
            etype = EntityType(entity_type)
        except ValueError:
            etype = None
    entities = _find_entity(ctx.entity_store, name, entity_type=etype)
    if not entities:
        return ToolOutput(text=f"No entity matching {name!r} was found.", provenance_summary="none")

    lines: list[str] = []
    prov_parts: list[str] = []
    for ent in entities:
        span = ent.spans[0] if ent.spans else None
        loc = (
            f"page {span.page}" + (f", {span.section}" if span and span.section else "")
            if span
            else "no span"
        )
        lines.append(f"{ent.name} ({ent.entity_type}) — {ent.description or ''} [{loc}]")
        prov_parts.append(f"{ent.entity_id}@{loc}")
    return ToolOutput(
        text="\n".join(lines),
        provenance_summary="entities=" + "; ".join(prov_parts[:6]),
    )


def retrieve_page(ctx: ToolContext, *, page: int) -> ToolOutput:
    """Return all chunks on a given page (chunks carry page/section/bbox provenance)."""
    results = [
        SearchResult.from_chunk(c, score=0.0, source="page")
        for c in ctx.chunk_map.values()
        if c.metadata.page_start <= page <= c.metadata.page_end
    ]
    results.sort(key=lambda r: r.metadata.page_start)
    return ToolOutput(
        results=results,
        text=_render_results(results),
        provenance_summary=_provenance_summary(results),
    )


# ── Web search tool (distinct source class) ───────────────────────────────────


def web_search(ctx: ToolContext, *, query: str, top_k: int = 5) -> ToolOutput:
    """Search the web — a DISTINCT cited source class, never a document fact.

    Results are returned in ``web_results`` (kept separate from document
    ``results``), tagged ``source_class=web`` and carrying a URL. The agent
    labels them as web-sourced and never lets them override a conflicting
    document fact.
    """
    provider = ctx.web_provider or get_web_search_provider(ctx.settings)
    results = provider.search(query, top_k=top_k)
    if not results:
        return ToolOutput(
            text="Web search returned no results (or is disabled).",
            provenance_summary="web:none",
        )
    # Emit an explicit [web-N] marker per result so the model can *reference* a
    # specific web fact in its answer. Only referenced web facts are attached as
    # citations (see agent._attach_web_citations) — unused web hits are consulted,
    # not cited.
    lines = [f"[web-{i}] {r.title} — {r.snippet} (source: {r.url})" for i, r in enumerate(results)]
    return ToolOutput(
        web_results=results,
        text="\n".join(lines),
        provenance_summary="web=" + ",".join(r.url for r in results[:5]),
    )


# ── Calculator tool (the ONLY arithmetic path) ────────────────────────────────


def _parse_operand_provenance(
    raw: list[dict[str, Any]] | None,
) -> list[CellProvenance]:
    """Coerce model-supplied operand-provenance dicts into :class:`CellProvenance`.

    Fail-soft: malformed or incomplete entries are skipped rather than crashing the
    tool — a missing/garbled provenance record must not stop the deterministic
    calculation from running (the surrounding claim's numbers are still gated by the
    grounding layer). Well-formed entries are recorded so the calc citation can
    resolve each operand back to its source cell.
    """
    if not raw:
        return []
    cells: list[CellProvenance] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        try:
            cells.append(CellProvenance(**entry))
        except Exception:  # pragma: no cover - defensive; skip malformed entries
            continue
    return cells


def calculate(
    ctx: ToolContext,
    *,
    expression: str,
    unit: str | None = None,
    operand_provenance: list[dict[str, Any]] | None = None,
) -> ToolOutput:  # noqa: ARG001
    """Evaluate arithmetic deterministically — the ONLY arithmetic path.

    The model supplies a formula string (numbers it has already read from cited
    cells); this routes through :func:`app.reasoning.numeric.calculate`, which
    computes the value exactly. LLMs never do free-hand arithmetic.

    ``operand_provenance`` optionally binds the operands to the source cells they
    were read from; when supplied it is recorded on the resulting
    :class:`~app.models.numeric.CalcResult` (and thus on the calculation citation).
    Prefer :func:`calculate_from_table` for cell-bound math — it reads numbers
    straight from arithmetic-checked cells rather than trusting operands the model
    transcribed into the expression.

    Note on groundedness: a calc citation attests only the DETERMINISTIC operation
    (this exact expression yields this exact value). It does NOT by itself vouch
    that the operands are document-grounded. That is enforced separately by the
    grounding layer: the surrounding claim must still have every non-calc number
    span-supported (see :func:`app.reasoning.grounding.ground_answer`), so a
    free-hand operand that never appears in cited evidence cannot survive.
    """
    provenance = _parse_operand_provenance(operand_provenance)
    try:
        result = numeric.calculate(expression, unit=unit, provenance=provenance)
    except NumericGuardError as exc:
        return ToolOutput(
            text=f"Calculation refused: {exc.flag.message}",
            provenance_summary=f"calc:flagged:{exc.flag.kind}",
            ok=False,
            error=exc.flag.message,
        )
    except ValueError as exc:
        # Disallowed / malformed expression rejected by the safe evaluator —
        # surface it without doing any arithmetic ourselves.
        return ToolOutput(
            text=f"Calculation refused: {exc}",
            provenance_summary="calc:rejected",
            ok=False,
            error=str(exc),
        )
    unit_str = f" {result.unit}" if result.unit else ""
    return ToolOutput(
        calc=result,
        text=f"{expression} = {result.value}{unit_str}",
        provenance_summary=f"calc:{expression}={result.value}",
    )


def calculate_from_table(
    ctx: ToolContext,
    *,
    table_id: str,
    row_label: str,
    col_label: str,
) -> ToolOutput:
    """Look up an exact value from a structured table cell via table-QA.

    Numbers are read from the arithmetic-checked :class:`ParsedTable` cells (never
    from prose) and carry full cell provenance (table/page/row/col/bbox).
    """
    table = ctx.tables.get(table_id)
    if table is None:
        return ToolOutput(
            text=f"No table {table_id!r} is available.",
            provenance_summary="table:missing",
            ok=False,
            error="unknown table",
        )
    answer = table_qa.lookup_value(
        table,
        question=f"{row_label} / {col_label}",
        row_label=row_label,
        col_label=col_label,
    )
    if answer.abstained:
        flag = answer.flags[0].message if answer.flags else "cell not found"
        return ToolOutput(
            calc=answer,
            text=f"Table lookup refused: {flag}",
            provenance_summary="table:flagged",
            ok=False,
            error=flag,
        )
    prov = answer.provenance[0] if answer.provenance else None
    prov_note = (
        f"table={prov.table_id},page={prov.page},cell=({prov.row},{prov.col})" if prov else "table"
    )
    unit = f" {answer.unit}" if answer.unit else ""
    return ToolOutput(
        calc=answer,
        text=f"{row_label} @ {col_label} = {answer.value}{unit}",
        provenance_summary=prov_note,
    )


# ── Summarization tool ────────────────────────────────────────────────────────


def summarize_section(ctx: ToolContext, *, node_id: str) -> ToolOutput:
    """Summarize a section (faithful, cited) from its chunks.

    Wraps the Milestone 2.4 section summarizer. Every returned claim carries a
    page/section citation drawn from the section's own chunks.
    """
    from app.chunking import summaries as summaries_mod

    if ctx.tree is None or ctx.document is None:
        return ToolOutput(
            text="Section summarization is unavailable (no tree/document).",
            provenance_summary="unavailable",
            ok=False,
            error="no tree/document",
        )
    chunks = list(ctx.chunk_map.values())
    summary = summaries_mod._summarize_section(node_id, ctx.tree, chunks, ctx.document)
    if summary is None:
        return ToolOutput(
            text=f"No section summary could be produced for node {node_id!r}.",
            provenance_summary="none",
            ok=False,
            error="no summary",
        )
    claim_lines = [f"- {c.text} (page={c.page}, section={c.section})" for c in summary.cited_claims]
    prov = ",".join(f"p{c.page}" for c in summary.cited_claims if c.page is not None)
    return ToolOutput(
        text=summary.text + ("\n" + "\n".join(claim_lines) if claim_lines else ""),
        provenance_summary=(f"summary:{node_id}:{prov}" if prov else f"summary:{node_id}"),
    )


# ── Citation helpers (web = distinct class) ───────────────────────────────────


def web_citation(result: WebResult, index: int) -> Citation:
    """Build a web-class :class:`Citation` from a web result.

    Web citations carry a URL and ``source_class=web`` — never document
    provenance — so they are always visibly distinct from document facts.
    """
    return Citation(
        chunk_id=f"web-{index}",
        source_class=SourceClass.web,
        url=result.url,
        excerpt=result.snippet,
    )


# ── Registry: implementations + Anthropic tool-definition schemas ─────────────

# name → callable(ctx, **args) -> ToolOutput
_ToolFn = Callable[..., ToolOutput]
TOOLS: dict[str, _ToolFn] = {
    "search_semantic": search_semantic,
    "search_bm25": search_bm25,
    "search_tables": search_tables,
    "follow_reference": follow_reference,
    "find_entity": find_entity,
    "retrieve_page": retrieve_page,
    "web_search": web_search,
    "calculate": calculate,
    "calculate_from_table": calculate_from_table,
    "summarize_section": summarize_section,
}


def _str_prop(desc: str) -> dict[str, str]:
    return {"type": "string", "description": desc}


def _int_prop(desc: str) -> dict[str, str]:
    return {"type": "integer", "description": desc}


# Anthropic tool format: {"name", "description", "input_schema": {json schema}}.
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_semantic",
        "description": (
            "Dense semantic search over the document. Use for conceptual / "
            "paraphrased questions. Returns passages with resolvable [chunk_id] "
            "and page/section provenance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": _str_prop("Natural-language search query."),
                "top_k": _int_prop("Max passages to return (default 8)."),
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_bm25",
        "description": (
            "BM25 keyword search over the document — co-primary with semantic "
            "search. Prefer for exact tokens: ISINs, regulation numbers, dates, "
            "proper names. Returns passages with [chunk_id] provenance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": _str_prop("Keyword / exact-token query."),
                "top_k": _int_prop("Max passages to return (default 8)."),
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_tables",
        "description": (
            "Search restricted to table chunks. Use to locate the right financial "
            "table before reading numbers. Returns table passages with provenance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": _str_prop("What the table should contain."),
                "top_k": _int_prop("Max table passages (default 8)."),
            },
            "required": ["query"],
        },
    },
    {
        "name": "follow_reference",
        "description": (
            "Follow cross-reference edges ('See Note 24') from a chunk to the "
            "chunks they point to. Use for cross-section questions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "chunk_id": _str_prop("The [chunk_id] whose references to follow."),
            },
            "required": ["chunk_id"],
        },
    },
    {
        "name": "find_entity",
        "description": (
            "Look up a named entity (company, director, investor, subsidiary, "
            "law/regulation, metric) and its source spans."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": _str_prop("Entity name (case-insensitive substring)."),
                "entity_type": _str_prop(
                    "Optional type filter: company|person|investor|director|"
                    "subsidiary|law_regulation|financial_metric|risk|date|"
                    "shareholding|other."
                ),
            },
            "required": ["name"],
        },
    },
    {
        "name": "retrieve_page",
        "description": "Return all chunks on a specific page number, with provenance.",
        "input_schema": {
            "type": "object",
            "properties": {"page": _int_prop("1-based page number.")},
            "required": ["page"],
        },
    },
    {
        "name": "web_search",
        "description": (
            "Search the WEB for external context. Web facts are a SEPARATE, "
            "clearly-labelled source class and must NEVER override a document "
            "fact. Use only when the document cannot answer and external context "
            "is genuinely needed. Returns titled snippets with URLs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": _str_prop("Web search query."),
                "top_k": _int_prop("Max web results (default 5)."),
            },
            "required": ["query"],
        },
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate an arithmetic expression EXACTLY. This is the ONLY way to "
            "produce a number from other numbers — never do arithmetic yourself. "
            "Supply numbers you have already read from cited cells. Optionally bind "
            "each operand to its source cell via operand_provenance; prefer "
            "calculate_from_table when the operands come straight from a table."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": _str_prop("Arithmetic expression, e.g. '(120-100)/100*100'."),
                "unit": _str_prop("Optional unit label for the result, e.g. '%'."),
                "operand_provenance": {
                    "type": "array",
                    "description": (
                        "Optional source-cell provenance for the operands used in the "
                        "expression, so each number resolves back to its cell."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "table_id": _str_prop("Source table identifier."),
                            "page": _int_prop("1-based page number of the cell."),
                            "row": _int_prop("Row index of the cell."),
                            "col": _int_prop("Column index of the cell."),
                            "label": _str_prop("Optional human label for the cell."),
                        },
                        "required": ["table_id", "page", "row", "col"],
                    },
                },
            },
            "required": ["expression"],
        },
    },
    {
        "name": "calculate_from_table",
        "description": (
            "Read one exact value from a structured table cell (table-QA). Numbers "
            "come from arithmetic-checked cells, never prose, and carry cell "
            "provenance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "table_id": _str_prop("Table identifier."),
                "row_label": _str_prop("Row label to match."),
                "col_label": _str_prop("Column header to match."),
            },
            "required": ["table_id", "row_label", "col_label"],
        },
    },
    {
        "name": "summarize_section",
        "description": ("Produce a faithful, cited summary of a section given its tree node id."),
        "input_schema": {
            "type": "object",
            "properties": {"node_id": _str_prop("The document-tree node id of the section.")},
            "required": ["node_id"],
        },
    },
]

# Sanity: the schemas exposed to the model and the dispatch registry must match.
assert {d["name"] for d in TOOL_DEFINITIONS} == set(
    TOOLS
), "TOOL_DEFINITIONS and TOOLS registry are out of sync"


def dispatch(name: str, ctx: ToolContext, arguments: dict[str, Any]) -> ToolOutput:
    """Dispatch a tool call by name with the model-supplied arguments.

    Unknown tools and bad arguments never crash the agent loop — they return a
    non-ok :class:`ToolOutput` the agent can surface and continue from.
    """
    fn = TOOLS.get(name)
    if fn is None:
        return ToolOutput(
            text=f"Unknown tool {name!r}.",
            provenance_summary="unknown-tool",
            ok=False,
            error="unknown tool",
        )
    try:
        return fn(ctx, **arguments)
    except TypeError as exc:  # bad / missing arguments from the model
        return ToolOutput(
            text=f"Bad arguments for {name!r}: {exc}",
            provenance_summary="bad-args",
            ok=False,
            error=str(exc),
        )
    except Exception as exc:  # pragma: no cover - defensive; tools guard their own infra
        log.warning("tool_dispatch_failed", tool=name, error=str(exc))
        return ToolOutput(
            text=f"Tool {name!r} failed: {exc}",
            provenance_summary="error",
            ok=False,
            error=str(exc),
        )


__all__ = [
    "WebResult",
    "WebSearchProvider",
    "NullWebSearchProvider",
    "get_web_search_provider",
    "ToolContext",
    "ToolOutput",
    "TOOLS",
    "TOOL_DEFINITIONS",
    "dispatch",
    "web_citation",
]
