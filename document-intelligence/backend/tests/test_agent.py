"""Tests for Milestone 4.4 — Part B agent orchestrator & tools.

Run with ``pytest -k agent``. Fully hermetic: no API keys, no Qdrant, no network.
The LLM tool-call loop is monkeypatched with scripted responses, the grounding
support check is monkeypatched to a deterministic verdict, and web search uses a
fake in-memory provider. Assertions are on structure / citations / flags — never
on generated prose.

Coverage (maps to the milestone DoD):
- loop guard: an LLM that always calls a tool halts at the budget, sets
  ``budget_exceeded``, and never raises;
- factual Q: a document citation is resolvable on the final answer;
- numeric Q: arithmetic is routed through the ``calculate`` tool (no free-hand
  number survives un-cited);
- web precedence: a fake web fact that conflicts with a doc chunk stays labelled
  ``source_class=web`` and never overrides the authoritative document fact;
- abstention: a not-in-doc question with empty retrieval abstains via grounding;
- tools carry resolvable provenance.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from app.core import llm
from app.core.config import get_settings
from app.models.chunks import Chunk, ChunkMetadata, ChunkType
from app.reasoning import agent, grounding
from app.reasoning import tools as tools_mod
from app.reasoning.tools import NullWebSearchProvider, ToolContext, WebResult
from app.retrieval.sparse import build_bm25_index

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _chunk(chunk_id: str, text: str, *, page: int = 5, node_id: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            doc_id="rhp-1",
            doc_version="v1",
            parser="mistral",
            page_start=page,
            page_end=page,
            section="Financials",
            section_path="Chapter 3 > Financials",
            node_id=node_id or chunk_id,
            content_type=ChunkType.text,
            bbox=[10.0, 20.0, 30.0, 40.0],
        ),
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        _chunk("chunk-1", "The company operates three manufacturing plants in India."),
        _chunk("chunk-2", "Revenue was 120 crore in FY23 and 100 crore in FY22."),
        _chunk("chunk-3", "The promoter holds 55% of the equity share capital."),
    ]


@pytest.fixture
def ctx(chunks: list[Chunk]) -> ToolContext:
    chunk_map = {c.chunk_id: c for c in chunks}
    return ToolContext(
        doc_version="v1",
        settings=get_settings(),
        chunk_map=chunk_map,
        bm25_index=build_bm25_index(chunks),
        web_provider=NullWebSearchProvider(),
    )


def _script_tool_call(monkeypatch: pytest.MonkeyPatch, responses: Sequence[object]) -> list[dict]:
    """Feed ``tool_call`` a scripted sequence; capture the messages it sees.

    Each element is either a ToolResult dict (a tool call) or a str (final text).
    When exhausted, keeps returning the last element (so an always-tool script
    exercises the loop guard).
    """
    calls: list[dict] = []
    state = {"i": 0}

    def fake_tool_call(messages, tools, **_kwargs):  # type: ignore[no-untyped-def]
        calls.append({"messages": list(messages)})
        i = state["i"]
        if i < len(responses):
            state["i"] += 1
            return responses[i]
        return responses[-1]

    monkeypatch.setattr(llm, "tool_call", fake_tool_call)
    return calls


def _always_support(monkeypatch: pytest.MonkeyPatch, supported: bool = True) -> None:
    """Force the grounding support check to a deterministic verdict."""

    def fake(_claim: str, _evidence: str) -> tuple[bool, float]:
        return (supported, 0.9 if supported else 0.0)

    monkeypatch.setattr(grounding, "support_check", fake)


# ── Loop guard ────────────────────────────────────────────────────────────────


def test_agent_guard(monkeypatch: pytest.MonkeyPatch, ctx: ToolContext) -> None:
    """An LLM that always calls a tool must halt at the budget, not run away."""
    # Always return a tool call — never a final string.
    always_tool = {
        "tool_name": "search_bm25",
        "arguments": {"query": "revenue"},
        "raw": None,
    }
    _script_tool_call(monkeypatch, [always_tool])
    _always_support(monkeypatch, supported=True)

    cfg = get_settings().model_copy(update={"agent_max_tool_calls": 4})
    answer = agent.run_agent("What is the revenue?", ctx, settings=cfg)

    assert answer.budget_exceeded is True
    assert answer.tool_calls_used == 4  # stops exactly at the cap
    assert len(answer.tool_calls) == 4
    # No exception, and a structured answer is still returned.
    assert isinstance(answer.tool_calls_used, int)


# ── Factual question ──────────────────────────────────────────────────────────


def test_agent_factual_citation(monkeypatch: pytest.MonkeyPatch, ctx: ToolContext) -> None:
    """A factual answer carries a resolvable document citation."""
    script = [
        {
            "tool_name": "search_bm25",
            "arguments": {"query": "manufacturing plants"},
            "raw": None,
        },
        "The company operates three manufacturing plants. [chunk-1]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=True)

    answer = agent.run_agent("How many plants does the company operate?", ctx)

    assert answer.abstained is False
    assert answer.tool_calls_used == 1
    assert answer.budget_exceeded is False
    # A resolvable document citation.
    doc_cites = [c for c in answer.citations if c.source_class.value == "document"]
    assert doc_cites
    cite = doc_cites[0]
    assert cite.chunk_id == "chunk-1"
    assert cite.page_start == 5
    assert cite.section == "Financials"


# ── Numeric question routes through calculate ─────────────────────────────────


def test_agent_numeric_uses_calculator(monkeypatch: pytest.MonkeyPatch, ctx: ToolContext) -> None:
    """Arithmetic goes through the calculate tool; the result carries provenance."""
    script = [
        {
            "tool_name": "search_bm25",
            "arguments": {"query": "revenue FY23 FY22"},
            "raw": None,
        },
        {
            "tool_name": "calculate",
            "arguments": {"expression": "(120-100)/100*100", "unit": "%"},
            "raw": None,
        },
        # The computed 20% is NOT stated verbatim in chunk-2 (it states 120 and 100
        # crore), so the claim must cite the calc that produced it via [calc-0] — the
        # numeric-fidelity gate (batch-H finding 2) no longer trusts a judge YES to
        # admit a figure absent from the span and uncited to a calc.
        "Revenue grew 20% year over year. [chunk-2] [calc-0]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=True)

    answer = agent.run_agent("What was revenue growth from FY22 to FY23?", ctx)

    # The calculate tool was actually invoked (only arithmetic path).
    calc_calls = [t for t in answer.tool_calls if t.tool_name == "calculate"]
    assert len(calc_calls) == 1
    assert calc_calls[0].ok is True
    assert "20" in calc_calls[0].provenance_summary  # deterministic calc value
    # The surviving claim is grounded to a document chunk.
    assert answer.abstained is False
    assert any(c.chunk_id == "chunk-2" for c in answer.citations)


def test_agent_calc_number_survives_via_calculation_citation(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A calculated figure the prose span does NOT literally state still survives —
    admitted via a source_class=calculation citation carrying the CalcResult's
    provenance, not via lexical entailment."""
    script = [
        {"tool_name": "search_bm25", "arguments": {"query": "revenue"}, "raw": None},
        {
            "tool_name": "calculate",
            "arguments": {"expression": "(120-100)/100*100", "unit": "%"},
            "raw": None,
        },
        # chunk-2 states 120 and 100 crore but NOT the computed 20%; the model
        # references the calc result explicitly via [calc-0].
        "Revenue grew 20% year over year. [chunk-2] [calc-0]",
    ]
    _script_tool_call(monkeypatch, script)
    # The entailment judge does NOT find "20%" in the span → would drop without
    # the calculation source class.
    _always_support(monkeypatch, supported=False)

    answer = agent.run_agent("What was revenue growth?", ctx)

    assert answer.abstained is False
    calc_cites = [c for c in answer.citations if c.source_class.value == "calculation"]
    assert calc_cites
    prov = calc_cites[0].calc_provenance
    assert prov is not None
    from decimal import Decimal

    assert Decimal(prov.result) == Decimal("20")  # exact deterministic value
    assert prov.expression == "(120-100)/100*100"
    # The surviving claim still carries its document citation for context.
    assert any(c.chunk_id == "chunk-2" for c in answer.citations)


def test_agent_freehand_number_without_calc_dropped(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A number that was NEVER computed by the calculator and is not entailed by
    the span remains inadmissible — no calculation provenance rescues it."""
    script = [
        {"tool_name": "search_bm25", "arguments": {"query": "revenue"}, "raw": None},
        # No calculate call; the model just asserts a fabricated growth figure.
        "Revenue grew 37% year over year. [chunk-2]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=False)  # span does not entail 37%

    answer = agent.run_agent("What was revenue growth?", ctx)

    assert answer.abstained is True
    assert not any(c.source_class.value == "calculation" for c in answer.citations)
    assert "37" not in answer.answer_text


def test_agent_calc_value_collision_without_reference_dropped(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """End-to-end: a calc produces 20, but the model states an UNRELATED '20%'
    claim without referencing [calc-0]. Pure value collision must not admit it —
    the claim is dropped and the answer abstains."""
    script = [
        {"tool_name": "search_bm25", "arguments": {"query": "revenue"}, "raw": None},
        {
            "tool_name": "calculate",
            "arguments": {"expression": "(120-100)/100*100", "unit": "%"},
            "raw": None,
        },
        # No [calc-0] reference; the span (about revenue) does not entail a payout ratio.
        "The dividend payout ratio is 20%. [chunk-2]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=False)

    answer = agent.run_agent("What is the dividend payout ratio?", ctx)

    assert answer.abstained is True
    assert not any(c.source_class.value == "calculation" for c in answer.citations)


def test_agent_calc_marker_surfaced_in_transcript(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """The agent surfaces a [calc-N] marker in the transcript after a calc tool
    runs, so the model can reference the exact computed figure."""
    script = [
        {
            "tool_name": "calculate",
            "arguments": {"expression": "(120-100)/100*100", "unit": "%"},
            "raw": None,
        },
        "Revenue grew 20% year over year. [chunk-2] [calc-0]",
    ]
    calls = _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=False)

    agent.run_agent("What was revenue growth?", ctx)

    # The transcript the model saw for its final compose contains the [calc-0] marker.
    final_messages = calls[-1]["messages"]
    transcript = "\n".join(m["content"] for m in final_messages)
    assert "[calc-0]" in transcript


def test_calculate_tool_is_only_arithmetic_path(ctx: ToolContext) -> None:
    """The calculate tool computes exactly and refuses unsafe expressions."""
    out = tools_mod.calculate(ctx, expression="(120-100)/100*100", unit="%")
    assert out.ok is True
    assert out.calc is not None
    assert out.calc.value == tools_mod.numeric._to_decimal(20)

    bad = tools_mod.calculate(ctx, expression="__import__('os')")
    assert bad.ok is False  # rejected by the safe evaluator, no crash


def test_calculate_tool_records_operand_provenance(ctx: ToolContext) -> None:
    """When operand cell-provenance is supplied, it is recorded on the CalcResult
    so each operand resolves back to its source cell (finding 2)."""
    out = tools_mod.calculate(
        ctx,
        expression="(120-100)/100*100",
        unit="%",
        operand_provenance=[
            {"table_id": "t1", "page": 42, "row": 1, "col": 2, "label": "FY23 revenue"},
            {"table_id": "t1", "page": 42, "row": 1, "col": 1, "label": "FY22 revenue"},
        ],
    )
    assert out.ok is True
    assert out.calc is not None
    assert len(out.calc.provenance) == 2
    assert out.calc.provenance[0].table_id == "t1"
    assert out.calc.provenance[0].page == 42
    # A malformed provenance entry is skipped, not fatal; the calc still runs.
    out2 = tools_mod.calculate(
        ctx,
        expression="1+1",
        operand_provenance=[{"garbage": True}],
    )
    assert out2.ok is True
    assert out2.calc is not None
    assert out2.calc.provenance == []


# ── Web precedence: web never overrides a document fact ───────────────────────


class _FakeWebProvider:
    """Returns a web fact that CONFLICTS with the document, to test precedence."""

    def search(self, query: str, *, top_k: int = 5) -> list[WebResult]:  # noqa: ARG002
        return [
            WebResult(
                title="News: Two plants",
                url="https://example.com/news",
                snippet="The company operates only TWO plants, according to a news report.",
            )
        ]


def test_agent_web_never_overrides_document(
    monkeypatch: pytest.MonkeyPatch, chunks: list[Chunk]
) -> None:
    """A conflicting web fact stays web-classed and never overrides the doc fact."""
    chunk_map = {c.chunk_id: c for c in chunks}
    ctx = ToolContext(
        doc_version="v1",
        settings=get_settings(),
        chunk_map=chunk_map,
        bm25_index=build_bm25_index(chunks),
        web_provider=_FakeWebProvider(),
    )
    script = [
        {"tool_name": "search_bm25", "arguments": {"query": "plants"}, "raw": None},
        {
            "tool_name": "web_search",
            "arguments": {"query": "company plants count"},
            "raw": None,
        },
        # The model composes from the DOCUMENT fact (authoritative), not the web,
        # and does NOT reference the web result (no [web-N] marker).
        "The company operates three manufacturing plants. [chunk-1]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=True)

    answer = agent.run_agent("How many plants does the company have?", ctx)

    # The authoritative, grounded claim is the document's "three".
    assert answer.abstained is False
    doc_cites = [c for c in answer.citations if c.source_class.value == "document"]
    assert any(c.chunk_id == "chunk-1" for c in doc_cites)
    assert "three" in answer.answer_text.lower()

    # The conflicting web fact was consulted but NOT referenced, so it is not
    # attached as a citation — and it certainly never overrode the document.
    web_cites = [c for c in answer.citations if c.source_class.value == "web"]
    assert not web_cites
    assert "two" not in answer.answer_text.lower()
    # No document citation ever silently carries the web's URL.
    assert all(c.url is None for c in doc_cites)


def test_agent_referenced_web_fact_is_cited(
    monkeypatch: pytest.MonkeyPatch, chunks: list[Chunk]
) -> None:
    """A web fact the model actually references via [web-0] IS attached as a
    distinct source_class=web citation carrying its URL."""
    chunk_map = {c.chunk_id: c for c in chunks}
    ctx = ToolContext(
        doc_version="v1",
        settings=get_settings(),
        chunk_map=chunk_map,
        bm25_index=build_bm25_index(chunks),
        web_provider=_FakeWebProvider(),
    )
    script = [
        {"tool_name": "search_bm25", "arguments": {"query": "plants"}, "raw": None},
        {"tool_name": "web_search", "arguments": {"query": "plants"}, "raw": None},
        # Doc-grounded claim, plus an explicit reference to the web fact.
        "The company operates three manufacturing plants. [chunk-1]\n"
        "A news report separately mentions the plants. [chunk-1] [web-0]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=True)

    answer = agent.run_agent("How many plants?", ctx)
    web_cites = [c for c in answer.citations if c.source_class.value == "web"]
    assert web_cites
    assert web_cites[0].url == "https://example.com/news"
    assert web_cites[0].page_start is None


def test_web_search_tool_keeps_results_separate(chunks: list[Chunk]) -> None:
    """The web_search tool returns web_results separately from doc results."""
    chunk_map = {c.chunk_id: c for c in chunks}
    ctx = ToolContext(
        doc_version="v1",
        settings=get_settings(),
        chunk_map=chunk_map,
        web_provider=_FakeWebProvider(),
    )
    out = tools_mod.web_search(ctx, query="anything")
    assert out.results == []  # never in the document stream
    assert len(out.web_results) == 1
    assert out.web_results[0].source_class.value == "web"
    assert "example.com" in out.provenance_summary


def test_null_web_provider_returns_nothing(ctx: ToolContext) -> None:
    """The default provider returns no results, so the system runs with no key."""
    out = tools_mod.web_search(ctx, query="anything")
    assert out.web_results == []
    assert out.ok is True  # not an error — just empty


# ── Abstention ────────────────────────────────────────────────────────────────


def test_agent_abstains_when_not_in_document(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A not-in-doc question with empty retrieval abstains via grounding."""
    script = [
        {
            "tool_name": "search_bm25",
            "arguments": {"query": "CEO favourite colour"},
            "raw": None,
        },
        # Model composes an answer citing a chunk that does NOT support it; the
        # grounding support check says no → dropped → abstention.
        "The CEO's favourite colour is blue. [chunk-1]",
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=False)

    answer = agent.run_agent("What is the CEO's favourite colour?", ctx)

    assert answer.abstained is True
    assert answer.grounded.abstained is True
    assert "don't know" in answer.answer_text.lower()
    # No web citations surface for an abstained answer.
    assert not answer.has_web_citations


def test_agent_abstains_on_uncited_answer(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A composed answer with no citation markers is dropped → abstention."""
    script = [
        {"tool_name": "search_bm25", "arguments": {"query": "plants"}, "raw": None},
        "The company operates three plants.",  # no [chunk-x] marker
    ]
    _script_tool_call(monkeypatch, script)
    _always_support(monkeypatch, supported=True)

    answer = agent.run_agent("How many plants?", ctx)
    assert answer.abstained is True


# ── Tool provenance ───────────────────────────────────────────────────────────


def test_tools_carry_provenance(ctx: ToolContext) -> None:
    """Every document tool result carries a resolvable chunk/page provenance."""
    out = tools_mod.search_bm25(ctx, query="promoter equity")
    assert out.results
    for r in out.results:
        assert r.chunk_id
        assert r.metadata.page_start >= 1
    assert out.provenance_summary.startswith("chunks=")

    page_out = tools_mod.retrieve_page(ctx, page=5)
    assert page_out.results
    assert all(r.metadata.page_start == 5 for r in page_out.results)


def test_tool_definitions_match_registry() -> None:
    """The schema set exposed to the model matches the dispatch registry exactly."""
    schema_names = {d["name"] for d in tools_mod.TOOL_DEFINITIONS}
    assert schema_names == set(tools_mod.TOOLS)
    # Every schema is well-formed Anthropic tool format.
    for d in tools_mod.TOOL_DEFINITIONS:
        assert set(d) >= {"name", "description", "input_schema"}
        assert d["input_schema"]["type"] == "object"


def test_dispatch_unknown_tool_does_not_crash(ctx: ToolContext) -> None:
    out = tools_mod.dispatch("no_such_tool", ctx, {})
    assert out.ok is False
    assert out.error == "unknown tool"


def test_config_defaults() -> None:
    """Web search off by default; HyDE stays off; sane tool budget."""
    cfg = get_settings()
    assert cfg.web_search_enabled is False
    assert cfg.web_search_provider == "null"
    assert cfg.agent_max_tool_calls >= 1


# ── search_semantic infra-degraded signal ─────────────────────────────────────


def test_search_semantic_signals_degraded_on_backend_failure(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A backend outage must surface a degraded signal, not a clean empty result.

    A misconfigured/unreachable Qdrant (wrong collection, auth) would otherwise
    yield empty retrieval indistinguishable from a genuine not-in-document
    result. The tool must degrade-don't-crash AND mark ``degraded=True`` and bump
    the ``retrieval_degraded`` metric so the masked outage is observable.
    """
    from app.core.metrics import get_metrics
    from app.retrieval import dense as dense_mod

    get_metrics().reset()

    def boom(*_args: object, **_kwargs: object) -> list:  # type: ignore[type-arg]
        raise RuntimeError("qdrant: collection not found (misconfigured)")

    monkeypatch.setattr(dense_mod, "dense_search", boom)

    out = tools_mod.search_semantic(ctx, query="revenue")

    assert out.ok is False
    assert out.degraded is True  # distinct from a clean not-in-doc empty result
    assert not out.results
    assert get_metrics().retrieval_degraded_total == 1


def test_search_bm25_signals_degraded_when_index_absent(ctx: ToolContext) -> None:
    """BM25 is co-primary; an absent index must surface a degraded signal.

    An absent BM25 index is a wiring/infra gap, not evidence the document lacks
    the answer. It must degrade-don't-crash AND mark ``degraded=True`` and bump
    the ``retrieval_degraded`` metric, matching ``search_semantic`` so a masked
    co-primary outage is observable rather than read as a clean abstention.
    """
    from app.core.metrics import get_metrics

    get_metrics().reset()
    ctx.bm25_index = None

    out = tools_mod.search_bm25(ctx, query="revenue")

    assert out.ok is False
    assert out.degraded is True  # distinct from a clean not-in-doc empty result
    assert not out.results
    assert get_metrics().retrieval_degraded_total == 1


def test_search_tables_signals_degraded_when_index_absent(ctx: ToolContext) -> None:
    """Batch O finding 4: search_tables' no-index chunk_map fallback must surface a
    degraded signal, symmetric with search_bm25. The unscored scan is a degraded
    retrieval path, not a confident table hit, so it must bump the retrieval_degraded
    metric and mark ``degraded=True`` even though it still returns any table chunks."""
    from app.core.metrics import get_metrics

    get_metrics().reset()
    ctx.bm25_index = None

    out = tools_mod.search_tables(ctx, query="revenue")

    assert out.degraded is True
    assert get_metrics().retrieval_degraded_total == 1


def test_agent_run_surfaces_retrieval_degraded(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A degraded search during a run marks the AgentAnswer AND its trace degraded.

    An abstention forced by a Qdrant outage must be distinguishable from a
    confident not-in-document abstention — the degraded signal propagates from the
    tool to the answer and into the auditable request trace.
    """
    from app.core.tracing import RequestTrace, trace_from_agent_answer
    from app.retrieval import dense as dense_mod

    def boom(*_args: object, **_kwargs: object) -> list:  # type: ignore[type-arg]
        raise RuntimeError("qdrant unreachable")

    monkeypatch.setattr(dense_mod, "dense_search", boom)
    # The model runs a semantic search (which degrades), then abstains.
    script = [
        {"tool_name": "search_semantic", "arguments": {"query": "revenue"}, "raw": None},
        "I don't know based on the document.",
    ]
    _script_tool_call(monkeypatch, script)

    answer = agent.run_agent("What is the revenue?", ctx)

    assert answer.retrieval_degraded is True
    assert answer.abstained is True  # abstained, but NOT a confident abstention

    trace = trace_from_agent_answer(RequestTrace(endpoint="/chat"), answer)
    assert trace.retrieval_degraded is True
    assert trace.log_fields()["retrieval_degraded"] is True


def test_agent_run_surfaces_llm_degraded(monkeypatch: pytest.MonkeyPatch, ctx: ToolContext) -> None:
    """An LLM-tier outage during the run marks the answer AND its trace llm_degraded.

    An abstention forced by an LLM outage (finding 5) must be distinguishable from a
    confident not-in-document abstention — the degraded signal propagates from the
    loop to the answer and into the auditable request trace, mirroring the retrieval
    path. It is DISTINCT from a clean abstention, which leaves the flag False.
    """
    from app.core.tracing import RequestTrace, trace_from_agent_answer

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("anthropic 503 unavailable")

    monkeypatch.setattr(llm, "tool_call", boom)

    answer = agent.run_agent("What is the revenue?", ctx)

    assert answer.llm_degraded is True
    assert answer.abstained is True  # abstained, but NOT a confident abstention
    assert answer.retrieval_degraded is False  # this outage is LLM-tier, not retrieval

    trace = trace_from_agent_answer(RequestTrace(endpoint="/chat"), answer)
    assert trace.llm_degraded is True
    assert trace.log_fields()["llm_degraded"] is True


def test_clean_abstention_is_not_llm_degraded(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A CLEAN not-in-document abstention (the model composes an "I don't know"
    with no LLM error) must NOT set llm_degraded — the flag distinguishes an outage
    from a confident abstention (finding 5)."""
    _script_tool_call(monkeypatch, ["I don't know based on the document."])

    answer = agent.run_agent("What is the CEO's shoe size?", ctx)

    assert answer.abstained is True
    assert answer.llm_degraded is False
    assert answer.retrieval_degraded is False


# ── Web-search provider: fail-fast when enabled + misconfigured ────────────────


def test_get_web_search_provider_null_when_disabled() -> None:
    """Web search DISABLED → the Null (no-op) provider is correct, even if the
    provider name is otherwise unknown."""
    cfg = get_settings().model_copy(
        update={"web_search_enabled": False, "web_search_provider": "some-unknown"}
    )
    provider = tools_mod.get_web_search_provider(cfg)
    assert isinstance(provider, tools_mod.NullWebSearchProvider)


def test_get_web_search_provider_raises_on_unknown_when_enabled() -> None:
    """Web search ENABLED + unknown provider → fail-fast, not a silent no-op."""
    cfg = get_settings().model_copy(
        update={"web_search_enabled": True, "web_search_provider": "brave-but-unwired"}
    )
    with pytest.raises(ValueError, match="brave-but-unwired"):
        tools_mod.get_web_search_provider(cfg)


def test_get_web_search_provider_null_name_when_enabled() -> None:
    """Web search ENABLED but provider explicitly 'null' → Null provider (valid)."""
    cfg = get_settings().model_copy(
        update={"web_search_enabled": True, "web_search_provider": "null"}
    )
    provider = tools_mod.get_web_search_provider(cfg)
    assert isinstance(provider, tools_mod.NullWebSearchProvider)
    assert cfg.hyde_enabled is False
