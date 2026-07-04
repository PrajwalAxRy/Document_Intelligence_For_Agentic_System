"""Part B agent orchestrator — a tool-calling loop with grounded, cited output (Milestone 4.4).

This is the substrate that ties the reasoning layers together. Given an analyst
question the agent:

  1. plans retrieval by calling provenance-bearing tools (:mod:`app.reasoning.tools`)
     over the native LLM tool-use loop (:func:`app.core.llm.tool_call`);
  2. accumulates every tool result WITH its provenance (document
     :class:`SearchResult` objects and, separately, web results);
  3. lets the model compose a final answer as one cited claim per line;
  4. runs that answer through :func:`app.reasoning.grounding.ground_answer` so
     every surviving claim is cited to a retrieved span or dropped — and
     abstention stays a first-class outcome.

Non-negotiables enforced here
-----------------------------
- **Loop guard / tool budget.** A hard cap (``agent_max_tool_calls``) on total
  tool calls plus a max-iterations guard: on exceeding budget the agent stops
  gracefully — it forces a final compose from the evidence gathered, then grounds
  it (which may abstain). It never runs away.
- **ALL arithmetic via the calculator.** The ``calculate`` tool is the only
  arithmetic path; the loop never lets the model emit free-hand numbers into the
  grounded answer (ungrounded claims are dropped by the grounding layer).
- **Web = distinct source class.** Web results are collected separately and only
  attached as ``source_class=web`` citations AFTER document grounding. They are
  never fed to :func:`ground_answer` as document evidence and can never override a
  document fact.
- **Provenance on every tool result.** Each call is recorded in the audit trail
  with a compact provenance summary.

The LLM is reached only through :func:`app.core.llm.tool_call` / ``complete``, so
tests drive the whole loop deterministically by monkeypatching those.
"""

from __future__ import annotations

import re
from typing import Any

from app.core import llm
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.core.versioning import build_version_manifest
from app.models.agent import AgentAnswer, ToolCallRecord
from app.models.grounding import Citation, GroundedAnswer, SourceClass
from app.models.numeric import CalcResult, TableAnswer
from app.models.retrieval import SearchResult
from app.reasoning import grounding
from app.reasoning.tools import (
    TOOL_DEFINITIONS,
    ToolContext,
    ToolOutput,
    WebResult,
    dispatch,
    web_citation,
)

log = get_logger(__name__)

# This agent system prompt is versioned by app.core.versioning.PROMPT_VERSION: any
# material edit below must be accompanied by a PROMPT_VERSION bump so answers
# produced before/after the change are distinguishable in the reproducibility
# manifest stamped on every AgentAnswer.
_SYSTEM_PROMPT = """\
You are a meticulous financial-document analyst agent answering questions about a
Red Herring Prospectus (RHP). You have retrieval, table-QA, calculator, entity,
cross-reference, and web-search tools.

Rules you MUST follow:
- Ground every claim in retrieved document evidence. Search first; do not answer
  from memory.
- BM25 (search_bm25) is co-primary with semantic search — prefer it for exact
  tokens (ISINs, regulation numbers, dates, names).
- NEVER do arithmetic yourself. Use the `calculate` tool (or `calculate_from_table`
  for values read from a table). Emitting a computed number without the calculator
  is forbidden.
- When you state a figure that came from a calculator tool, you MUST reference the
  calc result with its [calc-N] marker (the N shown next to that tool's result),
  in addition to the document [chunk-id](s) for the underlying numbers, exactly
  like: `Revenue grew 20% year over year. [chunk-2] [calc-0]`. A computed figure
  with no [calc-N] reference will be dropped, and any OTHER number in the same
  claim must be stated by a cited document span or it too will be dropped.
- Web search is a SEPARATE source class. It must NEVER override a document fact.
  If the web contradicts the document, the document is authoritative. Only if you
  actually use a web fact, reference it with its [web-N] marker so it is cited;
  web facts you merely consulted must NOT be cited.
- If the document does not support an answer, say you don't know. Abstaining is a
  valid, preferred outcome over guessing.

When you have gathered enough evidence, STOP calling tools and write the final
answer as ONE CLAIM PER LINE, each line ending with its supporting chunk id
marker(s) in square brackets, exactly like:

  Revenue grew 24% in FY23. [chunk-12]
  The company operates three plants. [chunk-4][chunk-7]

Only cite chunk ids that appeared in tool results. A line with no citation will be
dropped.
"""

_FORCE_ANSWER_INSTRUCTION = (
    "You have reached the tool-call budget. Do NOT call any more tools. "
    "Write the final answer now as one cited claim per line using only the "
    "evidence already gathered, or state that you don't know."
)


def _record(output: ToolOutput, name: str, arguments: dict[str, Any]) -> ToolCallRecord:
    return ToolCallRecord(
        tool_name=name,
        arguments=arguments,
        provenance_summary=output.provenance_summary,
        ok=output.ok,
        error=output.error,
    )


def _tool_result_message(name: str, output: ToolOutput, calc_markers: list[int]) -> dict[str, str]:
    """Render a tool result back into the transcript, retaining provenance.

    When the tool produced admissible calc result(s), their run-order ``[calc-N]``
    marker(s) are surfaced in the transcript so the model can *reference* the exact
    computed figure in its final answer (mirroring the ``[web-N]`` mechanism). The
    grounding layer only admits a computed number the model references this way.
    """
    body = output.text or "(no result)"
    if calc_markers:
        marker_note = " ".join(f"[calc-{i}]" for i in calc_markers)
        body += f"\n(reference this computed figure as {marker_note})"
    return {"role": "user", "content": f"[tool:{name} result]\n{body}"}


def _collect_calc(output: ToolOutput, sink: list[CalcResult]) -> list[int]:
    """Capture the deterministic CalcResult(s) a calculator tool produced.

    The ``calculate`` tool yields a :class:`CalcResult`; ``calculate_from_table``
    yields a :class:`TableAnswer` that carries its own ``calc`` (for computed
    values) or a bare looked-up value. We collect every non-flagged CalcResult so
    the grounding layer can admit a referenced computed figure via its calculation
    provenance. Flagged/abstained results are never collected — an unsafe figure
    must not become admissible.

    Returns the run-order indices (into ``sink``) of the calc(s) just appended, so
    the caller can render their ``[calc-N]`` markers into the transcript. The index
    a marker carries is exactly the calc's position in the list handed to the
    grounding layer, keeping the marker the model sees and the calc grounding
    admits perfectly aligned.
    """
    calc = output.calc
    if calc is None:
        return []
    if isinstance(calc, CalcResult):
        if not calc.is_flagged:
            sink.append(calc)
            return [len(sink) - 1]
    elif isinstance(calc, TableAnswer):
        if calc.abstained or calc.is_flagged:
            return []
        if calc.calc is not None and not calc.calc.is_flagged:
            sink.append(calc.calc)
            return [len(sink) - 1]
    return []


def _dedupe_results(results: list[SearchResult]) -> list[SearchResult]:
    seen: set[str] = set()
    unique: list[SearchResult] = []
    for r in results:
        if r.chunk_id not in seen:
            seen.add(r.chunk_id)
            unique.append(r)
    return unique


def _doc_chunk_ids(results: list[SearchResult]) -> set[str]:
    return {r.chunk_id for r in results}


# A [web-N] marker the model may carry into its answer to *reference* web fact N.
_WEB_MARKER_RE = re.compile(r"\[web-(\d+)\]")


def _referenced_web_indices(answer_text: str) -> set[int]:
    """Indices of web results the model actually referenced via a [web-N] marker."""
    return {int(m.group(1)) for m in _WEB_MARKER_RE.finditer(answer_text)}


def _attach_web_citations(
    grounded: GroundedAnswer,
    web_results: list[WebResult],
    answer_text: str,
) -> list[Citation]:
    """Collect all citations, keeping web facts as a distinct, non-overriding class.

    Document (and calculation) citations come first (authoritative); web citations
    are appended as ``source_class=web`` supplementary context, and ONLY for web
    results the model actually referenced via a ``[web-N]`` marker that survived
    into the answer. Web hits that were merely consulted are not stapled on as
    citations. Web items never replace or mutate a document citation — precedence
    is structural, not stylistic.
    """
    citations: list[Citation] = []
    for claim in grounded.claims:
        citations.extend(claim.citations)
    # Only surface web citations when there is a grounded document answer to
    # supplement, and only for the web facts the model explicitly referenced. This
    # keeps web facts strictly supplementary — they can never stand in for a missing
    # document answer, override one, nor be over-attached when merely consulted.
    if not grounded.abstained and web_results:
        referenced = _referenced_web_indices(answer_text)
        for i, wr in enumerate(web_results):
            if i in referenced:
                citations.append(web_citation(wr, i))
    return citations


def run_agent(
    question: str,
    ctx: ToolContext,
    *,
    settings: Settings | None = None,
    system: str | None = None,
    model: str | None = None,
) -> AgentAnswer:
    """Answer ``question`` about a document version via a guarded tool-calling loop.

    Args:
        question: The analyst's question.
        ctx: Injected tool context (chunk_map, indexes, tree, entities, tables,
            web provider) — see :class:`app.reasoning.tools.ToolContext`.
        settings: Optional settings override (for the tool budget / model).
        system: Optional system-prompt override (defaults to the agent prompt).
        model: Optional model override.

    Returns:
        A fully-structured :class:`AgentAnswer` — grounded claims or a first-class
        abstention, the citation set (document + separately-classed web), the
        tool-call trace, and loop-guard bookkeeping.
    """
    cfg = settings or get_settings()
    budget = cfg.agent_max_tool_calls
    # One extra iteration beyond the budget so the model gets a chance to compose a
    # final answer after being told to stop.
    max_iterations = budget + 1

    messages: list[dict[str, str]] = [{"role": "user", "content": question}]
    sys_prompt = system or _SYSTEM_PROMPT

    doc_results: list[SearchResult] = []
    web_results: list[WebResult] = []
    calc_results: list[CalcResult] = []
    trace: list[ToolCallRecord] = []
    tool_calls_used = 0
    budget_exceeded = False
    retrieval_degraded = False
    llm_degraded = False
    final_text: str | None = None

    for iteration in range(max_iterations):
        forced = tool_calls_used >= budget
        if forced:
            budget_exceeded = True
            messages.append({"role": "user", "content": _FORCE_ANSWER_INSTRUCTION})

        try:
            response = llm.tool_call(
                messages,
                TOOL_DEFINITIONS,
                system=sys_prompt,
                model=model,
                settings=cfg,
            )
        except Exception as exc:  # LLM unavailable — degrade to abstention, don't crash.
            log.warning("agent_tool_call_failed", error=str(exc), iteration=iteration)
            # An LLM-tier outage taints the run: an abstention that follows must be
            # reported as degraded (LLM could not run), distinct from a confident
            # not-in-document answer — mirroring the retrieval_degraded signal.
            llm_degraded = True
            break

        # A plain string means the model composed a final answer.
        if isinstance(response, str):
            final_text = response
            break

        # Otherwise the model called a tool.
        name = response.get("tool_name", "")
        arguments = response.get("arguments", {}) or {}
        if not isinstance(arguments, dict):
            arguments = {}

        # If we were forcing an answer but the model tried another tool, stop and
        # compose from the evidence we already have — the guard must bite.
        if forced:
            log.info("agent_budget_forced_stop", tool=name)
            break

        output = dispatch(name, ctx, arguments)
        tool_calls_used += 1
        trace.append(_record(output, name, arguments))

        doc_results.extend(output.results)
        web_results.extend(output.web_results)
        # A degraded retrieval tool call (infra outage) taints the whole run: an
        # abstention that follows must be reported as degraded, not confident.
        if output.degraded:
            retrieval_degraded = True
        calc_markers = _collect_calc(output, calc_results)

        # Append the model's own tool-call turn and our result so the transcript
        # stays coherent for the next round. Any [calc-N] markers are surfaced so
        # the model can reference the exact computed figure it just obtained.
        messages.append({"role": "assistant", "content": f"[calling tool {name}]"})
        messages.append(_tool_result_message(name, output, calc_markers))

    doc_results = _dedupe_results(doc_results)

    # If the loop ended without a composed answer (LLM error, or the guard bit on a
    # tool attempt), do a single final compose from the gathered evidence. A compose
    # that fails on an LLM outage also marks the run llm_degraded.
    if final_text is None:
        final_text, compose_llm_error = _compose_fallback(
            question, doc_results, sys_prompt, model, cfg
        )
        if compose_llm_error:
            llm_degraded = True

    grounded = grounding.ground_answer(
        final_text, doc_results, request=question, calc_results=calc_results
    )
    citations = _attach_web_citations(grounded, web_results, final_text)

    log.info(
        "agent_done",
        question_len=len(question),
        tool_calls_used=tool_calls_used,
        budget_exceeded=budget_exceeded,
        abstained=grounded.abstained,
        retrieval_degraded=retrieval_degraded,
        llm_degraded=llm_degraded,
        doc_citations=sum(1 for c in citations if c.source_class == SourceClass.document),
        web_citations=sum(1 for c in citations if c.source_class == SourceClass.web),
        calc_citations=sum(1 for c in citations if c.source_class == SourceClass.calculation),
    )

    return AgentAnswer(
        question=question,
        answer_text=grounded.answer_text,
        grounded=grounded,
        citations=citations,
        tool_calls=trace,
        abstained=grounded.abstained,
        tool_calls_used=tool_calls_used,
        budget_exceeded=budget_exceeded,
        retrieval_degraded=retrieval_degraded,
        llm_degraded=llm_degraded,
        # Stamp the pinned models/parser/prompt/app version behind THIS turn from
        # the same settings the loop ran under, so the answer is reproducible.
        version_manifest=build_version_manifest(cfg),
    )


def _compose_fallback(
    question: str,
    doc_results: list[SearchResult],
    system: str,
    model: str | None,
    cfg: Settings,
) -> tuple[str, bool]:
    """Compose a final answer from gathered evidence when the loop stopped early.

    Used when the guard bit on a tool attempt or the LLM tool-call round errored.
    Returns ``(text, llm_error)``: an empty ``text`` means the grounding layer will
    abstain rather than fabricate; ``llm_error`` is True only when the compose
    itself failed on an LLM outage (so the caller can mark the run llm_degraded).
    A missing-evidence early return is NOT an LLM error.
    """
    if not doc_results:
        return "", False
    evidence = "\n".join(f"[{r.chunk_id}] {r.text.strip()[:400]}" for r in doc_results[:12])
    prompt = (
        f"Question: {question}\n\n"
        f"Evidence passages (cite by [chunk_id]):\n{evidence}\n\n"
        "Write the final answer now as one cited claim per line, using only the "
        "evidence above. If it does not answer the question, say you don't know."
    )
    try:
        return (
            llm.complete(
                [{"role": "user", "content": prompt}],
                system=system,
                model=model,
                settings=cfg,
            ),
            False,
        )
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("agent_compose_fallback_failed", error=str(exc))
        return "", True
