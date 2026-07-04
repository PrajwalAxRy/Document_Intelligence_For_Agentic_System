"""Pydantic models for the Part B agent orchestrator (Milestone 4.4).

The agent plans retrieval, calls provenance-bearing tools, then runs the gathered
evidence through the grounding layer so every surviving claim is cited or dropped
and abstention stays a first-class outcome. These types capture the auditable
contract of a single agent turn:

- :class:`ToolCallRecord` — one entry in the tool-call trace: the tool name, the
  arguments the model chose, and a short provenance summary of what the tool
  returned. Every tool result that feeds the answer must be traceable through
  this trace.
- :class:`AgentAnswer` — the structured result of a turn: the final answer text,
  the enforced :class:`~app.models.grounding.GroundedAnswer` (its citations carry
  ``source_class`` so web facts are always visibly distinct from document facts),
  the tool-call trace, and the loop-guard bookkeeping (``tool_calls_used`` /
  ``budget_exceeded``). ``abstained`` mirrors the grounding verdict.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.core.versioning import VersionManifest, build_version_manifest
from app.models.grounding import Citation, GroundedAnswer


class ToolCallRecord(BaseModel):
    """One tool invocation in the agent's audit trail.

    ``provenance_summary`` is a compact, human-readable note of the resolvable
    provenance carried by the tool's results (e.g. cited chunk ids / pages, or a
    URL for a web result). It exists so a reviewer can follow the agent's
    reasoning without replaying every tool call.
    """

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    provenance_summary: str = ""
    ok: bool = True
    error: str | None = None


class AgentAnswer(BaseModel):
    """The final, auditable result of one agent turn.

    Either grounded claims (``abstained=False``) or a first-class abstention
    (``abstained=True``). ``grounded`` holds the enforced grounding verdict; its
    citations record ``source_class`` so document and web facts are always
    separable and web facts can never masquerade as document facts.

    ``version_manifest`` stamps the pinned models/parser/prompt/app version that
    produced the turn (Milestone 7.5), making every answer reproducible and
    auditable. It defaults to the current release manifest so any construction site
    carries it without extra wiring.

    ``retrieval_degraded`` is True when any retrieval tool call in the run hit an
    infra OUTAGE (Qdrant/BM25 unreachable) and degraded to an empty result. It
    disambiguates an abstention forced by a broken backend from a confident
    not-in-document answer: an abstention with ``retrieval_degraded=True`` means
    "retrieval could not run", NOT "the document lacks the answer".

    ``llm_degraded`` is the analogous signal for the LLM tier: True when the model
    tool-call / compose step raised (LLM outage / rate-limit) and the run fell back
    to abstention. Like ``retrieval_degraded`` it disambiguates an abstention forced
    by a broken backend ("the LLM could not run") from a confident not-in-document
    answer ("the document lacks the answer"). Without it an LLM outage looked
    identical to a clean not-in-doc abstention on the trace.
    """

    question: str
    answer_text: str
    grounded: GroundedAnswer
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    abstained: bool = False
    tool_calls_used: int = 0
    budget_exceeded: bool = False
    retrieval_degraded: bool = False
    llm_degraded: bool = False
    version_manifest: VersionManifest = Field(default_factory=build_version_manifest)

    @property
    def has_web_citations(self) -> bool:
        """Whether any surviving citation is a web-sourced fact."""
        from app.models.grounding import SourceClass

        return any(c.source_class == SourceClass.web for c in self.citations)
