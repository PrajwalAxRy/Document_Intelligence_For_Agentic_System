"""Pydantic models for the grounding & citation-enforcement layer (Milestone 4.2).

Every substantive claim in a chat answer or summary must be traceable to a
source span. These types capture that contract:

- :class:`Claim` — an atomic assertion parsed out of an LLM answer, with the
  ``chunk_id`` citation markers the generator attached to it.
- :class:`Citation` — a resolvable pointer to the supporting evidence, copied
  from the retrieved :class:`~app.models.retrieval.SearchResult` that backs the
  claim. Records its ``source_class`` (document vs web) so web-sourced facts are
  always a distinct, separately-cited class and can never silently masquerade as
  document facts.
- :class:`GroundedClaim` — a surviving claim plus its citation(s) and a support
  verdict/confidence.
- :class:`GroundedAnswer` — the final result. Abstention (``abstained=True``) is
  a first-class value: when evidence is weak or absent the layer returns a
  grounded "I don't know" rather than fabricating.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field

from app.models.numeric import CellProvenance


class SourceClass(StrEnum):
    """Provenance class of a citation.

    Document facts, web-sourced facts, and deterministically-calculated values are
    distinct citation classes. Web facts must never silently override document
    facts. A ``calculation`` citation carries the exact expression/operands/result
    (plus any source-cell provenance) so a computed number is accepted **via its
    calculator provenance**, never via lexical entailment against a prose span —
    this is what lets a correctly-calculated figure survive while a free-hand
    number with no calc provenance and no supporting span is still dropped.
    """

    document = "document"
    web = "web"
    calculation = "calculation"


class SupportVerdict(StrEnum):
    """Outcome of the entailment/support check for a single claim."""

    supported = "supported"  # cited span entails the claim
    unsupported = "unsupported"  # cited span does not support (or contradicts) it
    uncited = "uncited"  # claim carried no citation markers at all
    unresolved = "unresolved"  # citation did not resolve to a retrieved result


class Claim(BaseModel):
    """An atomic assertion parsed from an LLM answer.

    ``citations`` holds the ``chunk_id`` markers the generator attached to this
    claim (see :mod:`app.reasoning.grounding` for the answer format). An empty
    list means the claim is uncited and will be dropped by the structural check.
    """

    text: str
    citations: list[str] = Field(
        default_factory=list,
        description="chunk_id markers the generator attached to this claim",
    )


class CalcProvenance(BaseModel):
    """Resolvable provenance for a deterministically-calculated value.

    Carried by a ``source_class=calculation`` :class:`Citation`. It records the
    exact ``expression`` (or named operation) the calculator ran, the exact
    ``operands`` and ``result`` it produced, and any source-cell provenance the
    operands were read from — so a computed figure is fully reproducible and is
    accepted on the strength of the calculator run, not on lexical overlap with a
    prose span. ``result`` is stored as a string to preserve Decimal exactness.
    """

    model_config = {"arbitrary_types_allowed": True}

    expression: str | None = None
    operation: str | None = None
    operands: list[Decimal] = Field(default_factory=list)
    result: str
    unit: str | None = None
    scale: str | None = None
    cell_provenance: list[CellProvenance] = Field(default_factory=list)


class Citation(BaseModel):
    """A resolvable pointer to the evidence supporting a grounded claim.

    Fields are copied verbatim from the supporting
    :class:`~app.models.retrieval.SearchResult` / its ``ChunkMetadata`` so any
    reviewer can trace the claim back to the exact source. A
    ``source_class=calculation`` citation instead carries :attr:`calc_provenance`
    (the calculator run that produced the value) and no document span.
    """

    chunk_id: str
    source_class: SourceClass = SourceClass.document
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    section_path: str | None = None
    bbox: list[float] | None = None
    excerpt: str | None = None
    url: str | None = None  # populated only for web-sourced citations
    calc_provenance: CalcProvenance | None = None  # only for calculation citations


class GroundedClaim(BaseModel):
    """A claim that survived both structural and support checks."""

    text: str
    citations: list[Citation] = Field(default_factory=list)
    verdict: SupportVerdict = SupportVerdict.supported
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DroppedClaim(BaseModel):
    """A claim that failed the structural or support check and was removed."""

    text: str
    verdict: SupportVerdict
    reason: str


class GroundedAnswer(BaseModel):
    """The final, enforced answer.

    Either a set of fully-grounded claims (``abstained=False``) or a first-class
    abstention (``abstained=True``, empty ``claims``). ``dropped_claims`` records
    every removed assertion for auditability; no ungrounded claim ever survives
    into ``claims``.
    """

    claims: list[GroundedClaim] = Field(default_factory=list)
    abstained: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    abstention_reason: str | None = None
    dropped_claims: list[DroppedClaim] = Field(default_factory=list)

    @property
    def answer_text(self) -> str:
        """Rendered answer: the grounded claims, or the abstention message."""
        if self.abstained:
            return ABSTENTION_MESSAGE
        return " ".join(c.text for c in self.claims)


ABSTENTION_MESSAGE = (
    "I don't know — the retrieved document evidence does not support a grounded answer "
    "to this question."
)
