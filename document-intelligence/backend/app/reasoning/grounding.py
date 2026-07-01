"""Grounding & citation enforcement (Milestone 4.2).

This module implements the *auditability core* of Stage 9: no substantive claim
survives unless it is (a) cited to a span that was actually retrieved and (b)
supported by that span. Everything else is dropped, and if too little grounded
content remains the layer returns a first-class abstention ("I don't know")
rather than fabricating.

Answer format
-------------
The generator is asked to emit one claim per line, each terminated by its
supporting ``chunk_id`` markers in square brackets, e.g.::

    Revenue grew 24% in FY23. [chunk-12]
    The company operates three plants. [chunk-4][chunk-7]

:func:`parse_claims` splits this deterministically. A line with no ``[...]``
marker is a *uncited* claim and is dropped by the structural check — never kept.

Two-phase acceptance (adapted from FACTS Grounding, arXiv:2501.03200)
--------------------------------------------------------------------
- **Phase 1 — fulfilment:** the answer must actually address the request. An
  empty answer, or one that is itself a refusal/abstention, disqualifies the
  response (→ abstention).
- **Phase 2 — grounding:** every surviving claim must be fully grounded. The
  *structural* half of this check (:func:`structural_check`) is pure and
  deterministic; the *support* half (:func:`support_check`) uses an LLM
  entailment call that is isolated behind a single, easily-mocked function.

Abstention heuristic
--------------------
After dropping, we abstain when either:
  * no claim survives (``len(grounded) == 0``), or
  * the fraction of original claims that survived is below
    ``MIN_GROUNDED_FRACTION`` (weak evidence — a mostly-ungrounded answer is not
    trustworthy even if one claim happens to stick), or
  * the mean support confidence of survivors is below ``MIN_MEAN_CONFIDENCE``.
Overall confidence is the mean support confidence of survivors (0.0 when
abstaining), surfaced on the :class:`GroundedAnswer`.
"""

from __future__ import annotations

import re

from app.core.llm import complete
from app.core.logging import get_logger
from app.models.grounding import (
    Citation,
    Claim,
    DroppedClaim,
    GroundedAnswer,
    GroundedClaim,
    SourceClass,
    SupportVerdict,
)
from app.models.retrieval import SearchResult

logger = get_logger(__name__)

# ── Abstention thresholds (documented in module docstring) ───────────────────

MIN_GROUNDED_FRACTION = 0.5
"""At least half of the parsed claims must survive, else the answer is too weak."""

MIN_MEAN_CONFIDENCE = 0.5
"""Mean support confidence of survivors must clear this, else abstain."""

# Citation markers: one or more ``[chunk-id]`` groups trailing a claim line.
_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
_EXCERPT_MAX = 300


# ── Phase-2a: structural check (pure / deterministic) ─────────────────────────


def parse_claims(answer: str) -> list[Claim]:
    """Split an LLM answer into atomic claims with their citation markers.

    Deterministic: one claim per non-blank line; trailing ``[chunk-id]`` markers
    are stripped from the claim text and recorded as citations. A line with no
    marker yields a claim with an empty ``citations`` list (dropped downstream).
    """
    claims: list[Claim] = []
    for raw_line in answer.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        markers = _CITATION_RE.findall(line)
        text = _CITATION_RE.sub("", line).strip()
        if not text:
            continue
        citations = [m.strip() for m in markers if m.strip()]
        claims.append(Claim(text=text, citations=citations))
    return claims


def _index_results(results: list[SearchResult]) -> dict[str, SearchResult]:
    return {r.chunk_id: r for r in results}


def _citation_from_result(result: SearchResult) -> Citation:
    """Copy resolvable provenance from a retrieved result into a Citation."""
    md = result.metadata
    excerpt = result.text.strip()
    if len(excerpt) > _EXCERPT_MAX:
        excerpt = excerpt[:_EXCERPT_MAX].rstrip() + "…"
    return Citation(
        chunk_id=result.chunk_id,
        source_class=SourceClass.document,
        page_start=md.page_start,
        page_end=md.page_end,
        section=md.section,
        section_path=md.section_path,
        bbox=md.bbox,
        excerpt=excerpt,
    )


def structural_check(
    claim: Claim, results_by_id: dict[str, SearchResult]
) -> tuple[list[Citation], DroppedClaim | None]:
    """Verify (deterministically) that a claim's citations resolve to retrieved spans.

    Returns the resolved citations (may be empty) and, if the claim must be
    dropped for a *structural* reason, a :class:`DroppedClaim`. A claim is
    dropped structurally when it carries no citation markers at all, or when
    none of its markers resolve to a chunk that was actually retrieved.
    """
    if not claim.citations:
        return [], DroppedClaim(
            text=claim.text,
            verdict=SupportVerdict.uncited,
            reason="Claim carried no citation markers.",
        )

    resolved: list[Citation] = []
    for chunk_id in claim.citations:
        result = results_by_id.get(chunk_id)
        if result is not None:
            resolved.append(_citation_from_result(result))

    if not resolved:
        return [], DroppedClaim(
            text=claim.text,
            verdict=SupportVerdict.unresolved,
            reason=(f"Cited chunk(s) {claim.citations} were not in the retrieved context."),
        )
    return resolved, None


# ── Phase-2b: support check (LLM entailment, isolated for mocking) ────────────


def support_check(claim_text: str, evidence: str) -> tuple[bool, float]:
    """Ask the LLM whether ``evidence`` supports ``claim_text``.

    Returns ``(supported, confidence)``. Isolated behind this single function so
    tests can monkeypatch it (or the underlying :func:`app.core.llm.complete`)
    for deterministic, hermetic behaviour. Parsing is intentionally strict and
    fail-closed: anything that is not an explicit YES is treated as unsupported.
    """
    system = (
        "You are a strict grounding verifier for a financial-document analyst tool. "
        "Decide whether the EVIDENCE fully supports the CLAIM. A claim is supported "
        "only if it is directly stated or unambiguously entailed by the evidence. If "
        "the evidence contradicts the claim, omits it, or only partially supports it, "
        "the claim is NOT supported. Answer on the first line with exactly 'YES' or "
        "'NO', then on the second line a confidence from 0.0 to 1.0."
    )
    user = f"CLAIM:\n{claim_text}\n\nEVIDENCE:\n{evidence}"
    response = complete([{"role": "user", "content": user}], system=system)
    return _parse_support_response(response)


def _parse_support_response(response: str) -> tuple[bool, float]:
    """Parse the strict YES/NO + confidence response. Fail-closed on anything odd."""
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if not lines:
        return False, 0.0
    verdict_token = lines[0].upper()
    supported = verdict_token.startswith("YES")
    confidence = 0.0
    if len(lines) > 1:
        match = re.search(r"[01](?:\.\d+)?|0?\.\d+", lines[1])
        if match:
            try:
                confidence = max(0.0, min(1.0, float(match.group())))
            except ValueError:  # pragma: no cover - regex guarantees float-parseable
                confidence = 0.0
    if not supported:
        # Confidence reported is confidence in the (negative) verdict; a survivor's
        # confidence must reflect support strength, so drops carry 0.0 here.
        return False, 0.0
    if confidence == 0.0:
        # Model said YES but gave no usable number; treat support as present but weak.
        confidence = MIN_MEAN_CONFIDENCE
    return True, confidence


# ── Two-phase acceptance entrypoint ───────────────────────────────────────────


def _abstain(reason: str, dropped: list[DroppedClaim]) -> GroundedAnswer:
    logger.info("grounding_abstain", reason=reason, dropped=len(dropped))
    return GroundedAnswer(
        claims=[],
        abstained=True,
        confidence=0.0,
        abstention_reason=reason,
        dropped_claims=dropped,
    )


def ground_answer(
    answer: str,
    results: list[SearchResult],
    *,
    request: str | None = None,
) -> GroundedAnswer:
    """Enforce grounding on a generated ``answer`` against retrieved ``results``.

    Two-phase acceptance:
      1. **Fulfilment** — a blank answer (nothing addressing the request)
         disqualifies the response outright → abstention.
      2. **Grounding** — every claim must pass the structural check (its citation
         resolves to a retrieved span) *and* the support check (the span entails
         the claim). Claims failing either are dropped.

    After dropping, the abstention heuristic decides whether enough trustworthy,
    grounded content remains; if not, a first-class "I don't know" is returned.
    ``request`` is accepted for future request-fulfilment scoring and logging.
    """
    # Phase 1 — fulfilment.
    parsed = parse_claims(answer)
    if not parsed:
        return _abstain(
            "The generated response contained no substantive claims to ground.",
            [],
        )

    results_by_id = _index_results(results)

    # Phase 2 — grounding, claim by claim.
    grounded: list[GroundedClaim] = []
    dropped: list[DroppedClaim] = []
    for claim in parsed:
        citations, struct_drop = structural_check(claim, results_by_id)
        if struct_drop is not None:
            dropped.append(struct_drop)
            continue

        evidence = "\n\n".join(c.excerpt or "" for c in citations)
        supported, confidence = support_check(claim.text, evidence)
        if not supported:
            dropped.append(
                DroppedClaim(
                    text=claim.text,
                    verdict=SupportVerdict.unsupported,
                    reason="Cited evidence does not support the claim.",
                )
            )
            continue

        grounded.append(
            GroundedClaim(
                text=claim.text,
                citations=citations,
                verdict=SupportVerdict.supported,
                confidence=confidence,
            )
        )

    # Abstention heuristic (documented in the module docstring).
    if not grounded:
        return _abstain(
            "No claim in the response was grounded in the retrieved document evidence.",
            dropped,
        )

    grounded_fraction = len(grounded) / len(parsed)
    mean_confidence = sum(c.confidence for c in grounded) / len(grounded)

    if grounded_fraction < MIN_GROUNDED_FRACTION:
        return _abstain(
            (
                f"Only {len(grounded)}/{len(parsed)} claims were grounded "
                f"({grounded_fraction:.0%} < {MIN_GROUNDED_FRACTION:.0%}); "
                "evidence is too weak for a trustworthy answer."
            ),
            dropped,
        )
    if mean_confidence < MIN_MEAN_CONFIDENCE:
        return _abstain(
            (
                f"Mean support confidence {mean_confidence:.2f} is below the "
                f"{MIN_MEAN_CONFIDENCE:.2f} floor; evidence is too weak."
            ),
            dropped,
        )

    logger.info(
        "grounding_accept",
        grounded=len(grounded),
        dropped=len(dropped),
        confidence=round(mean_confidence, 3),
    )
    return GroundedAnswer(
        claims=grounded,
        abstained=False,
        confidence=mean_confidence,
        dropped_claims=dropped,
    )
