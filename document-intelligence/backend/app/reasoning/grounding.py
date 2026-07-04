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
from decimal import Decimal

from app.core.llm import complete
from app.core.logging import get_logger
from app.models.grounding import (
    CalcProvenance,
    Citation,
    Claim,
    DroppedClaim,
    GroundedAnswer,
    GroundedClaim,
    SourceClass,
    SupportVerdict,
)
from app.models.numeric import CalcResult, Scale
from app.models.retrieval import SearchResult
from app.reasoning.numeric_text import (
    TypedFigure,
    kind_from_unit,
    numbers_co_occur_in_a_clause,
    numeric_literals,
    strip_fiscal_years,
    typed_numeric_literals,
)
from app.reasoning.units import parse_scale

logger = get_logger(__name__)

# ── Abstention thresholds (documented in module docstring) ───────────────────

MIN_GROUNDED_FRACTION = 0.5
"""At least half of the parsed claims must survive, else the answer is too weak."""

MIN_MEAN_CONFIDENCE = 0.5
"""Mean support confidence of survivors must clear this, else abstain."""

CALC_CONFIDENCE = 0.99
"""Confidence for a claim admitted via a deterministic calculation citation.

A figure produced by the exact calculator is as trustworthy as its source cells;
it is admitted on provenance, so it carries a high, floor-clearing confidence."""

# Citation markers: one or more ``[chunk-id]`` groups trailing a claim line.
_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
_EXCERPT_MAX = 300

# A ``calc-N`` citation marker the model uses to *reference* a specific
# deterministic calc result (indexed in the order the tools produced them during
# the run), analogous to the ``[web-N]`` mechanism. Matched (via ``fullmatch``)
# against the bracketed markers :func:`parse_claims` strips off a claim. A numeric
# claim is only admitted via a calculation when it explicitly references the calc
# that produced its figure — never on a bare value collision against the pool.
_CALC_MARKER_RE = re.compile(r"calc-(\d+)")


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


# ── Calculation source class (numeric fidelity) ──────────────────────────────


def _numeric_tokens(text: str) -> set[Decimal]:
    """Extract the set of numeric literals in ``text`` as Decimals for comparison.

    Delegates to the shared :func:`app.reasoning.numeric_text.numeric_literals`,
    which strips fiscal-year tokens (``FY23``) before extraction (finding 3) so a
    spurious ``23`` never rides along on an ``FY23`` mention, and normalises Western
    (``1,200``) and Indian (``1,20,000``) grouping to a comparable Decimal.
    """
    return numeric_literals(text)


# A numeric literal (Western/Indian grouping or decimal) for per-position scanning.
# Kept in sync with :mod:`app.reasoning.numeric_text` (same literal shape); used here
# to locate each figure so the immediately-following scale word can be attached.
_NUMBER_SCAN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# Window (chars after a figure) in which a trailing scale word is considered a
# qualifier of THAT figure — e.g. "120 crore", "1,200 mn". Small so a scale word
# far downstream is not spuriously bound to an earlier bare number.
_SCALE_WINDOW = 12

# Count-word vocabulary (finding 1). Presence of any of these in a claim means the
# claim asserts a worded COUNT the digit-only gate would miss entirely (e.g. "five
# directors"); we then require the same worded token to appear in the cited span. We
# do NOT parse words→values (deliberately simple, fail-closed): presence-in-span is
# the gate.
#
# CRITICAL (finding 1): magnitude/SCALE words (hundred/thousand/lakh/crore/million/
# billion and their abbreviations Cr/Lac/mn/bn/…) are DELIBERATELY EXCLUDED from this
# worded gate. Scale fidelity is already enforced separately by :func:`_scaled_literals`
# / :func:`app.reasoning.units.parse_scale`, which correctly reconciles crore≡Cr,
# lakh≡Lac, million≡mn, billion≡bn. A raw word-set containment gate that included the
# fully-spelled scale words would WRONGLY drop a faithful claim "120 crore" against a
# span "120 Cr" (the source abbreviates; the LLM spells out — the most common phrasing
# direction). So only TRUE COUNT WORDS live here; the scale gate catches crore-vs-lakh
# mismatches without this false drop.
_NUMBER_WORDS: frozenset[str] = frozenset(
    {
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
    }
)
_WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)


def _scaled_literals(text: str) -> set[tuple[Decimal, Scale]]:
    """Numeric literals paired with the scale word that immediately qualifies them.

    ``"Revenue was 120 crore"`` → ``{(Decimal("120"), Scale.crore)}``. Only figures
    that carry a scale qualifier within :data:`_SCALE_WINDOW` characters are returned
    (a bare figure contributes nothing here). Fiscal-year tokens are stripped first
    (finding 3) so ``FY23`` never yields a spurious scaled figure. Scale detection
    reuses :func:`app.reasoning.units.parse_scale` so the scale vocabulary
    (crore/lakh/mn/bn/thousand/…) is never duplicated (finding 2).
    """
    source = strip_fiscal_years(text)
    scaled: set[tuple[Decimal, Scale]] = set()
    for m in _NUMBER_SCAN_RE.finditer(source):
        window = source[m.end() : m.end() + _SCALE_WINDOW]
        scale = parse_scale(window)
        if scale is None:
            continue
        try:
            value = Decimal(m.group().replace(",", ""))
        except Exception:  # pragma: no cover - regex guarantees parseable
            continue
        scaled.add((value, scale))
    return scaled


def _number_words(text: str) -> set[str]:
    """The set of worded COUNTS present in ``text`` (finding 1).

    Case-insensitive, fiscal-years stripped first for consistency. Returns only true
    count words — e.g. ``{"five"}`` for "five directors"; scale words (crore/Cr/lakh/…)
    are NOT in :data:`_NUMBER_WORDS` and never appear here (scale fidelity is handled
    by :func:`_scaled_literals`). Used only to detect that a claim asserts a worded
    count; verification is presence-in-span.
    """
    source = strip_fiscal_years(text).lower()
    return {w for w in _WORD_RE.findall(source) if w in _NUMBER_WORDS}


def _calc_index(calc: CalcResult, calc_results: list[CalcResult]) -> int | None:
    """The run-order index of ``calc`` in ``calc_results`` (its ``[calc-N]`` id)."""
    for i, c in enumerate(calc_results):
        if c is calc:
            return i
    return None


def _calc_citation(calc: CalcResult, index: int | None = None) -> Citation:
    """Build a ``source_class=calculation`` Citation carrying a CalcResult's provenance.

    The computed figure is admitted on the strength of this calculator run — the
    exact expression/operation, operands, result, and any source-cell provenance —
    not on lexical entailment against a prose span. ``index`` is the calc's
    run-order ``[calc-N]`` id so the citation resolves back to the marker the claim
    referenced.
    """
    chunk_id = f"calc-{index}" if index is not None else f"calc-{calc.operation}"
    return Citation(
        chunk_id=chunk_id,
        source_class=SourceClass.calculation,
        calc_provenance=CalcProvenance(
            expression=calc.expression,
            operation=str(calc.operation),
            operands=list(calc.operands),
            result=str(calc.value),
            unit=calc.unit,
            scale=str(calc.scale) if calc.scale is not None else None,
            cell_provenance=list(calc.provenance),
        ),
    )


def _referenced_calcs(markers: list[str], calc_results: list[CalcResult]) -> list[CalcResult]:
    """Resolve the ``calc-N`` citation markers on a claim to the calcs they index.

    ``markers`` are the bracketed citation tokens :func:`parse_claims` stripped off
    the claim (e.g. ``["chunk-2", "calc-0"]``); only the ``calc-N`` ones matter
    here. Only markers whose index is in range for this run's ``calc_results``
    resolve; an out-of-range or absent marker resolves to nothing. This is the
    *explicit* linkage — analogous to ``[web-N]`` — that replaces the old, unsafe
    "any value matches any calc" pooling: a claim borrows a calc value only by
    citing the exact calc that produced it.
    """
    resolved: list[CalcResult] = []
    seen: set[int] = set()
    for marker in markers:
        m = _CALC_MARKER_RE.fullmatch(marker.strip())
        if m is None:
            continue
        idx = int(m.group(1))
        if idx in seen:
            continue
        seen.add(idx)
        if 0 <= idx < len(calc_results):
            resolved.append(calc_results[idx])
    return resolved


def _numbers_all_accounted(
    claim_text: str,
    *,
    span_text: str,
    referenced_calcs: list[CalcResult],
) -> bool:
    """Every numeric literal in the claim must be present in the span OR calc-backed.

    Fail-closed numeric fidelity that does NOT trust the entailment judge on
    figures (finding 2 — the weakest-link fix). Regardless of whether the judge
    said the prose is supported, each numeric literal in the claim must be
    *deterministically* accounted for by one of:

    - appearing verbatim in the cited span text (Decimal-equality, fiscal-years
      stripped — consistent with the summarizer), OR
    - being the exact ``value`` of one of the calcs the claim explicitly references
      (Decimal-equality).

    A lenient judge that says YES to "Revenue was 999 crore [chunk-1]" against a
    span stating 100 crore no longer admits the fabricated ``999``: ``999`` is
    neither in the span nor calc-backed, so this returns ``False`` and the claim is
    dropped. A claim with no numbers is not the caller's concern here (the caller
    only invokes this for numeric claims).

    Unit-kind fidelity (batch P)
    ----------------------------
    The figure gate is unit-aware: a claim figure is only accounted when a span figure
    (or referenced calc, for a bare figure) matches on BOTH value AND unit-kind, where
    kind distinguishes ``%`` / currency symbol / bps / pp / x / ordinal from a bare
    number. This drops a count→percentage (or count→currency) reframe — "EBITDA margin
    was 120%" against a span "EBITDA was 120 crore" — that bare-Decimal equality wrongly
    admitted (``120% ≡ 120``). Scale words carry the BARE kind and stay the scale gate's
    job (crore≡Cr survives), so this does NOT re-break the scale-abbreviation equivalence.

    Scale fidelity (finding 2)
    --------------------------
    Bare Decimal equality alone treats "120 crore" and "120 lakh" as identical (a
    100x magnitude error). So when a claim figure carries a scale qualifier
    (crore/lakh/mn/bn/thousand/…), the SAME value WITH THE SAME scale must appear in
    the cited span (Decimal + Scale equality) OR be the value of a referenced calc.
    A scale mismatch (crore vs lakh) or a scale present on the claim but absent from
    the span → not accounted → drop. Scale vocabulary is reused from
    :mod:`app.reasoning.units`.

    Worded counts (finding 1)
    -------------------------
    ``_numeric_tokens`` only sees digits, so a worded count like "five directors"
    yields an empty numeric set and would sail through. When the claim contains a
    worded COUNT (one…ninety), we require each such token to also appear in the cited
    span text — a presence-in-span (not word→value) gate, fail-closed. A worded count
    absent from the span drops the claim.

    Scale WORDS (crore/Cr/lakh/Lac/million/mn/billion/bn) are deliberately NOT gated
    here: the scale-fidelity gate above already reconciles their abbreviations via
    :func:`app.reasoning.units.parse_scale`, so a faithful "120 crore" claim against a
    span "120 Cr" survives instead of being falsely dropped on a spelled-vs-abbreviated
    mismatch.
    """
    # Scale-qualified calc figures (batch R finding 2): a referenced calc backs a
    # SCALE-QUALIFIED claim figure only when the calc carries the SAME scale. ``120``
    # (calc, scale=None) must NOT satisfy a claim "120 crore" against a span "120 lakh"
    # — that admits a 100x crore-vs-lakh error. A bare (scale-less) claim figure is
    # still backed by a bare calc value (see the scale block below).
    calc_scaled: set[tuple[Decimal, Scale]] = {
        (c.value, c.scale) for c in referenced_calcs if c.scale is not None
    }
    # Typed calc figures: a referenced calc backs a claim figure on value AND unit-kind
    # (its ``unit`` label mapped via :func:`kind_from_unit` — e.g. a growth calc with
    # unit "%" backs a "20%" claim). We also admit the BARE kind for each calc value so a
    # calc reported without a unit still backs a bare claim figure (prior behaviour).
    calc_typed: set[TypedFigure] = set()
    for c in referenced_calcs:
        calc_typed.add(TypedFigure(value=c.value, kind=""))
        calc_typed.add(TypedFigure(value=c.value, kind=kind_from_unit(c.unit)))

    # Finding 3 — worded magnitudes: every number-word the claim asserts must also
    # be present in the cited span (else the claim states a magnitude the span does
    # not). Applied even when the claim has no digits at all.
    claim_words = _number_words(claim_text)
    if claim_words:
        span_words = _number_words(span_text)
        if not claim_words <= span_words:
            return False

    # Unit-aware figure gate (batch P): each claim figure must match a span figure on
    # BOTH value AND unit-kind, or be the value of a referenced calc. This closes the
    # percentage/currency-blind hole where a count→percentage reframe ("120%" vs a span
    # "120 crore") was admitted because bare-Decimal equality collapsed 120% ≡ 120.
    # A calc value is a bare magnitude, so it only satisfies a BARE-kind claim figure.
    # Scale words (crore≡Cr) still carry the BARE kind here and are reconciled by the
    # scale gate below — the kind only distinguishes %/currency/bps/pp/x/ordinal.
    #
    # BELT-AND-BRACES (batch V, item 3): this whole-span typed-figure MEMBERSHIP loop is
    # deliberately redundant with the clause-level gate below (which also requires every
    # claim figure to appear — value AND unit-kind — in the span, via
    # :func:`numbers_co_occur_in_a_clause`). It is kept ON PURPOSE as a cheap, independent
    # first line of defence so that a future refactor of the clause gate — e.g. broadening
    # an early-return, or a bug that lets an unmatched figure slip past clause segmentation
    # — cannot silently re-open the fabricated-figure hole (a claim figure that is neither
    # in the span nor calc-backed). It runs on the FULL span (no clause segmentation), so
    # its guarantee does not depend on how clauses are split. Do not delete it; the
    # combined behaviour is pinned by ``test_grounding_typed_membership_gate_*`` so both
    # layers stay wired.
    claim_typed = typed_numeric_literals(claim_text)
    if not claim_typed and not claim_words:
        return True  # nothing numeric (digit or worded) to account for
    span_typed = typed_numeric_literals(span_text)
    accounted_typed = span_typed | calc_typed
    for figure in claim_typed:
        if figure not in accounted_typed:
            return False

    # Clause-level figure↔label↔period attribution (batch R finding 1) — the shared
    # discipline the summarizer already enforces. Whole-span SET membership (above)
    # admits a metric swap ("Profit was 120 crore" against a span "Revenue was 120
    # crore and profit was 20 crore") and a wrong-year attribution ("Revenue was 120
    # crore in FY23" against "…120 crore in FY22 and 150 crore in FY23"), because 120
    # appears *somewhere* and "profit"/"FY23" appear *somewhere else*. We therefore
    # additionally require, for every claim figure that is NOT calc-backed, a SINGLE
    # span clause co-locating that figure with the claim's anchor tokens and (if the
    # claim asserts a fiscal period) that period. A calc-backed figure lives in the
    # calc, not the span clause, so it is exempt from this span-clause requirement (its
    # value/scale/kind fidelity is enforced by the typed + scale gates against the calc).
    span_only_claim = _figures_not_calc_backed(claim_text, calc_typed)
    if span_only_claim and not numbers_co_occur_in_a_clause(span_only_claim, span_text):
        return False

    # Finding 2 — scale fidelity: every scale-qualified figure in the claim must be
    # matched at the SAME scale in the span (or by a referenced calc carrying the SAME
    # scale). This turns a crore-vs-lakh comparison from "equal" into a rejected 100x
    # mismatch, and (batch R) refuses a scale-less calc as backing for a scaled claim.
    claim_scaled = _scaled_literals(claim_text)
    span_scaled = _scaled_literals(span_text)
    if claim_scaled:
        for value, scale in claim_scaled:
            if (value, scale) in span_scaled:
                continue
            if (value, scale) in calc_scaled:
                continue
            return False

    # Bare-vs-scaled under-specification (batch V): the mirror of the scale gate above.
    # The block above only fires when the CLAIM carries a scale, so a BARE claim figure
    # ("Revenue was 100") was admitted against a span that SCALE-QUALIFIES that same value
    # ("Revenue was 100 crore") — the bare figure and the scale-collapsed span figure both
    # carry the BARE typed kind, so the typed gate matched them. That is under-specified and
    # misleading: dropping the scale turns "100 crore" into "100". Fail-closed — when the
    # span scale-qualifies a value, a claim asserting that SAME value WITHOUT the scale is
    # NOT admitted on that figure. A bare figure whose value is calc-backed is exempt (its
    # provenance is the calc, not the span clause); "120 crore" ≡ "120 Cr" (both scaled) and
    # a genuinely bare figure in BOTH claim and span are unaffected — neither has a
    # span-scaled counterpart the claim leaves bare.
    span_scaled_values = {value for value, _scale in span_scaled}
    claim_scaled_values = {value for value, _scale in claim_scaled}
    for figure in claim_typed:
        if figure.kind != "":  # only a BARE claim figure can be under-specified
            continue
        if figure.value not in span_scaled_values:
            continue  # the span does not scale-qualify this value → nothing to specify
        if figure.value in claim_scaled_values:
            continue  # the claim DOES carry the scale for this value (e.g. "120 crore")
        if TypedFigure(value=figure.value, kind="") in calc_typed:
            continue  # calc-backed bare figure is admitted on its calc provenance
        return False
    return True


def _figures_not_calc_backed(claim_text: str, calc_typed: set[TypedFigure]) -> str:
    """The claim text with calc-backed figures neutralised for the clause gate.

    The clause co-occurrence gate must run only on figures the SPAN is expected to
    carry — a calc-derived figure ("Revenue grew 20% [calc-0]") lives in the calc, not
    in a span clause, so subjecting it to the span-clause requirement would wrongly
    drop a legitimately calc-backed claim. We blank out any numeric literal whose typed
    figure is backed by a referenced calc, leaving the remaining (span-expected)
    figures for :func:`numbers_co_occur_in_a_clause`. If no calc-backed figures exist
    the text is returned unchanged.
    """
    if not calc_typed:
        return claim_text

    def _blank(m: re.Match[str]) -> str:
        fig = next(iter(typed_numeric_literals(m.group())), None)
        return " " if fig is not None and fig in calc_typed else m.group()

    return _NUMBER_SCAN_RE.sub(_blank, claim_text)


def _calc_matches_claim(claim_text: str, referenced_calcs: list[CalcResult]) -> list[CalcResult]:
    """The referenced calcs whose exact value the claim actually asserts.

    A ``[calc-N]`` reference only earns a calculation citation if the calc's
    ``value`` appears as a numeric literal in the claim (Decimal-equality) — a
    stray or mis-indexed reference to a value the claim does not state attaches no
    provenance and cannot rescue the claim.
    """
    claim_nums = _numeric_tokens(claim_text)
    return [c for c in referenced_calcs if c.value in claim_nums]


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
    fail-closed (see :func:`_parse_support_response`): the verdict line must be
    exactly YES, and a YES with no confidence strictly above the abstention floor
    is treated as unsupported. A hedged verdict is never a clean affirmative.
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
    """Parse the strict YES/NO + confidence response. Fail-closed on anything odd.

    Fail-closed means: the first line's verdict token must be *exactly* ``YES``
    (case-insensitive) — a bare "YES". A hedged or multi-token verdict line such
    as "YES, but this is NOT stated" is NOT a clean affirmative and is treated as
    unsupported. A supported verdict with no explicit, parseable confidence is
    also treated as unsupported: a survivor's confidence must independently clear
    the abstention floor, so we never manufacture a floor-clearing default from a
    missing number.
    """
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    if not lines:
        return False, 0.0
    # Require the verdict LINE (not just its prefix) to be exactly YES: strip a
    # single trailing period the model sometimes adds, then demand an exact match.
    verdict_token = lines[0].upper().rstrip(".").strip()
    if verdict_token != "YES":
        # Anything else — "NO", "YES, but…", "YES because X is NOT stated",
        # "MAYBE" — is not a clean affirmative. Fail closed.
        return False, 0.0
    if len(lines) < 2:
        # Clean YES but no confidence line at all — insufficient to clear the
        # abstention gate; treat as unsupported rather than default to the floor.
        return False, 0.0
    match = re.search(r"[01](?:\.\d+)?|0?\.\d+", lines[1])
    if not match:
        # YES with an unparseable confidence line — no admissible confidence.
        return False, 0.0
    try:
        confidence = max(0.0, min(1.0, float(match.group())))
    except ValueError:  # pragma: no cover - regex guarantees float-parseable
        return False, 0.0
    if confidence <= MIN_MEAN_CONFIDENCE:
        # A supported claim must clear the floor STRICTLY; a confidence pinned at
        # or below it cannot itself clear the mean-confidence abstention gate, so
        # do not let it masquerade as a survivor.
        return False, 0.0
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
    calc_results: list[CalcResult] | None = None,
) -> GroundedAnswer:
    """Enforce grounding on a generated ``answer`` against retrieved ``results``.

    Two-phase acceptance:
      1. **Fulfilment** — a blank answer (nothing addressing the request)
         disqualifies the response outright → abstention.
      2. **Grounding** — every claim must pass the structural check (its citation
         resolves to a retrieved span) *and* the support check (the span entails
         the claim). Claims failing either are dropped.

    Numeric fidelity — the calculation source class
    -----------------------------------------------
    ``calc_results`` are the deterministic :class:`CalcResult`s produced by the
    ``calculate`` / ``calculate_from_table`` tools during the run, indexed in
    production order so the model can reference calc N as ``[calc-N]`` (mirroring
    ``[web-N]``). A numeric claim is admitted **via calculation** ONLY when ALL of:

    1. it explicitly references a ``[calc-N]`` marker resolving to a calc in this
       run's ``calc_results``;
    2. the referenced calc's ``value`` equals the claim's asserted number
       (Decimal-equality); and
    3. **every** numeric literal in the claim is accounted for — each is either
       present verbatim in the cited span text (Decimal-equality) or is the exact
       value of a referenced calc. No unaccounted/fabricated number may ride along.

    The judge is never trusted on figures (the weakest link): the numeric gate in
    (3) is applied **regardless of the support-check verdict**. Even when the judge
    says YES, a claim whose asserted number is neither in the cited span nor
    calc-backed is dropped — a lenient judge cannot admit "Revenue was 999 crore"
    against a span stating 100 crore.

    Otherwise the numeric claim is dropped (fail-closed). There is no "any value
    matches any calc" pooling: a value collision alone never admits a claim, a
    calc never rescues a claim whose OTHER numbers are fabricated, and a calc is
    never allowed to overturn a ``support_check`` rejection unless the number(s)
    are positively linked by (1)–(3). A claim must still resolve to a retrieved
    document span (structural check) for its context.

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
    calcs = calc_results or []

    # Phase 2 — grounding, claim by claim.
    grounded: list[GroundedClaim] = []
    dropped: list[DroppedClaim] = []
    for claim in parsed:
        citations, struct_drop = structural_check(claim, results_by_id)
        if struct_drop is not None:
            dropped.append(struct_drop)
            continue

        # Verify against the FULL retrieved text of each cited span, not the
        # truncated display excerpt: a claim supported by text beyond the excerpt
        # cutoff must not be wrongly dropped. The truncated excerpt on the
        # Citation is for display/provenance only.
        evidence = "\n\n".join(
            results_by_id[c.chunk_id].text.strip() for c in citations if c.chunk_id in results_by_id
        )
        supported, confidence = support_check(claim.text, evidence)

        # Resolve any [calc-N] the claim explicitly references, then keep only the
        # referenced calcs whose exact value the claim actually asserts. This is the
        # ONLY link between a claim and a calc — no bare value-collision pooling.
        referenced = _referenced_calcs(claim.citations, calcs)
        matched_calcs = _calc_matches_claim(claim.text, referenced)

        # Deterministic numeric gate — applied REGARDLESS of the judge's verdict
        # (finding 2). The entailment judge is the weakest link on numbers, so we
        # never let a YES vouch for a figure the cited span does not actually state:
        # every numeric literal in the claim must appear verbatim in the span
        # (Decimal-equality) OR be the exact value of a referenced calc. A claim
        # whose asserted number is neither in the span nor calc-backed is dropped
        # even when the judge said YES.
        numbers_accounted = _numbers_all_accounted(
            claim.text, span_text=evidence, referenced_calcs=matched_calcs
        )

        # Numeric-fidelity path: admit a numeric claim the span does not entail ONLY
        # if it explicitly references a value-matching calc AND every numeric literal
        # in it is accounted for (present in the span or backed by a referenced
        # calc). A fabricated number riding along, or a value collision without a
        # reference, fails here and the claim is dropped.
        if not supported:
            if matched_calcs and numbers_accounted:
                grounded.append(
                    GroundedClaim(
                        text=claim.text,
                        citations=[
                            *citations,
                            *(_calc_citation(c, _calc_index(c, calcs)) for c in matched_calcs),
                        ],
                        verdict=SupportVerdict.supported,
                        confidence=CALC_CONFIDENCE,
                    )
                )
                continue
            dropped.append(
                DroppedClaim(
                    text=claim.text,
                    verdict=SupportVerdict.unsupported,
                    reason="Cited evidence does not support the claim.",
                )
            )
            continue

        # Judge said YES — but a span-supported claim is only kept if its figures
        # also survive the deterministic numeric gate above. This stops a lenient
        # judge from admitting a fabricated number the cited span never states.
        if not numbers_accounted:
            dropped.append(
                DroppedClaim(
                    text=claim.text,
                    verdict=SupportVerdict.unsupported,
                    reason=(
                        "Claim asserts a number that is neither present in the cited "
                        "span nor backed by a referenced calculation."
                    ),
                )
            )
            continue

        # Supported by the span AND its figures are accounted for; if it also
        # references a value-matching computed value, attach the calculation
        # provenance so the figure is auditable back to the calculator.
        claim_citations = [
            *citations,
            *(_calc_citation(c, _calc_index(c, calcs)) for c in matched_calcs),
        ]
        grounded.append(
            GroundedClaim(
                text=claim.text,
                citations=claim_citations,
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
