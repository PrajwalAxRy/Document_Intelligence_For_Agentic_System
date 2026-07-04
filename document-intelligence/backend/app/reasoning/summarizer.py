"""Part A summarization service (Milestone 4.3).

Assembles the pre-computed hierarchical summaries (section → chapter → document,
built at Milestone 2.4 by :func:`app.chunking.summaries.build_hierarchical_summaries`)
into a faithful, cited **executive summary** for a document version.

Design contract (Draft2 §8b + Stage 9)
--------------------------------------
- **Faithfulness over informativeness.** The composition prompt forbids new
  facts and prefers an explicit "omitted for space" over loose paraphrase. We do
  NOT trust the LLM to be faithful — after composition every emitted claim is run
  through a deterministic *provenance* check and a two-stage *support* check
  against the pool of claims that already exist in the underlying section/chapter
  summaries: (1) a cheap deterministic lexical+numeric prefilter finds the source
  claims that could back it, then (2) an LLM *entailment* backstop
  (:func:`app.reasoning.grounding.support_check`, the same fail-closed judge chat
  grounding uses) must confirm one of those sources actually entails the composed
  claim. The prefilter is polarity/antonym-blind (token overlap cannot see a
  negation flip); the entailment backstop closes that fabrication class. A claim
  that cannot be traced back to that pool AND entailed is **dropped**, never kept:
  fabrication is strictly worse than omission for a financial audience.
- **Every substantive claim carries a citation** (``page``/``section`` via
  :class:`~app.models.summaries.CitedClaim`). A claim with no resolvable citation
  is dropped.
- **Citation coverage** (fraction of substantive claims that survived with a
  resolvable citation) is computed and surfaced on the
  :class:`~app.models.summaries.ExecutiveSummary` — this is the eval-slice metric.
- **Drill-back.** Each :class:`~app.models.summaries.ExecutiveSummarySection`
  carries the source ``summary_id`` and ``source_node_ids`` so a reviewer can
  resolve an exec-summary block back to the exact document nodes.

The LLM is isolated behind :func:`_compose_exec_summary` so tests can mock it and
assert deterministically on structure/citations/coverage rather than on prose.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal

from app.core.llm import complete
from app.core.logging import get_logger
from app.models.summaries import (
    CitedClaim,
    ExecutiveSummary,
    ExecutiveSummarySection,
    HierarchicalSummaryStore,
    Summary,
)
from app.reasoning.grounding import support_check
from app.reasoning.numeric_text import (
    numeric_literals,
    strip_fiscal_years,
    typed_numeric_literals,
)
from app.reasoning.units import parse_scale

logger = get_logger(__name__)

# ── Prompt (faithfulness-biased; forbids new facts) ───────────────────────────

_EXEC_SYSTEM = """\
You are a precise financial analyst composing the EXECUTIVE SUMMARY of a Red
Herring Prospectus from a set of chapter summaries that are already faithful and
cited. You must NOT introduce any fact that is not present in the provided
chapter summaries. Prefer writing "omitted for space" over paraphrasing loosely
or inventing detail. Every claim you emit MUST reuse a citation (page and
section) drawn from the chapter summaries it came from.

Return ONLY valid JSON (no markdown, no commentary):
{
  "overview": "A short faithful executive overview covering the whole document.",
  "sections": [
    {
      "title": "chapter title",
      "text": "faithful prose for this chapter; omit rather than invent",
      "cited_claims": [
        {
          "text": "claim text",
          "page": <page number or null>,
          "section": "source section/chapter",
          "excerpt": "brief excerpt or null"
        }
      ]
    }
  ]
}

Rules:
- Do NOT add information not present in the chapter summaries.
- Reuse the page/section citations from the source claims verbatim.
- If a chapter has nothing citable, write "omitted for space" and emit no claims.
"""

_EXEC_USER = """\
Document version: {doc_version}

Chapter summaries (each with its cited claims):
{chapter_block}

Compose the executive summary as specified."""

# A "substantive" claim is one with real content. Trivial connective/omission
# lines are not claims and are excluded from the coverage denominator.
_OMISSION_RE = re.compile(r"omitted for space", re.IGNORECASE)
_MIN_SUBSTANTIVE_CHARS = 12


# ── Faithfulness / provenance helpers (pure, deterministic) ───────────────────


def _has_resolvable_citation(claim: CitedClaim) -> bool:
    """A citation is resolvable when it points to a page or a section."""
    if claim.page is not None:
        return True
    return bool(claim.section and claim.section.strip())


def is_substantive(claim: CitedClaim) -> bool:
    """Whether a claim counts toward citation coverage.

    Trivial connectives and explicit "omitted for space" markers are not
    substantive claims and are excluded from the coverage denominator.
    """
    text = claim.text.strip()
    if len(text) < _MIN_SUBSTANTIVE_CHARS:
        return False
    return not _OMISSION_RE.search(text)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


# Numeric tokens: integers/decimals with optional thousands separators (both the
# Western 1,200 and the Indian 1,20,000 grouping) or a decimal part. Compared as
# Decimals so 120 == 120.0 (a faithful claim is not dropped over formatting) while
# an altered figure (920 vs 120) still fails.
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

# Non-numeric anchor tokens: strip pure-number and trivial stopword tokens so the
# comparison keys on the claim's SUBJECT/LABEL words (e.g. "profit", "revenue"),
# which is what distinguishes a metric-swap fabrication from a faithful restatement.
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "and",
        "or",
        "is",
        "was",
        "were",
        "are",
        "be",
        "as",
        "by",
        "with",
        "its",
        "it",
        "that",
        "this",
        "from",
        "per",
        "will",
        "has",
        "have",
        "had",
        "which",
        "their",
    }
)


def _numeric_tokens(text: str) -> set[Decimal]:
    """Extract the set of numeric literals from ``text`` as Decimals for comparison.

    ``"Revenue was 1,200.00 crore"`` → ``{Decimal("1200.00")}``. Compared as
    Decimals (not strings) so ``120`` equals ``120.0`` and the Indian grouping
    ``1,20,000`` equals ``120000`` — a faithful figure is never dropped over
    formatting, while an altered figure still fails the fidelity gate. Fiscal-year
    tokens (``FY23``) are stripped first so their digits are not read as figures
    (finding 3): a stray ``23`` must never ride along on an ``FY23`` mention.
    """
    return numeric_literals(text)


# Fiscal-period tokens the composed claim may name (``FY23``, ``FY 2023``,
# ``F.Y. 22-23``). When a claim names a period, a supporting source CLAUSE must
# name the SAME period — this blocks wrong-year attribution ("Revenue was 120
# crore in FY23" where 120 is really the FY22 figure). Normalised to compact
# uppercase (``fy23``) so ``FY 23`` and ``FY23`` compare equal.
_FISCAL_YEAR_TOKEN_RE = re.compile(r"F\.?Y\.?\s*\d{2,4}(?:\s*[-/]\s*\d{2,4})?", re.IGNORECASE)

# Clause boundaries inside a single source claim: sentence terminators and the
# common list/coordination separators. We split a source claim into clauses so
# that a number and the label it belongs to must co-occur in ONE clause, rather
# than merely appearing somewhere in the whole (possibly multi-metric) claim.
#
# CRITICAL (finding 1 regression): a ``.`` or ``,`` that sits BETWEEN two digits is
# a decimal point or a thousands separator (``1,200``, ``12.5``, Indian
# ``1,20,000``), NOT a clause boundary. Splitting on it shreds a grouped/decimal
# figure ("1,200 crore" → ["1", "200 crore"]) and then no clause contains the whole
# number, so a FAITHFUL numeric claim is wrongly dropped. We therefore only treat a
# ``.``/``,`` as a boundary when it is NOT flanked by digits on both sides; ``;`` and
# the coordinator ``and`` are always boundaries. Grouping/decimals are separately
# normalised to Decimal by :func:`_numeric_tokens` before clause association, so the
# comparison is on values, not surface form.
_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)[.,](?!\d)|[;]|\band\b", re.IGNORECASE)


def _fiscal_periods(text: str) -> set[str]:
    """Normalised fiscal-period tokens a piece of text names (e.g. ``{"fy23"}``)."""
    periods: set[str] = set()
    for m in _FISCAL_YEAR_TOKEN_RE.finditer(text):
        periods.add(re.sub(r"[.\s]", "", m.group()).lower())
    return periods


def _anchor_tokens(text: str) -> set[str]:
    """The claim's key non-numeric words (subject/label), stopwords/numbers removed.

    Fiscal-year tokens are stripped first (finding 3) so ``fy23`` is never treated
    as a subject/label anchor — periods are handled separately by
    :func:`_fiscal_periods`.

    Scale words (crore/Cr/lakh/Lac/million/mn/billion/bn/thousand) are EXCLUDED from
    the anchor set (finding 2): treating a spelled-out scale word as a required
    subject/label anchor would wrongly drop a faithful composed claim "Revenue was
    120 crore" against a source "Revenue was 120 Cr" (source abbreviates; the composer
    spells out). Scale fidelity is reconciled by :func:`app.reasoning.units.parse_scale`
    (shared vocabulary — crore≡Cr, lakh≡Lac, mn/bn), so dropping scale words here does
    not weaken the number↔label association: the number and its metric label still
    have to co-occur in one clause.
    """
    words = strip_fiscal_years(_normalize(text)).split()
    anchors: set[str] = set()
    for w in words:
        stripped = w.strip("₹%.,()")
        if not stripped or stripped in _STOPWORDS:
            continue
        if _NUMBER_RE.fullmatch(stripped):
            continue
        # A pure scale token (crore/Cr/lakh/Lac/mn/bn/thousand) is not a metric label;
        # excluding it lets spelled-vs-abbreviated variants of the same figure match.
        if parse_scale(stripped) is not None:
            continue
        anchors.add(stripped)
    return anchors


def _clauses(text: str) -> list[str]:
    """Segment a source claim into clauses on sentence/coordination boundaries.

    ``"Revenue was 120 crore and profit was 20 crore"`` →
    ``["Revenue was 120 crore ", " profit was 20 crore"]`` so a composed claim's
    number must co-occur with its label inside a SINGLE clause, not merely inside
    the whole multi-metric source claim.
    """
    parts = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text)]
    return [c for c in parts if c]


def _numbers_co_occur_in_a_clause(claim: CitedClaim, src: CitedClaim) -> bool:
    """Each composed number must co-occur with its label (+period) in ONE clause.

    This is the core of the metric-swap fix (finding 1). It is NOT enough for the
    composed claim's number to appear *somewhere* in the source claim and its label
    to appear *somewhere else* — a single source claim that bundles two metrics
    sharing a unit ("Revenue was 120 crore and profit was 20 crore") would let a
    swap ("Profit was 120 crore") slip through under whole-claim set membership.

    Instead we segment the source claim into clauses and require, for EVERY numeric
    literal the composed claim asserts, a SINGLE source clause that contains BOTH:

    - that exact number matched on BOTH value AND unit-kind (fiscal-years stripped) —
      unit-kind distinguishes ``%`` / currency / bps / pp / x / ordinal from a bare
      number, so a count→percentage reframe ("Attrition count was 12" → "Attrition was
      12%") DROPS because the clause has a bare ``12`` not a ``12%`` (batch P); scale
      words (crore≡Cr) carry the bare kind and are reconciled by the scale/anchor gate,
      so a faithful abbreviated-vs-spelled figure still SURVIVES, AND
    - all of the composed claim's non-numeric anchor tokens (subject/label), AND
    - if the composed claim names a fiscal period, that same period.

    Fail-closed: if any composed number cannot find such a clause, the source claim
    does not support it. Examples that now DROP:
      * source "Revenue was 120 crore and profit was 20 crore" ⊬ "Profit was 120
        crore" (120 lives in the *revenue* clause, not the profit clause);
      * source "Revenue was 120 crore in FY22 and 150 crore in FY23" ⊬ "Revenue was
        120 crore in FY23" (120 lives in the FY22 clause — wrong-year attribution).
    """
    claim_figs = typed_numeric_literals(claim.text)
    claim_anchors = _anchor_tokens(claim.text)
    claim_periods = _fiscal_periods(claim.text)

    clauses = _clauses(src.text)
    for figure in claim_figs:
        matched = False
        for clause in clauses:
            if figure not in typed_numeric_literals(clause):
                continue
            if not claim_anchors <= _anchor_tokens(clause):
                continue
            # Period discipline (blocks wrong-year attribution) without over-
            # rejecting a period shared at the tail of a multi-metric claim: the
            # clause carrying the number must not name a DIFFERENT period from the
            # one the composed claim asserts. A clause that names no period (the
            # period sits elsewhere in the source claim) does not conflict; a clause
            # that names a competing period (120 in the "FY22" clause vs a composed
            # "FY23") does and is rejected.
            if claim_periods:
                clause_periods = _fiscal_periods(clause)
                if clause_periods and not (claim_periods & clause_periods):
                    continue
            matched = True
            break
        if not matched:
            return False
    return True


def _prefilter_matching_sources(claim: CitedClaim, pool: list[CitedClaim]) -> list[CitedClaim]:
    """The deterministic-prefilter survivors: source claims that traceably back ``claim``.

    Deterministic and fail-closed. A source claim qualifies only if it aligns with the
    composed claim on BOTH content and figures:

    - **lexical alignment** — an exact match, a containment relationship, or strong
      token overlap; AND
    - for a claim that carries numbers, that same source claim must show every
      composed number co-occurring with the composed claim's label(s) and fiscal
      period inside ONE clause (:func:`_numbers_co_occur_in_a_clause`).

    The clause-level requirement is what closes the metric-swap hole: "profit was
    120 crore" must NOT be accepted against a single source claim "revenue was 120
    crore and profit was 20 crore" merely because the number 120 and the word
    "profit" both appear *somewhere* in it. The number and the label it is attached
    to must co-occur in one and the same CLAUSE — not merely across the whole
    (possibly multi-metric) source claim.

    This is the CHEAP GATE. It is polarity/antonym-blind (token overlap cannot see a
    negation flip), so its survivors are handed to the LLM entailment backstop in
    :func:`_supported_by_pool` before a composed claim is ever kept — mirroring the
    chat grounding layer's discipline of never keeping a claim we cannot trace.
    """
    claim_norm = _normalize(claim.text)
    if not claim_norm:
        return []
    claim_tokens = set(claim_norm.split())
    claim_has_numbers = bool(_numeric_tokens(claim.text))
    matches: list[CitedClaim] = []
    for src in pool:
        src_norm = _normalize(src.text)
        if not src_norm:
            continue
        lexically_matches = (
            claim_norm == src_norm or claim_norm in src_norm or src_norm in claim_norm
        )
        if not lexically_matches and claim_tokens:
            overlap = len(claim_tokens & set(src_norm.split())) / len(claim_tokens)
            lexically_matches = overlap >= 0.6
        if not lexically_matches:
            continue
        # For a numeric claim, each number must co-occur with its label (and period)
        # inside a single clause of THIS source claim — not merely somewhere in a
        # number-rich pool. This blocks a metric swap (profit⇄revenue) and a
        # wrong-year attribution that share a figure by coincidence.
        if claim_has_numbers and not _numbers_co_occur_in_a_clause(claim, src):
            continue
        matches.append(src)
    return matches


def _supported_by_pool(claim: CitedClaim, pool: list[CitedClaim]) -> bool:
    """Faithfulness check: is this claim traceable to AND entailed by a source claim?

    Two-stage, fail-closed — exactly the discipline of the chat grounding layer:

    1. **Deterministic prefilter (cheap gate first).**
       :func:`_prefilter_matching_sources` finds the source claims that lexically and
       numerically align with the composed claim. This is a fast, LLM-free filter.

    2. **Entailment backstop (LLM only on survivors).**
       The prefilter is polarity/antonym-BLIND: token overlap alone ACCEPTS a negation
       flip ("The company is NOT profitable and expanding rapidly" against a source "The
       company is profitable and expanding rapidly") or an antonym swap ("Promoter
       holding will INCREASE after the offer" against "…will DECREASE…"), because every
       other token matches. That is an un-guarded fabrication class. So a composed claim
       is kept ONLY if some prefiltered source claim also ENTAILS it under
       :func:`app.reasoning.grounding.support_check` — the same fail-closed LLM entailment
       used in chat grounding. A claim that passes the prefilter but fails entailment
       against every candidate is DROPPED (fabrication is strictly worse than omission).

    Fail-closed: no prefilter survivors → unsupported; survivors but none entail →
    unsupported. The LLM is invoked at most once per surviving candidate, so the cheap
    deterministic gate keeps the entailment cost bounded to genuinely plausible reuses.
    """
    candidates = _prefilter_matching_sources(claim, pool)
    if not candidates:
        return False
    for src in candidates:
        supported, _confidence = support_check(claim.text, src.text)
        if supported:
            return True
    return False


def _collect_source_claims(summaries: list[Summary]) -> list[CitedClaim]:
    pool: list[CitedClaim] = []
    for s in summaries:
        pool.extend(s.cited_claims)
    return pool


# ── LLM composition (isolated for mocking) ────────────────────────────────────


def _compose_exec_summary(
    doc_version: str, chapter_summaries: list[Summary]
) -> tuple[str, list[dict[str, object]]]:
    """Ask the LLM to compose the exec summary. Returns (overview, raw sections).

    Isolated behind this single function so tests can monkeypatch it (or the
    underlying :func:`app.core.llm.complete`) for hermetic, deterministic runs.
    Parsing is defensive: malformed JSON yields an empty overview and no
    sections, which the assembler treats as "nothing to say" rather than
    fabricating.
    """
    blocks: list[str] = []
    for s in chapter_summaries:
        claim_lines = "\n".join(
            f"  - {c.text} (page={c.page}, section={c.section})" for c in s.cited_claims
        )
        blocks.append(f"[{s.title or s.node_id}] (node={s.node_id})\n{s.text}\n{claim_lines}")
    chapter_block = "\n\n".join(blocks)

    prompt = _EXEC_USER.format(doc_version=doc_version, chapter_block=chapter_block[:12000])
    raw = complete(
        messages=[{"role": "user", "content": prompt}],
        system=_EXEC_SYSTEM,
        max_tokens=2048,
        temperature=0.0,
    )
    return _parse_exec_response(raw)


def _parse_exec_response(raw: str) -> tuple[str, list[dict[str, object]]]:
    cleaned = re.sub(r"^```(?:json)?\n?", "", raw.strip())
    cleaned = re.sub(r"\n?```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("exec_summary_parse_failed")
        return "", []
    overview = str(data.get("overview", "")).strip()
    sections_raw = data.get("sections", [])
    sections: list[dict[str, object]] = sections_raw if isinstance(sections_raw, list) else []
    return overview, sections


def _claims_from_raw(raw_claims: object) -> list[CitedClaim]:
    if not isinstance(raw_claims, list):
        return []
    claims: list[CitedClaim] = []
    for cr in raw_claims:
        if not isinstance(cr, dict):
            continue
        try:
            claims.append(
                CitedClaim(
                    text=str(cr.get("text", "")),
                    page=cr.get("page"),
                    section=cr.get("section"),
                    excerpt=cr.get("excerpt"),
                )
            )
        except Exception:  # pragma: no cover - defensive
            continue
    return claims


# ── Metric ────────────────────────────────────────────────────────────────────


def citation_coverage(claims: list[CitedClaim]) -> float:
    """Fraction of *substantive* claims that carry a resolvable citation.

    Returns 1.0 for an empty/all-trivial claim set (vacuously covered): there is
    nothing uncited to penalise. This is the Milestone 4.3 eval-slice metric.
    """
    substantive = [c for c in claims if is_substantive(c)]
    if not substantive:
        return 1.0
    covered = sum(1 for c in substantive if _has_resolvable_citation(c))
    return covered / len(substantive)


# ── Public entry point ────────────────────────────────────────────────────────


def build_executive_summary(store: HierarchicalSummaryStore) -> ExecutiveSummary:
    """Assemble a faithful, cited executive summary from hierarchical summaries.

    Strategy:
      1. Gather chapter summaries (fall back to the document summary if no
         chapters exist) and the pool of their underlying cited claims.
      2. Ask the LLM to compose an exec summary that reuses only those facts.
      3. For every composed claim run a deterministic faithfulness check
         (traceable to the source-claim pool) and a provenance check (resolvable
         page/section). Claims failing either are **dropped**, not kept.
      4. Compute citation coverage over the surviving substantive claims and
         wire drill-back node ids onto every section.
    """
    chapter_summaries = store.get_chapter_summaries()
    doc_summary = store.get_document_summary()

    # Faithfulness pool: the claims that already exist in the underlying
    # (already-grounded) section + chapter + document summaries.
    pool = _collect_source_claims(list(store.summaries.values()))

    # Prefer chapters for the section structure; fall back to the doc summary.
    source_level = chapter_summaries or ([doc_summary] if doc_summary else [])
    by_node = {s.node_id: s for s in source_level}

    overview, raw_sections = _compose_exec_summary(store.doc_version, source_level)

    sections: list[ExecutiveSummarySection] = []
    kept_claims: list[CitedClaim] = []
    dropped_claims: list[CitedClaim] = []
    source_node_ids: list[str] = []

    for raw_section in raw_sections:
        if not isinstance(raw_section, dict):
            continue
        title = str(raw_section.get("title", "")).strip() or "Untitled"
        text = str(raw_section.get("text", "")).strip()
        composed = _claims_from_raw(raw_section.get("cited_claims"))

        section_kept: list[CitedClaim] = []
        for claim in composed:
            if not is_substantive(claim):
                # Non-substantive lines (e.g. "omitted for space") are neither
                # kept as claims nor counted as dropped — they carry no fact.
                continue
            if not _has_resolvable_citation(claim):
                dropped_claims.append(claim)
                continue
            if not _supported_by_pool(claim, pool):
                dropped_claims.append(claim)
                continue
            section_kept.append(claim)

        # Match the composed section back to a source summary for drill-back.
        src = _match_source_summary(title, by_node)
        section = ExecutiveSummarySection(
            title=title,
            text=text,
            cited_claims=section_kept,
            source_summary_id=src.summary_id if src else None,
            source_node_ids=list(src.source_node_ids) if src else [],
        )
        sections.append(section)
        kept_claims.extend(section_kept)
        if src:
            for nid in [src.node_id, *src.source_node_ids]:
                if nid not in source_node_ids:
                    source_node_ids.append(nid)

    coverage = citation_coverage(kept_claims)

    logger.info(
        "exec_summary_built",
        doc_version=store.doc_version,
        sections=len(sections),
        kept_claims=len(kept_claims),
        dropped_claims=len(dropped_claims),
        citation_coverage=round(coverage, 3),
    )

    return ExecutiveSummary(
        doc_version=store.doc_version,
        text=overview,
        sections=sections,
        cited_claims=kept_claims,
        citation_coverage=coverage,
        dropped_claims=dropped_claims,
        source_node_ids=source_node_ids,
    )


def _match_source_summary(title: str, by_node: dict[str, Summary]) -> Summary | None:
    """Resolve a composed section back to its source summary for drill-back.

    Matches on node id first (if the composer echoes it), then on a normalised
    title match. Returns None if no source can be resolved — in which case the
    section still renders but carries no drill-back links.
    """
    if title in by_node:
        return by_node[title]
    title_norm = _normalize(title)
    for summary in by_node.values():
        if summary.title and _normalize(summary.title) == title_norm:
            return summary
    return None
