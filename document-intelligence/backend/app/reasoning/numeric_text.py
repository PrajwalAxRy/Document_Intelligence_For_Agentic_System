"""Shared text-level numeric-literal extraction for the faithfulness gates.

Both the summarizer's pool-support check and the chat grounding layer must decide
"does this asserted number actually appear in the evidence?". That question is
distinct from the arithmetic in :mod:`app.reasoning.numeric` (which computes
values); here we only *extract and compare* the numeric literals a piece of text
asserts, as :class:`~decimal.Decimal`s so that ``120 == 120.0`` and the Indian
grouping ``1,20,000 == 120000`` — faithful restatements are never penalised over
formatting, while an altered figure still fails.

The one subtlety this module centralises (finding 3): a fiscal-period token such
as ``FY23`` / ``F.Y. 2023`` / a bare ``2023`` adjacent to ``FY`` must NOT be read
as the figure ``23`` / ``2023``. If it were, a stray ``23`` would ride along
wherever ``FY23`` appears and give a fabricated ``23`` a free pass through the
"numbers accounted for" logic. :func:`strip_fiscal_years` removes those tokens
before literal extraction; both call sites use it so their behaviour stays
identical.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

# Fiscal-period tokens to strip BEFORE extracting numeric literals so their digits
# are not mistaken for asserted figures. Covers ``FY23``, ``FY2023``, ``FY 23``,
# ``F.Y. 2023``, ``FY23-24``/``FY2023-24`` (ranges), and a 4-digit year that is
# immediately adjacent to an ``FY``/``F.Y.`` marker. Case-insensitive.
_FISCAL_YEAR_RE = re.compile(
    r"\bF\.?Y\.?\s*\d{2,4}(?:\s*[-/]\s*\d{2,4})?",
    re.IGNORECASE,
)

# Quarter tokens with a calendar year: ``Q1 2023``, ``Q3-2022``, ``Q4 FY23``-less
# variants. The whole token (quarter + year) is a date, not a financial magnitude,
# so it is stripped before literal extraction (finding 4).
_QUARTER_YEAR_RE = re.compile(
    r"\bQ[1-4]\s*[-/]?\s*(?:19|20)\d{2}\b",
    re.IGNORECASE,
)

# A bare 4-digit calendar year (1900–2099) that reads as a YEAR, not a magnitude.
# Conservative (finding 4): only stripped when it is
#   * adjacent to a date/period word (in/for/during/year/fiscal/ended/as of/…), OR
#   * introduced by ``Q<n>`` (handled above), OR
#   * a standalone parenthesised year e.g. "(2023)".
# A stray 4-digit financial figure (e.g. "1,250" — has grouping) or a year-shaped
# number used as a magnitude with a scale word ("2020 crore") is NOT stripped: the
# scale word / grouping marks it as a genuine figure. We therefore only strip a
# 4-digit year token when a date-context word sits immediately before or after it.
# Single-token date-context words (no multi-word phrases: the lookbehind branch
# below requires a fixed-width pattern). ``as of`` etc. are intentionally omitted
# to keep the year-strip conservative and the lookbehind fixed-width.
_DATE_CONTEXT = (
    r"in|for|during|by|since|until|till|through|year|years|yr|fiscal|calendar|"
    r"cy|ended|ending|ends|end|dated|the"
)
# Scale words that, if they immediately follow a year-shaped number, mark it as a
# genuine magnitude ("2020 crore") rather than a calendar year — never strip those.
_SCALE_WORD_AFTER = (
    r"crore|crores|cr|lakh|lakhs|lac|lacs|million|millions|mn|billion|billions|bn|"
    r"thousand|thousands|percent|%"
)
# Variable-width lookbehind is unsupported, so the "date-word THEN year" branch
# consumes the date word into group 1 and re-emits it (see :func:`strip_fiscal_years`)
# while dropping the year. The other branches use fixed-width lookbehind/lookahead.
_BARE_YEAR_RE = re.compile(
    rf"(?:\b({_DATE_CONTEXT})\s+(?:19|20)\d{{2}}(?!\s+(?:{_SCALE_WORD_AFTER})\b))"
    rf"|(?:\b(?:19|20)\d{{2}}(?=\s(?:{_DATE_CONTEXT})\b))"  # year THEN date-word
    rf"|(?:(?<=\()(?:19|20)\d{{2}}(?=\)))",  # parenthesised standalone year
    re.IGNORECASE,
)


def _strip_bare_year(match: re.Match[str]) -> str:
    """Replace a matched bare-year token, preserving a leading date word if present.

    The "date-word THEN year" branch captured the date word (group 1) so we can keep
    it while dropping only the year digits; the other branches captured nothing and
    collapse to a space.
    """
    lead = match.group(1)
    return f"{lead} " if lead else " "


# Numeric literals: integers/decimals with optional thousands separators (Western
# ``1,200`` and Indian ``1,20,000``) or a decimal part.
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def strip_fiscal_years(text: str) -> str:
    """Remove fiscal-/calendar-period tokens so their digits are not read as figures.

    ``"Revenue was 120 crore in FY23"`` → ``"Revenue was 120 crore in "`` — the
    ``23`` of ``FY23`` no longer pollutes the numeric-literal set, while the real
    figure ``120`` is untouched.

    Finding 4 extends this beyond ``FY``-adjacent years to two more date-only tokens
    so a stray year can never masquerade as an accounted-for magnitude:

    - quarter tokens with a year (``Q1 2023``); and
    - a bare 4-digit calendar year (1900–2099) that reads as a YEAR — i.e. it is
      adjacent to a date/period word (``in 2023``, ``2022 fiscal``) or is a
      standalone parenthesised year (``(2023)``).

    It stays conservative: a 4-digit number that reads as a genuine financial
    magnitude (thousands-grouped ``1,250``; or carrying a scale word, ``2020 crore``)
    is left intact — only unambiguous year tokens are removed.
    """
    out = _FISCAL_YEAR_RE.sub(" ", text)
    out = _QUARTER_YEAR_RE.sub(" ", out)
    out = _BARE_YEAR_RE.sub(_strip_bare_year, out)
    return out


def numeric_literals(text: str, *, strip_fy: bool = True) -> set[Decimal]:
    """The set of numeric literals asserted by ``text`` as Decimals for comparison.

    By default fiscal-year tokens are stripped first (finding 3) so ``FY23`` does
    not contribute a spurious ``23``. Decimal comparison means ``120`` equals
    ``120.0`` and ``1,20,000`` equals ``120000``.
    """
    source = strip_fiscal_years(text) if strip_fy else text
    tokens: set[Decimal] = set()
    for m in _NUMBER_RE.finditer(source):
        try:
            tokens.add(Decimal(m.group().replace(",", "")))
        except InvalidOperation:  # pragma: no cover - regex guarantees parseable
            continue
    return tokens


# ── Unit-aware ("typed") numeric extraction (shared runtime ⇄ eval) ────────────
#
# ``numeric_literals`` collapses ``12%``, ``12 crore``, ``$12``, ``12bps`` and
# ``12th`` all to the bare ``Decimal("12")``. That is too weak for the runtime
# faithfulness gates: a count→percentage reframe ("Attrition count was 12" →
# "Attrition was 12%") slips through because ``12`` == ``12``. The eval side
# (``eval_metrics``) already preserves a distinguishing UNIT/kind per figure; this
# helper centralises that logic so the eval and runtime gates share ONE extractor
# and never diverge again.
#
# Crucial boundary with the scale gate (do NOT double-handle scale words): magnitude
# SCALE words (crore/lakh/mn/bn/thousand and their abbreviations Cr/Lac/…) are
# reconciled separately by :func:`app.reasoning.units.parse_scale` (crore≡Cr). If the
# typed kind captured them, a spelled ``120 crore`` (no attached suffix) and an
# abbreviated ``120 Cr`` would get DIFFERENT kinds and a faithful figure would be
# wrongly dropped. So a scale suffix (``cr``/``mn``/``bn``/``k``/``b``/``m``) collapses
# to the BARE kind here; the typed kind only distinguishes the units the scale gate does
# NOT cover: percentage, currency symbol, basis points, percentage points, multiplier
# ``x``, and ordinal day suffixes.

# Non-scale unit suffixes that DO change the financial claim (and are not scale words).
# Ordered longest-first so "bps" is not truncated to "b" and ordinals win over "d".
_KIND_UNITS: tuple[str, ...] = (
    "bps",
    "pp",
    "st",
    "nd",
    "rd",
    "th",
    "x",
    "%",
)
# Scale-word suffixes reconciled by the scale gate — recognised so they are consumed
# (not left to bleed into the trailing look-ahead) but mapped to the BARE kind so
# ``120 Cr`` and spelled ``120 crore`` compare equal here (the scale gate does the
# magnitude reconciliation). Single-letter magnitude suffixes (k/m/b) live here too.
_SCALE_SUFFIXES: tuple[str, ...] = ("cr", "bn", "mn", "k", "m", "b", "d")
_ALL_TYPED_UNITS: tuple[str, ...] = _KIND_UNITS + _SCALE_SUFFIXES
_TYPED_UNIT_ALT = "|".join(re.escape(u) for u in _ALL_TYPED_UNITS)

# Currency symbols that bind to the FRONT of a figure (a currency swap is a real
# defect). An ISO word code ("USD"/"EUR") is deliberately NOT here so a symbol never
# reconciles with a word.
_CURRENCY_SYMBOLS = "$€£₹"
_CUR_ALT = f"[{re.escape(_CURRENCY_SYMBOLS)}]"

# A typed numeric literal: optional leading currency symbol, optional sign, the value
# (Western/Indian grouping or decimal), then an optional single-spaced non-scale/scale
# unit. The leading boundary look-behind refuses to start inside an identifier /
# hyphenated model name; the trailing look-ahead rejects a digit that runs into a
# longer identifier. Mirrors ``eval_metrics._NUMERIC_RE`` (currency may precede the
# sign here to also catch "₹-5"; both orders normalise identically).
_TYPED_NUMBER_RE = re.compile(
    rf"(?<![A-Za-z0-9\-])(?:{_CUR_ALT})?-?(?:{_CUR_ALT})?\d[\d,]*(?:\.\d+)?"
    rf"(?: ?(?:{_TYPED_UNIT_ALT}))?(?![A-Za-z0-9])"
)


class TypedFigure(NamedTuple):
    """A numeric figure tagged with its distinguishing non-scale unit-kind.

    ``value`` is the signed Decimal magnitude; ``kind`` is the normalised unit that
    makes the claim distinct from a bare number of the same value — one of:

    * ``""`` — a bare number (or a scale-only figure: ``120``, ``120 crore``,
      ``120 Cr``; scale reconciliation is the scale gate's job, not the kind's);
    * ``"%"`` — a percentage (``12%``, ``54 %``);
    * a currency symbol (``"$"``, ``"₹"``, ``"€"``, ``"£"``) — a currency figure;
    * ``"bps"`` / ``"pp"`` / ``"x"`` — basis points, percentage points, multiplier;
    * ``"ord"`` — an ordinal day (``20th``/``3rd``), so a date-day swap is caught.

    Two figures reconcile ONLY when both value AND kind match. A ``%`` figure is never
    satisfied by a bare or crore figure; ``120 crore`` and ``120 Cr`` both carry kind
    ``""`` so they still reconcile (their crore-vs-lakh distinction is the scale gate's).
    """

    value: Decimal
    kind: str


_ORDINAL_SUFFIXES = frozenset({"st", "nd", "rd", "th"})


def _classify_typed(match: str) -> TypedFigure | None:
    """Split one matched literal into ``(signed Decimal value, kind)``.

    Scale suffixes (cr/mn/bn/k/m/b/d) → the BARE kind (``""``) so scale is left to the
    scale gate; ``%`` / currency / bps / pp / x / ordinal are preserved as the kind.
    A currency symbol takes precedence as the kind over any (usually absent) suffix.
    Returns ``None`` if the core is not a parseable number.
    """
    literal = match.strip()
    currency = ""
    # A currency symbol may sit before or after the sign ("$-5" / "-$5" / "₹5").
    if literal and literal[0] in _CURRENCY_SYMBOLS:
        currency = literal[0]
        literal = literal[1:]
    sign = ""
    if literal.startswith("-"):
        sign = "-"
        literal = literal[1:]
    if literal and literal[0] in _CURRENCY_SYMBOLS:
        currency = literal[0]
        literal = literal[1:]

    unit = ""
    for u in _ALL_TYPED_UNITS:  # longest-first: "bps"/ordinals before "b"/"d"
        if literal.endswith(u):
            unit = u
            literal = literal[: -len(u)]
            break

    core = sign + literal.replace(",", "").strip().rstrip(".")
    if not core or core in {"-", "."}:
        return None
    try:
        value = Decimal(core)
    except InvalidOperation:  # pragma: no cover - regex guarantees parseable
        return None

    # Determine the distinguishing kind. Currency binds strongest (a currency swap is
    # a defect); then the non-scale unit; scale suffixes collapse to bare.
    if currency:
        kind = currency
    elif unit in _ORDINAL_SUFFIXES:
        kind = "ord"
    elif unit in _KIND_UNITS:
        kind = unit
    else:  # scale suffix (cr/mn/bn/k/m/b/d) or no suffix → bare (scale gate handles it)
        kind = ""
    return TypedFigure(value=value, kind=kind)


def kind_from_unit(unit: str | None) -> str:
    """Map a free-text unit label (e.g. a ``CalcResult.unit``) to a typed kind.

    ``"%"``/``"percent"`` → ``"%"``; a currency symbol → that symbol; ``"bps"`` /
    ``"pp"`` / ``"x"`` → themselves; an ordinal → ``"ord"``; anything else (a scale
    word, a bare/absent unit, an ISO currency WORD) → the BARE kind ``""`` so it
    reconciles with a bare figure and lets the scale gate own magnitude words. This
    lets a deterministic calc whose ``unit`` is ``"%"`` satisfy a ``"12%"`` claim
    figure on both value and kind.
    """
    if not unit:
        return ""
    u = unit.strip().lower()
    if not u:
        return ""
    if u in {"%", "percent", "percentage", "pct"}:
        return "%"
    if u in {"bps", "basis points", "basis point"}:
        return "bps"
    if u in {"pp", "percentage point", "percentage points"}:
        return "pp"
    if u == "x":
        return "x"
    if u in _ORDINAL_SUFFIXES:
        return "ord"
    # A leading currency symbol as the unit label (e.g. "$", "₹").
    if unit.strip() and unit.strip()[0] in _CURRENCY_SYMBOLS:
        return unit.strip()[0]
    return ""


# ── Clause-level figure↔label↔period attribution (shared summarizer ⇄ grounding) ─
#
# Both the summarizer's pool-support check and the chat grounding numeric gate must
# require that an asserted figure co-occurs with its metric LABEL — and, if the claim
# names a fiscal period, that PERIOD — inside a SINGLE clause of the cited evidence,
# not merely somewhere in the whole (possibly multi-metric) span. Whole-span set
# membership admits a metric swap ("profit was 120 crore" against "revenue was 120
# crore and profit was 20 crore") and a wrong-year attribution ("revenue was 120
# crore in FY23" against "…120 crore in FY22 and 150 crore in FY23"). This section is
# the ONE implementation of that discipline; the summarizer and grounding both import
# it so the two paths can never diverge.

# Stopwords stripped before keying on a claim's SUBJECT/LABEL words. These carry no
# metric identity, so requiring them as anchors would be noise; keeping the metric
# label words ("profit", "revenue", "margin") is what distinguishes a metric swap
# from a faithful restatement.
_STOPWORDS: frozenset[str] = frozenset(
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

# Qualifier / non-distinguishing anchor tokens (batch W). These survive :func:`anchor_tokens`
# (they are not in ``_STOPWORDS`` and are not numbers/scale words) yet carry NO metric
# identity — they are subject nouns, entity words, hedges, scope words, and reporting/copula
# verbs that a faithful LLM paraphrase freely ADDS around a terse RHP figure ("It *reported*
# revenue of 120 crore", "The *Company's* revenue was 120 crore", "*Total* revenue was 120
# crore", "Revenue *stood at* 120 crore", "The company *employs* 5,000 people"). Requiring
# them as anchors wrongly DROPS faithful, judge-approved restatements. They are removed when
# deriving a claim's LABEL HEAD (:func:`label_head_anchors`) so the subset check keys on the
# genuine metric label only.
#
# CRUCIAL — what stays OUT of this set (the disambiguation teeth): genuine metric-label nouns
# (revenue, profit, ebitda, margin, receivables, equipment, employees, subsidiaries, …) and
# the distinguishing modifiers ``net``/``gross``/``operating``/``before``/``after``/``tax``
# are NOT qualifiers, so "net profit" vs "gross profit" and "profit before tax" still bind to
# the right figure. This set only removes words that are metric-identity-neutral.
_QUALIFIER_STOPWORDS: frozenset[str] = frozenset(
    {
        # articles / determiners / possessives beyond the base stopwords
        "these",
        "those",
        "such",
        # entity / subject words (a figure's owner, never its metric identity)
        "company",
        "company's",
        "companys",
        "group",
        "group's",
        "firm",
        "business",
        "consolidated",
        "standalone",
        "they",
        "there",
        "he",
        "she",
        # scope words (do not distinguish one metric from another)
        "total",
        "overall",
        "aggregate",
        "combined",
        # hedges (a faithful restatement may soften/round a verbatim figure)
        "approximately",
        "approx",
        "about",
        "around",
        "roughly",
        "nearly",
        "almost",
        "over",
        "under",
        "some",
        "circa",
        # copula / reporting / linking verbs that introduce a figure
        "was",
        "were",
        "is",
        "are",
        "be",
        "been",
        "being",
        "stood",
        "reached",
        "reported",
        "recorded",
        "posted",
        "amounted",
        "totalled",
        "totaled",
        "came",
        "stands",
        "reaches",
        "reports",
        "records",
        "posts",
        # count-verb ⇄ noun equivalences ("employs" ⇄ "employees", "has" ⇄ "have"):
        # dropping the verb form lets "The company employs 5,000 people" bind to
        # "…had 5,000 employees…" on the shared noun anchor ("people"/"employees" both
        # kept, but the mismatched verb is not required on both sides).
        "employs",
        "employ",
        "employed",
        "employing",
        "has",
        "have",
        "had",
        "having",
    }
)


# Filler words that appear in coordinated-list constructions but carry no metric
# identity and must NOT be treated as a label-group when aligning a label-list to a
# figure-list (batch S). "respectively" is the canonical marker of a positional list
# ("A and B were X and Y respectively"); the linking verbs "stood"/"were"/"amounted"/
# "totalled"/"reached" introduce the figure block. They are stripped from a clause's
# anchor set ONLY for the positional-list detector below (the general anchor gate keeps
# them out already via stopwords or treats them as harmless extra anchors on both sides).
_LIST_FILLER: frozenset[str] = frozenset(
    {
        "respectively",
        "stood",
        "amounted",
        "totalled",
        "totaled",
        "reached",
        "came",
        "rose",
        "grew",
        "declined",
        "fell",
    }
)

# A fiscal-period token a claim/clause may name — ``FY23``, ``FY 2023``,
# ``F.Y. 22-23`` — used for period discipline. A calendar year is handled separately
# (see :func:`fiscal_periods`) so a bare ``2023`` and an ``FY23`` are treated as the
# SAME period, per batch-R "Also".
_FISCAL_YEAR_TOKEN_RE = re.compile(r"F\.?Y\.?\s*(\d{2,4})(?:\s*[-/]\s*(\d{2,4}))?", re.IGNORECASE)

# A bare 4-digit calendar year (1900–2099) that reads as a fiscal PERIOD for the
# co-occurrence discipline. Recognised so a claim that asserts "in 2023" and a span
# clause that says "in FY23" (or vice-versa) share a period token. This is the period
# axis only — it does NOT reintroduce the year as an accounted numeric literal (that
# stays stripped by :func:`strip_fiscal_years`).
_CALENDAR_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

# Calendar-DATE tokens ("March 31, 2023", "31 March 2023", "31st March", "March 2023").
# These are removed ONLY when assessing whether the claim's figure is AMBIGUOUS in the
# span (see :func:`_candidate_metric_figure_count`): a date's day/year digits are NOT alternative
# metric values that a label could bind to, so they must not make a genuinely
# single-metric span look multi-candidate and false-drop a faithful claim like
# "Property, plant and equipment was 450 crore … as at March 31, 2023". This is a
# disambiguation-only strip; it never affects the accounted numeric-literal set (that is
# governed by :func:`strip_fiscal_years`) nor the period axis (:func:`fiscal_periods`).
_MONTH_NAMES = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_CALENDAR_DATE_RE = re.compile(
    rf"\b(?:{_MONTH_NAMES})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*(?:19|20)\d{{2}})?"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH_NAMES})(?:\s*,?\s*(?:19|20)\d{{2}})?"
    rf"|\b(?:{_MONTH_NAMES})\s+(?:19|20)\d{{2}}",
    re.IGNORECASE,
)


def _strip_calendar_dates(text: str) -> str:
    """Remove full calendar-date tokens (month-name dates) for ambiguity assessment.

    Applied on top of :func:`strip_fiscal_years` so a date such as ``"March 31, 2023"``
    contributes neither a spurious day figure (``31``) nor a year figure (``2023``) when
    we COUNT how many candidate metric figures of the claim's kind a span holds. It is
    used only by :func:`_candidate_metric_figure_count`; the accounted numeric-literal set and
    the period axis are unaffected.
    """
    return _CALENDAR_DATE_RE.sub(" ", strip_fiscal_years(text))


# Common financial/currency abbreviations whose trailing ``.`` is NOT a clause
# boundary. Splitting on the period in "Rs. 120 Cr" would sever the metric label
# ("Revenue … Rs") from its figure ("120 Cr") and wrongly drop a FAITHFUL claim whose
# source abbreviates the currency (the common phrasing direction). Their periods are
# protected (Python ``re`` forbids a variable-width look-behind, so we neutralise the
# abbreviation dot before splitting; see :func:`clauses`).
_ABBREV_BEFORE_DOT: frozenset[str] = frozenset(
    {
        "rs",
        "inr",
        "no",
        "nos",
        "ltd",
        "pvt",
        "co",
        "corp",
        "inc",
        "vs",
        "approx",
        "est",
        "fig",
        "sec",
        "art",
        "cl",
        "para",
        "pg",
        "p",
    }
)
_ABBREV_DOT_RE = re.compile(
    rf"\b({'|'.join(sorted(_ABBREV_BEFORE_DOT, key=len, reverse=True))})\.", re.IGNORECASE
)
_ABBREV_SENTINEL = "\x00"  # stands in for a protected abbreviation dot during split

# STRONG clause boundaries inside a piece of evidence: sentence terminators and the
# common list separators. CRITICAL: a ``.``/``,`` flanked by digits is a decimal point
# / thousands separator (``1,200``, ``12.5``, Indian ``1,20,000``), NOT a clause
# boundary — splitting there would shred a grouped/decimal figure so no clause holds
# the whole number and a FAITHFUL numeric claim would be wrongly dropped. We therefore
# treat ``.``/``,`` as a boundary only when NOT flanked by digits on both sides; ``;``
# is always a boundary. Abbreviation dots (``Rs.``) are neutralised beforehand so they
# are not boundaries either. The coordinator ``and`` is handled SEPARATELY (see below):
# it is a boundary only for genuine figure-coordination, never inside a metric label.
_STRONG_SPLIT_RE = re.compile(r"(?<!\d)[.,](?!\d)|[;]", re.IGNORECASE)

# The coordinator ``and`` as a token, used to locate candidate split points WITHIN a
# strong-boundary fragment. Whether each ``and`` is actually a clause boundary is
# decided by :func:`_split_on_coordinating_and` — only when BOTH flanks independently
# carry a numeric figure (a real coordinated figure list, "Revenue was 120 crore and
# profit was 20 crore"). An ``and`` inside a metric LABEL ("Property, plant and
# equipment was 450 crore" — the left flank "Property, plant" carries no figure) is NOT
# a boundary, so the label is not shredded and a faithful single-figure claim survives.
_AND_TOKEN_RE = re.compile(r"\band\b", re.IGNORECASE)

# Aggressive splitter (strong boundaries + EVERY ``and``) used ONLY by the positional-
# list detector, which must separate a coordinated LABEL block ("Revenue and profit …")
# from its figure block to align labels to figures positionally. The main clause gate
# deliberately does NOT use this (it would re-shred labels); see :func:`_coordinate_clauses`.
_COORDINATE_SPLIT_RE = re.compile(r"(?<!\d)[.,](?!\d)|[;]|\band\b", re.IGNORECASE)

# Anchor tokenisation: numbers/currency/percent are stripped so the anchor keys on the
# metric label; a leading/trailing scale word (crore/Cr/…) is excluded so a spelled
# ``120 crore`` and abbreviated ``120 Cr`` still share their non-scale anchors.
_ANCHOR_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_ANCHOR_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Whitespace-collapsed, lower-cased text for clause/anchor comparison."""
    return _ANCHOR_WS_RE.sub(" ", text.strip().lower())


def _normalize_fy_year(year_a: str, year_b: str | None) -> str:
    """Normalise an ``FY`` token's captured year(s) to a canonical 4-digit year string.

    ``FY23`` → ``"2023"``; ``FY2023`` → ``"2023"``; ``FY 22-23`` → ``"2023"`` (the
    later year of a span). Returned as the bare 4-digit year so an ``FY23`` token and a
    bare calendar ``2023`` compare EQUAL (batch-R "Also": FY and calendar years align).
    """
    end = year_b or year_a
    n = int(end)
    if n < 100:  # two-digit year → 20xx
        n += 2000
    return str(n)


def fiscal_periods(text: str) -> set[str]:
    """Normalised fiscal-period tokens a piece of text names (e.g. ``{"2023"}``).

    Recognises BOTH ``FY``-style tokens (``FY23``/``F.Y. 2022-23``) and bare 4-digit
    calendar years (``2023``), normalising each to its canonical 4-digit year string so
    ``FY23`` and ``2023`` are treated as the SAME period. This is the shared period axis
    for the clause-level co-occurrence gate; it is deliberately independent of
    :func:`strip_fiscal_years` (which removes year DIGITS from the numeric-literal set)
    — a year is never an accounted magnitude, but it IS a period discriminator here.
    """
    periods: set[str] = set()
    for m in _FISCAL_YEAR_TOKEN_RE.finditer(text):
        periods.add(_normalize_fy_year(m.group(1), m.group(2)))
    # Strip the FY tokens before scanning bare years so an ``FY23-24`` range's inner
    # digits are not also read as bare calendar years (already captured above).
    without_fy = _FISCAL_YEAR_TOKEN_RE.sub(" ", text)
    for m in _CALENDAR_YEAR_RE.finditer(without_fy):
        periods.add(m.group())
    return periods


def anchor_tokens(text: str) -> set[str]:
    """The claim's key non-numeric words (subject/label), stopwords/numbers/scale removed.

    Fiscal-year tokens are stripped first so ``fy23`` is never treated as a label
    anchor (periods are handled by :func:`fiscal_periods`). Scale words (crore/Cr/lakh/
    …) are excluded so a spelled ``120 crore`` and an abbreviated ``120 Cr`` share their
    non-scale anchors — scale reconciliation is the scale gate's job, not the anchor's.
    """
    from app.reasoning.units import parse_scale

    words = strip_fiscal_years(normalize_text(text)).split()
    anchors: set[str] = set()
    for w in words:
        stripped = w.strip("₹%.,()")
        if not stripped or stripped in _STOPWORDS:
            continue
        if _ANCHOR_NUMBER_RE.fullmatch(stripped):
            continue
        if parse_scale(stripped) is not None:
            continue
        anchors.add(stripped)
    return anchors


# Synonym / morphological canonicalisation for LABEL-HEAD anchors (batch W). A faithful
# paraphrase may swap a count VERB for its NOUN ("The company *employs* 5,000 people" vs
# "…had 5,000 *employees*…") or a colloquial subject for the metric noun ("There are 12
# *subsidiaries*" vs "The company *has* 12 subsidiaries" — here the shared head is the noun
# "subsidiaries"). We map such surface variants to a single canonical head so the label-head
# subset check binds them. This is INTENTIONALLY narrow: only well-known count-noun synonym
# pairs are canonicalised; genuine metric distinctions (revenue vs profit, net vs gross) have
# NO entries and therefore never collapse. Keys and values are already lower-cased.
_ANCHOR_SYNONYMS: dict[str, str] = {
    # headcount: the verb "employs" is already a qualifier (dropped), leaving "people";
    # "people"/"staff"/"headcount"/"workforce" all denote the employee count.
    "people": "employees",
    "person": "employees",
    "persons": "employees",
    "staff": "employees",
    "headcount": "employees",
    "workforce": "employees",
    "employee": "employees",
    # counted-entity plural/singular normalisation so a count restatement aligns.
    "subsidiary": "subsidiaries",
    "plant": "plants",
    "outlet": "outlets",
    "store": "stores",
    "employees": "employees",
    "subsidiaries": "subsidiaries",
}


def _canonical_anchor(token: str) -> str:
    """Canonicalise a single anchor to its label-head form (synonym/number normalisation)."""
    return _ANCHOR_SYNONYMS.get(token, token)


def label_head_anchors(text: str) -> set[str]:
    """A claim's METRIC-LABEL HEAD anchors: :func:`anchor_tokens` minus non-distinguishing
    qualifier words (batch W), with count-noun synonyms canonicalised.

    ``anchor_tokens`` keeps every non-stopword, non-number, non-scale token — including the
    subject/entity words, hedges, scope words and reporting/copula verbs a faithful LLM
    paraphrase freely adds around a terse RHP figure. Requiring ALL of those as anchors made
    the subset check asymmetric and over-strict: it tolerated extra words in the EVIDENCE but
    not in the CLAIM, so "It reported revenue of 120 crore" / "The Company's revenue was 120
    crore" / "Total revenue was 120 crore" were wrongly dropped against "Revenue was 120
    crore". Stripping the qualifier set (:data:`_QUALIFIER_STOPWORDS`) leaves the genuine
    metric label ("revenue", "net profit", "employees") so the check keys on metric IDENTITY,
    not phrasing. The distinguishing modifiers net/gross/operating/before/after/tax are NOT
    qualifiers, so "gross profit" vs "net profit" still bind to different figures.
    """
    return {_canonical_anchor(a) for a in anchor_tokens(text) if a not in _QUALIFIER_STOPWORDS}


def _fragment_has_figure(fragment: str) -> bool:
    """Whether a text fragment independently asserts at least one numeric figure.

    Used to decide whether a coordinating ``and`` is a genuine figure-list boundary
    (both flanks carry a figure) or lies inside a metric label (a flank with no figure).
    Fiscal-year tokens are stripped first so a bare ``FY23`` year is not counted as a
    figure — otherwise "… in FY22 and equipment …" could be misread as coordinated.
    """
    return bool(_TYPED_NUMBER_RE.search(strip_fiscal_years(fragment)))


def _split_on_coordinating_and(fragment: str) -> list[str]:
    """Split a strong-boundary fragment on ``and`` ONLY for genuine figure-coordination.

    An ``and`` is treated as a clause boundary only when the text on BOTH sides of it —
    from the previous accepted boundary to this ``and``, and from this ``and`` to the
    next candidate boundary or the fragment end — independently carries a numeric figure.
    That is the shape of a real coordinated figure list ("Revenue was 120 crore and
    profit was 20 crore"). An ``and`` inside a multi-token metric label ("Property, plant
    and equipment was 450 crore" — the left flank "Property, plant" has no figure) is NOT
    a boundary, so the label survives intact and a faithful single-figure claim is not
    falsely dropped.
    """
    ands = list(_AND_TOKEN_RE.finditer(fragment))
    if not ands:
        return [fragment]
    parts: list[str] = []
    segment_start = 0  # start of the current (not-yet-emitted) clause
    for i, m in enumerate(ands):
        left = fragment[segment_start : m.start()]
        # Right flank: up to the NEXT candidate ``and`` (or fragment end) so each ``and``
        # is judged against the immediate conjunct that would follow it.
        right_end = ands[i + 1].start() if i + 1 < len(ands) else len(fragment)
        right = fragment[m.end() : right_end]
        if _fragment_has_figure(left) and _fragment_has_figure(right):
            parts.append(fragment[segment_start : m.start()])
            segment_start = m.end()
    parts.append(fragment[segment_start:])
    return parts


def clauses(text: str) -> list[str]:
    """Segment evidence into clauses on sentence/coordination boundaries.

    ``"Revenue was 120 crore and profit was 20 crore"`` →
    ``["Revenue was 120 crore", "profit was 20 crore"]`` so an asserted number must
    co-occur with its label inside a SINGLE clause, not merely inside the whole span.

    Genuine vs. label-internal ``and`` (batch T)
    --------------------------------------------
    The coordinator ``and`` is a clause boundary ONLY for genuine figure-coordination —
    when both flanks independently carry a figure (``"Revenue was 120 crore and profit
    was 20 crore"``). An ``and`` inside a multi-token metric LABEL — "Property, plant and
    equipment", "Trade and other receivables", "Research and development" — has a
    figure-less flank and is NOT split, so these ordinary balance-sheet / P&L line items
    are not shredded and a verbatim-faithful single-figure claim survives. The strict
    clause gate is still needed only to DISAMBIGUATE genuine multi-figure spans, which
    this preserves.

    A trailing abbreviation dot (``Rs.``, ``Ltd.``) is NOT a clause boundary — splitting
    there would sever a metric label from an abbreviated-currency figure ("Revenue …
    Rs. 120 Cr") and wrongly drop a faithful claim; those dots are neutralised before
    the split and restored afterwards.
    """
    protected = _ABBREV_DOT_RE.sub(lambda m: m.group(1) + _ABBREV_SENTINEL, text)
    parts: list[str] = []
    for fragment in _STRONG_SPLIT_RE.split(protected):
        parts.extend(_split_on_coordinating_and(fragment))
    return [c.replace(_ABBREV_SENTINEL, ".").strip() for c in parts if c.strip()]


def _coordinate_clauses(text: str) -> list[str]:
    """Aggressively segment on strong boundaries AND every ``and`` (positional detector).

    The positional-list detector must separate a coordinated LABEL block ("Revenue and
    profit before tax") from its figure block so labels can be aligned to figures
    positionally. That requires splitting on every ``and`` — the opposite of the main
    :func:`clauses` gate, which keeps label-internal ``and`` intact. This aggressive
    split is therefore private to :func:`_detect_positional_list`; the label case never
    reaches positional binding because it has < 2 figures (see the detector).
    """
    protected = _ABBREV_DOT_RE.sub(lambda m: m.group(1) + _ABBREV_SENTINEL, text)
    parts = [
        c.replace(_ABBREV_SENTINEL, ".").strip() for c in _COORDINATE_SPLIT_RE.split(protected)
    ]
    return [c for c in parts if c]


def _list_label_group(clause_text: str) -> frozenset[str]:
    """A clause's metric-label anchors with coordinated-list filler words removed.

    Used only by the positional-list detector: it drops linking verbs / ``respectively``
    so a conjunct like ``"20 crore respectively"`` reads as figure-ONLY (no real label)
    and ``"PAT stood at 500 crore"`` reads as label ``{"pat"}``. The general anchor gate
    is left untouched.
    """
    return frozenset(t for t in anchor_tokens(clause_text) if t not in _LIST_FILLER)


class _PositionalList(NamedTuple):
    """A detected coordinated ``A and B … X and Y`` construction, positionally paired.

    ``label_groups`` is the ordered list of metric-label anchor sets (one per conjunct);
    ``figures`` is the ordered list of typed figures. When the construction is a genuine
    positional list they have EQUAL length and ``label_groups[i]`` binds to ``figures[i]``.
    """

    label_groups: list[frozenset[str]]
    figures: list[TypedFigure]


def _detect_positional_list(evidence_text: str) -> _PositionalList | None:
    """Detect a coordinated ``A and B … X and Y (respectively)`` list in the evidence.

    Returns a :class:`_PositionalList` giving the ordered label-groups and the ordered
    figures ONLY when the construction is an unambiguous positional list — i.e. the
    labels are coordinated SEPARATELY from their figures (batch S). Returns ``None`` for
    the ordinary distributed pairing (``"Revenue was 120 crore and profit was 20 crore"``
    — each conjunct carries its own label AND its own figure) so that case keeps using the
    plain clause gate unchanged.

    The distinguishing signals of a separated positional list:

    * a clause that is **label-only** (real label anchors, no figure) — the label block
      of ``"Revenue and profit before tax were 120 crore and 20 crore respectively"`` and
      ``"EBITDA and PAT stood at 500 crore, 300 crore"``; AND
    * **≥2 distinct label-groups** and **≥2 figures** overall (a single repeated label
      across periods — ``"Revenue was 120 crore in FY23 and 100 crore in FY22"`` — is NOT
      a multi-label list; the period axis disambiguates it, so it is left to the clause
      gate).

    When detected, label-groups are the per-clause label sets in surface order (filler
    words dropped) and figures are the per-clause figures flattened in surface order. If
    the two lists do not have equal length the construction cannot be positionally
    aligned; the caller treats that as ambiguous and fails closed.
    """
    segs = _coordinate_clauses(evidence_text)
    label_groups: list[frozenset[str]] = []
    figures: list[TypedFigure] = []
    saw_label_only = False
    for seg in segs:
        seg_labels = _list_label_group(seg)
        # Preserve surface order of a clause's figures for positional pairing.
        seg_figs = [
            fig
            for m in _TYPED_NUMBER_RE.findall(strip_fiscal_years(seg))
            if (fig := _classify_typed(m)) is not None
        ]
        if seg_labels and not seg_figs:
            saw_label_only = True
        if seg_labels:
            label_groups.append(seg_labels)
        figures.extend(seg_figs)

    if not saw_label_only:
        return None  # ordinary distributed pairing — clause gate handles it
    if len(label_groups) < 2 or len(figures) < 2:
        return None  # not a multi-label coordinated list
    return _PositionalList(label_groups=label_groups, figures=figures)


def _positional_binding_ok(
    claim_figs: set[TypedFigure],
    claim_anchors: set[str],
    plist: _PositionalList,
) -> bool:
    """Whether the claim's figures bind to the RIGHT labels under positional alignment.

    Given a detected coordinated list whose label-groups align positionally to figures,
    a claim figure is accepted only if there is a position ``i`` where ``figures[i]``
    equals that figure AND the claim's label anchors are a subset of ``label_groups[i]``
    (the claim names the label positionally bound to that figure). Fail-closed:

    * if the label and figure lists cannot be aligned 1:1 (unequal length) the
      construction is ambiguous → drop;
    * a claim whose figure sits at a position bound to a DIFFERENT label ("Profit was
      120 crore" where 120 is bound to "revenue") finds no satisfying position → drop;
    * the positionally-correct claim ("Profit before tax was 20 crore") matches the
      position where the figure and its own label coincide → accepted.

    A claim with no label anchors cannot be uniquely bound in a multi-label list, so it
    is dropped (fail-closed) rather than allowed to float onto any figure.
    """
    groups = plist.label_groups
    figures = plist.figures
    if len(groups) != len(figures):
        return False  # cannot align 1:1 → ambiguous, fail closed
    if not claim_anchors:
        return False  # no label to bind in a multi-label list → fail closed
    for figure in claim_figs:
        bound = False
        for grp, fig in zip(groups, figures, strict=True):
            if fig == figure and claim_anchors <= grp:
                bound = True
                break
        if not bound:
            return False
    return True


def _candidate_metric_figure_count(evidence_text: str) -> int:
    """How many genuine metric figures the span holds — across ALL unit-kinds.

    The strict clause/positional gate is only needed to DISAMBIGUATE — i.e. when the span
    holds MORE THAN ONE metric figure a label could bind to, since only then could a label
    bind to the wrong number (metric swap, wrong-year, positional list). Ambiguity is NOT
    partitioned by unit-kind: a mixed-kind span such as ``"Revenue was 120 crore and EBITDA
    margin was 25%"`` holds two figures (one bare, one ``%``), each the sole member of its
    kind; if ambiguity were counted per-kind each would look unique and fall to the lenient
    whole-span fallback, admitting a CROSS-KIND swap ("EBITDA margin was 120 crore" /
    "Revenue was 25%") because both anchors and both values appear *somewhere* in the span.
    Counting across kinds keeps such a span multi-candidate so the strict clause gate binds
    each figure to its own clause and the swap fails closed.

    Date components (a day such as ``31`` or a year such as ``2023`` inside
    ``"March 31, 2023"``) are NOT alternative metric values, so they are stripped
    (:func:`_strip_calendar_dates`) before counting; otherwise an ordinary single-metric
    line item with a trailing date would look multi-candidate and false-drop a faithful
    multi-token label ("Property, plant and equipment was 450 crore as at March 31, 2023").

    Returns the number of DISTINCT ``(value, kind)`` metric figures in the span. A count of
    ``<= 1`` means the span holds a single genuine metric figure — unambiguous — and the
    whole-span fallback (batch T) applies.
    """
    span_figs = typed_numeric_literals(_strip_calendar_dates(evidence_text), strip_fy=False)
    return len(span_figs)


def numbers_co_occur_in_a_clause(claim_text: str, evidence_text: str) -> bool:
    """Every figure the claim asserts co-occurs with its label (+period) in ONE clause.

    The shared core of the metric-swap / wrong-year fix. It is NOT enough for a claim's
    number to appear *somewhere* in the evidence and its label *somewhere else*: a span
    that bundles two metrics sharing a unit ("Revenue was 120 crore and profit was 20
    crore") would let a swap ("Profit was 120 crore") slip through under whole-span set
    membership. Instead we segment the evidence into clauses and require, for EVERY
    typed numeric figure the claim asserts, a SINGLE evidence clause that contains:

      - that exact figure matched on BOTH value AND unit-kind (fiscal-years stripped);
      - all of the claim's non-numeric anchor tokens (subject/label); and
      - if the claim names a fiscal period, that same period (a clause naming a
        DIFFERENT period is rejected; a clause naming no period does not conflict).

    Fail-closed: if any asserted figure cannot find such a clause, ``False``.
    Examples that DROP:
      * evidence "Revenue was 120 crore and profit was 20 crore" ⊬ "Profit was 120
        crore" (120 lives in the *revenue* clause, not the profit clause);
      * evidence "Revenue was 120 crore in FY22 and 150 crore in FY23" ⊬ "Revenue was
        120 crore in FY23" (120 lives in the FY22 clause — wrong-year attribution).

    Coordinated positional lists (batch S)
    --------------------------------------
    A ``"A and B … X and Y respectively"`` / ``"A and B stood at X, Y"`` construction
    coordinates the labels SEPARATELY from their figures, so naive clause splitting
    produces a fragment ("profit before tax were 120 crore") that binds a label to the
    WRONG figure. When such a construction is detected (:func:`_detect_positional_list`)
    the label-list is aligned POSITIONALLY to the figure-list and a claim's figure is
    accepted only if its label matches the label-group positionally bound to that figure.
    If the construction cannot be unambiguously aligned, or the claim's label matches the
    WRONG position, the claim is dropped (fail-closed) — faithfulness over coverage. The
    ordinary distributed pairing ("Revenue was 120 crore and profit was 20 crore") and a
    single-label multi-period list ("… 120 crore in FY23 and 100 crore in FY22") are NOT
    treated as positional lists and keep the plain clause gate.
    """
    claim_figs = typed_numeric_literals(claim_text)
    if not claim_figs:
        return True  # no figure to attribute; caller handles worded/other gates
    claim_anchors = anchor_tokens(claim_text)
    # The claim's metric-label HEAD — anchors minus non-distinguishing qualifiers (batch W).
    # Used for the subset checks so a faithful paraphrase that ADDS subject/hedge/reporting
    # words ("It reported revenue of 120 crore") is not wrongly dropped, while the metric
    # label ("revenue", "net profit") — and thus the disambiguation teeth — is preserved.
    claim_head = label_head_anchors(claim_text)
    claim_periods = fiscal_periods(claim_text)

    # DISAMBIGUATION is needed only when the span holds more than one metric figure — the
    # sole case where a label could bind to the wrong number (metric swap / wrong-year /
    # positional list / CROSS-KIND swap). Ambiguity is counted across ALL unit-kinds, NOT
    # partitioned by the claim figure's kind: a mixed-kind span ("Revenue was 120 crore and
    # EBITDA margin was 25%") holds two figures, each the sole member of its kind; a per-kind
    # count would call each unique and drop to the lenient whole-span fallback, admitting a
    # cross-kind swap ("EBITDA margin was 120 crore" / "Revenue was 25%"). Counting across
    # kinds keeps such a span multi-candidate so the strict clause gate binds each figure to
    # its own clause and the swap fails closed. When the span holds a single genuine metric
    # figure, a clause-boundary artefact (a comma label "Property, plant and equipment", a
    # label-internal "and") must never false-drop a faithful claim: fall straight to the
    # whole-span anchor+figure(+period) membership check (batch T). Date components
    # ("March 31, 2023") are not alternative metric values and do not create ambiguity
    # (see :func:`_candidate_metric_figure_count`).
    ambiguous = _candidate_metric_figure_count(evidence_text) > 1
    if not ambiguous:
        return all(
            _whole_span_supports(figure, claim_head, claim_periods, evidence_text, claim_anchors)
            for figure in claim_figs
        )

    # Coordinated positional list (batch S): when the evidence separates the label list
    # from the figure list ("A and B were X and Y respectively"), the plain clause gate
    # mis-binds a label to the wrong figure. The positional alignment IS the correct
    # attribution here, so it wholly REPLACES the clause loop for such evidence: accept
    # only if every claim figure binds to its positionally-correct label; else drop.
    plist = _detect_positional_list(evidence_text)
    if plist is not None:
        return _positional_binding_ok(claim_figs, claim_anchors, plist)

    # Genuine multi-candidate span: keep the strict clause gate so metric-swap /
    # wrong-year attributions fail closed. Every claim figure must co-occur with the claim's
    # LABEL-HEAD anchors (+ a compatible period, if named) inside a SINGLE clause. Keying on
    # the label head (not the full anchor set) tolerates extra claim qualifiers ("Total
    # revenue was 120 crore" against a "Revenue was 120 crore and profit was 20 crore" span
    # still binds to the revenue clause) while the essential metric label must still bind to
    # the RIGHT figure's clause — so metric-swap / wrong-year / cross-kind still fail closed.
    segs = clauses(evidence_text)
    for figure in claim_figs:
        matched = False
        for clause in segs:
            if figure not in typed_numeric_literals(clause):
                continue
            if not claim_head <= label_head_anchors(clause):
                continue
            if claim_periods:
                clause_periods = fiscal_periods(clause)
                if clause_periods and not (claim_periods & clause_periods):
                    continue
            matched = True
            break
        if not matched:
            return False
    return True


def _whole_span_supports(
    figure: TypedFigure,
    claim_head: set[str],
    claim_periods: set[str],
    evidence_text: str,
    claim_anchors: set[str] | None = None,
) -> bool:
    """Whole-span label-head+figure(+period) membership — the unambiguous-figure fallback.

    Used only when the span holds a single genuine metric figure (no other metric figure of
    ANY kind to confuse it with — see :func:`_candidate_metric_figure_count`). Because there
    is exactly ONE candidate figure, no metric SWAP is possible; the only same-span teeth are
    (a) the figure's value/kind/scale (checked here + by the scale gate) and (b) the fiscal
    period. So the label alignment need only confirm the claim names the SAME metric, not that
    it repeats every word the terse source used. The check therefore keys on the claim's
    LABEL HEAD (:func:`label_head_anchors` — qualifiers/hedges/reporting verbs removed):

      - the figure must appear in the span on value AND unit-kind;
      - the claim's label-head anchors must be a SUBSET of the span's label-head anchors, so
        a faithful paraphrase that ADDS qualifier words ("It reported revenue of 120 crore",
        "The Company's revenue was 120 crore", "Total revenue was 120 crore", "Revenue stood
        at 120 crore") is not wrongly dropped — while a genuinely different metric label
        ("Gross profit" vs a span that only supports "Net profit") is NOT a subset and DROPS;
      - if the claim's label head is EMPTY after qualifier removal (a bare "It was 120
        crore"), require a non-trivial anchor INTERSECTION with the span instead of a vacuous
        subset match, so a label-free claim does not float onto an arbitrary single figure;
      - if the claim names a fiscal period, the span must name that same period (a span
        naming no period does not conflict), preserving wrong-year on a single-figure span.

    This rescues an ordinary multi-token label ("Property, plant and equipment was 450 crore
    … as at March 31, 2023") whose comma / label-internal "and" fragmented the clause, and
    every faithful qualified restatement, without admitting any ambiguous multi-figure
    attribution (which never reaches here).
    """
    if figure not in typed_numeric_literals(evidence_text):
        return False
    span_head = label_head_anchors(evidence_text)
    if claim_head:
        if not claim_head <= span_head:
            return False
    else:
        # Label-free claim (all its anchors were qualifiers): require a non-trivial shared
        # anchor with the span rather than a vacuous subset match, so "It was 120 crore" does
        # not float onto an arbitrary lone figure. The intersection uses the FULL anchor sets
        # (qualifiers included) so a bare restatement that still shares a subject word binds.
        full_claim_anchors = claim_anchors if claim_anchors is not None else set()
        if not (full_claim_anchors & anchor_tokens(evidence_text)):
            return False
    if claim_periods:
        span_periods = fiscal_periods(evidence_text)
        if span_periods and not (claim_periods & span_periods):
            return False
    return True


def typed_numeric_literals(text: str, *, strip_fy: bool = True) -> set[TypedFigure]:
    """The set of unit-aware numeric figures asserted by ``text``.

    Each figure is a :class:`TypedFigure` ``(value, kind)`` so the faithfulness gates
    can require a match on BOTH value and unit-kind — a ``%`` figure is only satisfied
    by a ``%`` figure, a currency figure by the same currency, a bare number by a bare
    number — while scale words (crore≡Cr) remain the scale gate's concern (kind ``""``).

    Fiscal-year tokens are stripped first (finding 3) so ``FY23`` never contributes a
    spurious ``23``. This is the SINGLE unit-aware extractor shared by both the runtime
    gates (grounding/summarizer) and the eval metrics.
    """
    source = strip_fiscal_years(text) if strip_fy else text
    out: set[TypedFigure] = set()
    for m in _TYPED_NUMBER_RE.findall(source):
        fig = _classify_typed(m)
        if fig is not None:
            out.add(fig)
    return out


# ── String-form unit-aware extraction (the eval-side surface, shared regex) ─────
#
# The eval metrics compare figures as normalised STRINGS that preserve the FULL
# surface unit (``"768d"``, ``"₹40cr"``, ``"20th"``, ``"-12%"``) rather than a
# collapsed (value, kind). Both live here now so there is ONE numeric regex
# (:data:`_TYPED_NUMBER_RE`) behind the whole codebase; :mod:`app.reasoning.eval_metrics`
# imports :func:`split_unit_surface` and :func:`numeric_string_literals` from here.

# Full surface-unit vocabulary (scale suffixes included, e.g. "cr"/"mn"/"bn"/"d")
# used for the STRING form so the eval side keeps "768d" != "768" and "₹40cr" intact.
# Ordered longest-first for correct trailing-unit stripping.
_SURFACE_UNITS: tuple[str, ...] = (
    "bps",
    "pp",
    "cr",
    "bn",
    "mn",
    "st",
    "nd",
    "rd",
    "th",
    "d",
    "k",
    "m",
    "b",
    "x",
    "%",
)


def split_unit_surface(literal: str) -> tuple[str, str, str]:
    """Split a matched literal into ``(currency, signed numeric core, unit)`` strings.

    e.g. ``"768d" -> ("", "768", "d")``, ``"40%" -> ("", "40", "%")``,
    ``"$0.01" -> ("$", "0.01", "")``, ``"₹40cr" -> ("₹", "40", "cr")``,
    ``"20th" -> ("", "20", "th")``, ``"-12%" -> ("", "-12", "%")``. A leading ``-``
    sign is kept on the core; a leading currency symbol is captured; thousands
    separators, an inner space before the unit, and a stray trailing ``.`` are stripped.
    This is the eval-side normalisation (full surface unit preserved).
    """
    sign = ""
    if literal.startswith("-"):
        sign = "-"
        literal = literal[1:]
    currency = ""
    if literal and literal[0] in _CURRENCY_SYMBOLS:
        currency = literal[0]
        literal = literal[1:]
    unit = ""
    for u in _SURFACE_UNITS:  # longest-first: "bps"/ordinals before "b"/"d"
        if literal.endswith(u):
            unit = u
            literal = literal[: -len(u)]
            break
    core = sign + literal.replace(",", "").strip().rstrip(".")
    return currency, core, unit


# Window (chars after a figure) in which a SPELLED-OUT scale word ("120 crore",
# "120 lakh") is bound to that figure. Small so a scale word far downstream is not
# spuriously attached to an earlier bare number. Mirrors the runtime scale window in
# :mod:`app.reasoning.grounding` so the eval and runtime scale-binding agree.
_SURFACE_SCALE_WINDOW = 12


def numeric_string_literals(text: str | None) -> set[str]:
    """Normalised surface-form numeric literals (e.g. ``{"54", "40%", "768d", "$0.01"}``).

    The eval-side extractor: thousands separators and an inner space before a unit are
    stripped so ``1,024`` matches ``1024`` and ``54 %`` matches ``54%``; a recognised
    unit suffix, a leading currency symbol, and an ordinal day suffix are PRESERVED.
    Fiscal-years are NOT stripped here (the eval side historically did not) — the caller
    provides answer/context text directly. Shares :data:`_TYPED_NUMBER_RE` with the
    runtime typed extractor so the two number systems cannot diverge.

    Spaced spelled scale words (finding, batch Q)
    ---------------------------------------------
    A bare match like ``"120"`` from ``"120 crore"`` used to drop the scale entirely,
    so the two-way generation gate treated ``120 crore`` ≡ ``120 lakh`` (a 100x
    magnitude error). When a figure carries NO attached unit but a spelled scale word
    immediately follows it (within :data:`_SURFACE_SCALE_WINDOW` chars), the canonical
    scale — resolved by :func:`app.reasoning.units.parse_scale` (the same helper the
    runtime grounding path uses) — is appended to the normalised figure so the scale
    stays part of the claim. ``120 crore`` → ``"120crore"`` and ``120 lakh`` →
    ``"120lakh"`` no longer reconcile, while ``120 crore`` still matches ``120 crore``.
    Attached suffixes (``120cr``, ``40%``) are untouched — those already carry a unit.
    """
    if not text:
        return set()
    from app.reasoning.units import parse_scale

    out: set[str] = set()
    for m in _TYPED_NUMBER_RE.finditer(text):
        currency, core, unit = split_unit_surface(m.group())
        if not core or core in {"-", "."}:
            continue
        if not unit:
            # No attached unit: a spelled scale word immediately following the figure
            # ("120 crore") qualifies THIS figure. Canonicalise it (crore/Cr → "crore")
            # so the scale stays part of the normalised token and a crore↔lakh mismatch
            # fails the gate instead of collapsing to a bare equality.
            window = text[m.end() : m.end() + _SURFACE_SCALE_WINDOW]
            scale = parse_scale(window)
            if scale is not None:
                unit = scale.value
        out.add(currency + core + unit)
    return out
