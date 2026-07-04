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
