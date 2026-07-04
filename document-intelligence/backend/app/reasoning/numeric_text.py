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
