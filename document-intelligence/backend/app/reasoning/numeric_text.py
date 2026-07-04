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

# Numeric literals: integers/decimals with optional thousands separators (Western
# ``1,200`` and Indian ``1,20,000``) or a decimal part.
_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def strip_fiscal_years(text: str) -> str:
    """Remove fiscal-period tokens so their digits are not read as figures.

    ``"Revenue was 120 crore in FY23"`` → ``"Revenue was 120 crore in "`` — the
    ``23`` of ``FY23`` no longer pollutes the numeric-literal set, while the real
    figure ``120`` is untouched.
    """
    return _FISCAL_YEAR_RE.sub(" ", text)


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
