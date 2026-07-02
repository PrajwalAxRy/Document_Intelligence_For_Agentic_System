"""Unit / period / scale guards for the numeric-fidelity layer (Milestone 4.1).

Indian financial documents mix magnitude scales freely — ₹ lakh (1e5),
₹ crore (1e7), ₹ million (1e6), ₹ billion (1e9), ₹ thousand (1e3) — and report
figures across fiscal periods (FY22, FY23, ...). Combining values expressed in
different scales, or across mismatched fiscal periods, is the single
highest-severity failure mode for a financial tool.

This module provides three things:

1. :func:`parse_scale` — detect a magnitude scale from a header/caption/label.
2. :func:`normalize` / :func:`to_common_scale` — convert values to a common
   scale *before* any cross-value arithmetic.
3. :func:`guard_same_scale` / :func:`guard_same_period` — reconciliation guards
   that FLAG (raise :class:`NumericGuardError`) rather than silently combining
   mismatched or unknown units/periods.

The guarding behavior is safety-critical: a unit mismatch must be flagged, never
silently answered.
"""

from __future__ import annotations

import re
from decimal import Decimal

from app.core.logging import get_logger
from app.models.numeric import (
    CellProvenance,
    FlagKind,
    NumericFlag,
    NumericGuardError,
    Scale,
)

logger = get_logger(__name__)

# Multiplier (in base units) for each scale. Decimal for exact conversion.
SCALE_FACTORS: dict[Scale, Decimal] = {
    Scale.unit: Decimal("1"),
    Scale.thousand: Decimal("1000"),
    Scale.lakh: Decimal("100000"),
    Scale.million: Decimal("1000000"),
    Scale.crore: Decimal("10000000"),
    Scale.billion: Decimal("1000000000"),
}

# Surface forms → canonical scale. Longer / more specific forms are matched
# first (see ``_SCALE_PATTERNS`` ordering) so e.g. "mn" does not shadow "million".
_SCALE_ALIASES: dict[Scale, tuple[str, ...]] = {
    Scale.crore: ("crore", "crores", "cr", "cr.", "crs"),
    Scale.lakh: ("lakh", "lakhs", "lac", "lacs", "lakhs."),
    Scale.billion: ("billion", "billions", "bn", "bln"),
    Scale.million: ("million", "millions", "mn", "mln"),
    Scale.thousand: ("thousand", "thousands", "'000", "000s"),
}

# Precompiled, word-boundary-aware patterns, ordered longest-alias-first so that
# specific tokens win over generic ones.
_SCALE_PATTERNS: list[tuple[Scale, re.Pattern[str]]] = []
_alias_pairs: list[tuple[Scale, str]] = [
    (scale, alias) for scale, aliases in _SCALE_ALIASES.items() for alias in aliases
]
for _scale, _alias in sorted(_alias_pairs, key=lambda p: len(p[1]), reverse=True):
    _SCALE_PATTERNS.append((_scale, re.compile(rf"(?<![a-z]){re.escape(_alias)}(?![a-z])", re.I)))

# Fiscal-period detection. Accepts FY22, FY2022, FY 22, FY2021-22, F.Y. 2022.
_FY_PATTERN = re.compile(r"\bF\.?\s*Y\.?\s*(\d{2,4})(?:\s*[-–]\s*(\d{2,4}))?", re.I)

# INR currency markers: the rupee sign and its common textual forms. A magnitude
# scale (lakh/crore/million) is NOT inherently a currency — only label a value INR
# when one of these currency tokens is present alongside it.
_INR_PATTERN = re.compile(r"₹|(?<![a-z])(?:inr|rs|rupees?)(?![a-z])", re.I)


def is_inr_currency(text: str | None) -> bool:
    """Whether ``text`` carries an INR currency marker (₹ / INR / Rs / rupees).

    Used so a detected magnitude scale (e.g. 'lakh') is only labelled the INR unit
    when the source column/caption is actually a currency, not e.g. a count in
    lakhs of units.
    """
    if not text:
        return False
    return bool(_INR_PATTERN.search(text))


def parse_scale(text: str | None) -> Scale | None:
    """Detect the magnitude scale referenced in ``text``.

    Returns ``None`` when no scale token is present (caller decides whether the
    absence is an error via the guards).
    """
    if not text:
        return None
    for scale, pattern in _SCALE_PATTERNS:
        if pattern.search(text):
            return scale
    return None


def parse_fiscal_period(text: str | None) -> str | None:
    """Normalize a fiscal-period label to a canonical ``FYYYYY`` string.

    ``FY22`` / ``FY2022`` / ``FY 2021-22`` all normalize to ``FY2022`` (the
    later year of a span). Returns ``None`` when no fiscal period is present.
    """
    if not text:
        return None
    match = _FY_PATTERN.search(text)
    if not match:
        return None
    end = match.group(2) or match.group(1)
    year = int(end)
    if year < 100:  # two-digit year → 20xx
        year += 2000
    return f"FY{year}"


def scale_factor(scale: Scale) -> Decimal:
    """Return the base-unit multiplier for ``scale``."""
    return SCALE_FACTORS[scale]


def normalize(value: Decimal | float | int, scale: Scale, target: Scale = Scale.unit) -> Decimal:
    """Convert ``value`` from ``scale`` into ``target`` scale (exact Decimal)."""
    dvalue = value if isinstance(value, Decimal) else Decimal(str(value))
    return dvalue * SCALE_FACTORS[scale] / SCALE_FACTORS[target]


def to_common_scale(
    values: list[tuple[Decimal | float | int, Scale]],
    target: Scale = Scale.unit,
) -> list[Decimal]:
    """Normalize a list of ``(value, scale)`` pairs to a single ``target`` scale."""
    return [normalize(v, s, target) for v, s in values]


def guard_known_scales(
    scales: list[Scale | None],
    *,
    provenance: list[CellProvenance] | None = None,
) -> None:
    """Flag if any scale is unknown/undetected.

    Use before :func:`normalize`-ing operands to a common scale: distinct *known*
    scales are fine (they will be converted), but an unknown scale means we would
    have to assume a magnitude — which we refuse to do.
    """
    prov = provenance or []
    if any(s is None for s in scales):
        flag = NumericFlag(
            kind=FlagKind.unknown_unit,
            message=(
                "Cannot normalize values: at least one operand has an unknown/undetected "
                "unit scale. Refusing to assume a scale."
            ),
            provenance=prov,
        )
        logger.warning("numeric_guard_unknown_unit", scales=[str(s) for s in scales])
        raise NumericGuardError(flag)


def guard_same_scale(
    scales: list[Scale | None],
    *,
    provenance: list[CellProvenance] | None = None,
) -> None:
    """Flag if scales are unknown or inconsistent.

    Raises :class:`NumericGuardError` with an ``unknown_unit`` flag when any
    scale is ``None``, or a ``unit_mismatch`` flag when two or more distinct
    known scales are present. Callers that intend to combine values must call
    this (or normalize first) — mismatches are never silently accepted.
    """
    prov = provenance or []
    if any(s is None for s in scales):
        flag = NumericFlag(
            kind=FlagKind.unknown_unit,
            message=(
                "Cannot combine values: at least one operand has an unknown/undetected "
                "unit scale. Refusing to answer rather than assume a scale."
            ),
            provenance=prov,
        )
        logger.warning("numeric_guard_unknown_unit", scales=[str(s) for s in scales])
        raise NumericGuardError(flag)

    distinct = {s for s in scales if s is not None}
    if len(distinct) > 1:
        flag = NumericFlag(
            kind=FlagKind.unit_mismatch,
            message=(
                "Refusing to combine values with mismatched unit scales: "
                f"{sorted(s.value for s in distinct)}. Normalize to a common scale first."
            ),
            provenance=prov,
        )
        logger.warning("numeric_guard_unit_mismatch", scales=sorted(s.value for s in distinct))
        raise NumericGuardError(flag)


def guard_same_period(
    periods: list[str | None],
    *,
    provenance: list[CellProvenance] | None = None,
) -> None:
    """Flag if fiscal periods are inconsistent for an operation that requires it.

    Used for operations that must operate within a single period (e.g. summing
    line items of one fiscal year). Distinct known periods raise a
    ``period_mismatch`` flag. ``None`` periods are permitted here (period may be
    genuinely irrelevant, e.g. a static ratio); period-aware callers that
    *require* a period should validate presence explicitly.
    """
    prov = provenance or []
    distinct = {p for p in periods if p is not None}
    if len(distinct) > 1:
        flag = NumericFlag(
            kind=FlagKind.period_mismatch,
            message=(
                "Refusing to combine values from mismatched fiscal periods: " f"{sorted(distinct)}."
            ),
            provenance=prov,
        )
        logger.warning("numeric_guard_period_mismatch", periods=sorted(distinct))
        raise NumericGuardError(flag)
