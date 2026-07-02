"""The ``calculate()`` tool — the ONLY path for numeric arithmetic (Milestone 4.1).

Every arithmetic operation in the system (ratios, growth rates, dilution,
totals, percentages, differences) MUST go through this module. LLMs are
unreliable at generating precise numbers, so the model chooses the *formula* and
this deterministic tool computes the *value* — never free-hand LLM arithmetic.

All money math uses :class:`decimal.Decimal` for exactness (0.1 + 0.2 == 0.3
holds here, unlike binary floats). Free-form expressions are evaluated by a
whitelisted AST walker (:func:`_safe_eval`) — NEVER Python's built-in ``eval``.

Every result is a structured :class:`~app.models.numeric.CalcResult` that
carries the operation, exact operands, and any provenance references passed in,
so any figure is fully reproducible and auditable.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from decimal import Decimal, DecimalException, getcontext

from app.core.logging import get_logger
from app.models.numeric import (
    CalcResult,
    CellProvenance,
    FlagKind,
    NumericFlag,
    NumericGuardError,
    Operation,
    Scale,
)
from app.reasoning.units import guard_known_scales, normalize

logger = get_logger(__name__)

# Generous precision for financial magnitudes (crore-scale sums stay exact).
getcontext().prec = 50

Number = Decimal | float | int


def _to_decimal(value: Number) -> Decimal:
    """Coerce a numeric input to Decimal exactly (via str to avoid float noise)."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


# ── Safe expression evaluator ───────────────────────────────────────────────

_BIN_OPS: dict[type[ast.operator], Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Decimal], Decimal]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Whitelisted named functions available inside expressions.
_FUNCS: dict[str, Callable[..., Decimal]] = {
    "abs": lambda x: abs(x),
    "min": lambda *xs: min(xs),
    "max": lambda *xs: max(xs),
    "sum": lambda *xs: sum(xs, Decimal(0)),
}


def _eval_node(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant in expression: {node.value!r}")
        return _to_decimal(node.value)
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise ValueError(f"Operator not allowed: {op_type.__name__}")
        return _BIN_OPS[op_type](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        unary_type = type(node.op)
        if unary_type not in _UNARY_OPS:
            raise ValueError(f"Unary operator not allowed: {unary_type.__name__}")
        return _UNARY_OPS[unary_type](_eval_node(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("Only whitelisted function calls are allowed")
        if node.keywords:
            raise ValueError("Keyword arguments are not allowed in expressions")
        args = [_eval_node(a) for a in node.args]
        return _FUNCS[node.func.id](*args)
    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def _safe_eval(expression: str) -> Decimal:
    """Evaluate a whitelisted arithmetic expression string, exactly.

    Only numeric literals, ``+ - * / ** %``, unary ``+/-``, and a small set of
    whitelisted functions (abs/min/max/sum) are permitted. Names, attribute
    access, comprehensions, and everything else are rejected. This never touches
    the built-in ``eval``.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:  # pragma: no cover - defensive
        raise ValueError(f"Invalid expression syntax: {expression!r}") from exc
    return _eval_node(tree)


# ── Public calculator API ────────────────────────────────────────────────────


def calculate(
    expression: str,
    *,
    provenance: list[CellProvenance] | None = None,
    unit: str | None = None,
    scale: Scale | None = None,
) -> CalcResult:
    """Evaluate an arithmetic ``expression`` deterministically and exactly.

    This is the general entry point; the named helpers below cover the common
    financial operations and should be preferred where they apply.
    """
    try:
        value = _safe_eval(expression)
    except DecimalException as exc:
        # Catch the FULL Decimal exception hierarchy — DivisionByZero,
        # InvalidOperation, AND Overflow (e.g. ``9**9**9``) — so no arithmetic
        # error escapes the guard contract as a bare decimal exception.
        flag = NumericFlag(
            kind=FlagKind.division_by_zero,
            message=f"Arithmetic error evaluating {expression!r}: {exc}",
            provenance=provenance or [],
        )
        raise NumericGuardError(flag) from exc
    logger.debug("calculate", expression=expression, value=str(value))
    return CalcResult(
        operation=Operation.expression,
        value=value,
        expression=expression,
        unit=unit,
        scale=scale,
        provenance=provenance or [],
    )


def total(
    values: list[Number],
    *,
    provenance: list[CellProvenance] | None = None,
    unit: str | None = None,
    scale: Scale | None = None,
) -> CalcResult:
    """Sum ``values`` exactly (e.g. line items → subtotal/total)."""
    operands = [_to_decimal(v) for v in values]
    result = sum(operands, Decimal(0))
    return CalcResult(
        operation=Operation.sum,
        value=result,
        operands=operands,
        unit=unit,
        scale=scale,
        provenance=provenance or [],
    )


def difference(
    minuend: Number,
    subtrahend: Number,
    *,
    provenance: list[CellProvenance] | None = None,
    unit: str | None = None,
    scale: Scale | None = None,
) -> CalcResult:
    """Return ``minuend - subtrahend`` exactly."""
    a, b = _to_decimal(minuend), _to_decimal(subtrahend)
    return CalcResult(
        operation=Operation.difference,
        value=a - b,
        operands=[a, b],
        unit=unit,
        scale=scale,
        provenance=provenance or [],
    )


def ratio(
    numerator: Number,
    denominator: Number,
    *,
    provenance: list[CellProvenance] | None = None,
    unit: str | None = None,
) -> CalcResult:
    """Return ``numerator / denominator`` exactly.

    Flags (raises) on division by zero rather than emitting an invalid figure.
    """
    a, b = _to_decimal(numerator), _to_decimal(denominator)
    if b == 0:
        flag = NumericFlag(
            kind=FlagKind.division_by_zero,
            message="Ratio denominator is zero; refusing to divide.",
            provenance=provenance or [],
        )
        raise NumericGuardError(flag)
    return CalcResult(
        operation=Operation.ratio,
        value=a / b,
        operands=[a, b],
        unit=unit,
        provenance=provenance or [],
    )


def percentage_of(
    part: Number,
    whole: Number,
    *,
    provenance: list[CellProvenance] | None = None,
) -> CalcResult:
    """Return ``part`` as a percentage of ``whole`` (``part / whole * 100``)."""
    a, b = _to_decimal(part), _to_decimal(whole)
    if b == 0:
        flag = NumericFlag(
            kind=FlagKind.division_by_zero,
            message="Percentage base (whole) is zero; refusing to divide.",
            provenance=provenance or [],
        )
        raise NumericGuardError(flag)
    return CalcResult(
        operation=Operation.percentage_of,
        value=a / b * Decimal(100),
        operands=[a, b],
        unit="%",
        provenance=provenance or [],
    )


def growth_rate(
    current: Number,
    previous: Number,
    *,
    provenance: list[CellProvenance] | None = None,
) -> CalcResult:
    """Year-over-year growth rate as a percentage: ``(cur - prev) / |prev| * 100``.

    Uses the absolute value of the base so a move from a negative to a less
    negative figure reads as growth. Flags on a zero base.
    """
    cur, prev = _to_decimal(current), _to_decimal(previous)
    if prev == 0:
        flag = NumericFlag(
            kind=FlagKind.division_by_zero,
            message="Growth-rate base (previous period) is zero; refusing to divide.",
            provenance=provenance or [],
        )
        raise NumericGuardError(flag)
    value = (cur - prev) / abs(prev) * Decimal(100)
    return CalcResult(
        operation=Operation.growth_rate,
        value=value,
        operands=[cur, prev],
        unit="%",
        provenance=provenance or [],
    )


def reconcile_total(
    components: list[Number],
    stated_total: Number,
    *,
    tolerance: Decimal | float | int = Decimal("0.01"),
    provenance: list[CellProvenance] | None = None,
) -> CalcResult:
    """Cross-foot ``components`` against a ``stated_total``.

    Returns a :class:`CalcResult` whose value is the computed sum; if the sum
    deviates from ``stated_total`` beyond ``tolerance`` a ``reconciliation``
    flag is attached (non-silent) so callers cite source cells and flag rather
    than emit a possibly-wrong figure.
    """
    operands = [_to_decimal(v) for v in components]
    computed = sum(operands, Decimal(0))
    stated = _to_decimal(stated_total)
    tol = _to_decimal(tolerance)
    flags: list[NumericFlag] = []
    if abs(computed - stated) > tol:
        flags.append(
            NumericFlag(
                kind=FlagKind.reconciliation,
                message=(
                    f"Components sum to {computed} but stated total is {stated} "
                    f"(delta {computed - stated}, tolerance {tol})."
                ),
                provenance=provenance or [],
            )
        )
        logger.warning(
            "numeric_reconciliation_failed",
            computed=str(computed),
            stated=str(stated),
        )
    return CalcResult(
        operation=Operation.sum,
        value=computed,
        operands=operands,
        provenance=provenance or [],
        flags=flags,
    )


def total_normalized(
    values: list[tuple[Number, Scale]],
    *,
    target: Scale = Scale.unit,
    provenance: list[CellProvenance] | None = None,
) -> CalcResult:
    """Sum values expressed in possibly-different scales, safely.

    Each value carries its own scale. The scale guard runs first: unknown scales
    or a genuine mismatch that cannot be normalized are flagged (raised). When
    all scales are known, values are normalized to ``target`` before summing so
    the result is arithmetically sound.
    """
    scales: list[Scale | None] = [s for _, s in values]
    guard_known_scales(scales, provenance=provenance)  # reject only UNKNOWN scales
    operands = [normalize(v, s, target) for v, s in values]
    result = sum(operands, Decimal(0))
    return CalcResult(
        operation=Operation.sum,
        value=result,
        operands=operands,
        scale=target,
        provenance=provenance or [],
    )
