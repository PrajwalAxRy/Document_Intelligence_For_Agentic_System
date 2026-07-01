"""Pydantic models for the numeric-fidelity layer (Milestone 4.1).

These are the structured result/answer/flag types returned by the calculator
(``app.reasoning.numeric``), the table-QA resolver (``app.reasoning.table_qa``),
and the unit/period/scale guards (``app.reasoning.units``).

Every numeric answer that originates from a table carries resolvable provenance
(``table_id`` / ``page`` / ``row`` / ``col`` / ``bbox`` / ``section``) so a
reviewer can trace any figure back to the exact source cell.
"""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, Field


class Scale(StrEnum):
    """Indian financial magnitude scales plus the canonical base unit."""

    unit = "unit"
    thousand = "thousand"
    lakh = "lakh"
    million = "million"
    crore = "crore"
    billion = "billion"


class Operation(StrEnum):
    """The whitelisted arithmetic operations the calculator can perform."""

    expression = "expression"
    sum = "sum"
    difference = "difference"
    ratio = "ratio"
    percentage_of = "percentage_of"
    growth_rate = "growth_rate"


class FlagKind(StrEnum):
    """Categories of non-silent numeric guard failures."""

    unit_mismatch = "unit_mismatch"
    unknown_unit = "unknown_unit"
    period_mismatch = "period_mismatch"
    reconciliation = "reconciliation"
    division_by_zero = "division_by_zero"
    cell_not_found = "cell_not_found"
    non_numeric_cell = "non_numeric_cell"


class CellProvenance(BaseModel):
    """Resolvable pointer to a single source cell used in a computation."""

    table_id: str
    page: int
    row: int
    col: int
    section: str | None = None
    bbox: list[float] | None = None
    label: str | None = None
    raw_text: str | None = None


class NumericFlag(BaseModel):
    """A non-silent guard failure.

    A flag is a first-class, testable signal that an answer must NOT be emitted
    (or must be emitted only with an explicit warning). Guards never silently
    coerce mismatched units/periods into a number.
    """

    kind: FlagKind
    message: str
    provenance: list[CellProvenance] = Field(default_factory=list)


class NumericGuardError(ValueError):
    """Raised when a unit/period/reconciliation guard bites.

    Carries the structured :class:`NumericFlag` so callers can surface it.
    """

    def __init__(self, flag: NumericFlag) -> None:
        self.flag = flag
        super().__init__(f"[{flag.kind}] {flag.message}")


class CalcResult(BaseModel):
    """Structured, auditable output of every :func:`calculate` invocation.

    ``value`` is a :class:`~decimal.Decimal` for exact money math; ``operands``
    preserve the exact inputs used so the computation is fully reproducible.
    """

    model_config = {"arbitrary_types_allowed": True}

    operation: Operation
    value: Decimal
    operands: list[Decimal] = Field(default_factory=list)
    expression: str | None = None
    unit: str | None = None
    scale: Scale | None = None
    provenance: list[CellProvenance] = Field(default_factory=list)
    flags: list[NumericFlag] = Field(default_factory=list)

    @property
    def is_flagged(self) -> bool:
        return bool(self.flags)


class TableAnswer(BaseModel):
    """Answer to a numeric question resolved against structured table cells."""

    question: str
    value: Decimal | None = None
    unit: str | None = None
    scale: Scale | None = None
    calc: CalcResult | None = None
    provenance: list[CellProvenance] = Field(default_factory=list)
    flags: list[NumericFlag] = Field(default_factory=list)
    abstained: bool = False

    model_config = {"arbitrary_types_allowed": True}

    @property
    def is_flagged(self) -> bool:
        return bool(self.flags)
