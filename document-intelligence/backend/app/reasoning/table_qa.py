"""Table-QA: resolve numeric questions against structured cells (Milestone 4.1).

Numeric questions resolve against the arithmetic-checked :class:`ParsedTable`
objects produced by parsing — NEVER against prose or the model's memory. The
resolver locates the right cell(s) by header/row-label matching, reads the
already-parsed ``numeric_value`` (it never re-parses numbers out of text), and
feeds those exact values into :mod:`app.reasoning.numeric`.

Every answer carries the resolved cells' provenance (table_id, page, row/col,
bbox, section) so any figure is traceable, and every cross-value computation
passes through the unit/period/scale guards.
"""

from __future__ import annotations

import re
from decimal import Decimal

from app.core.logging import get_logger
from app.models.document import ParsedTable, TableCell
from app.models.numeric import (
    CalcResult,
    CellProvenance,
    FlagKind,
    NumericFlag,
    NumericGuardError,
    Scale,
    TableAnswer,
)
from app.reasoning import numeric
from app.reasoning.units import (
    guard_same_period,
    guard_same_scale,
    is_inr_currency,
    parse_fiscal_period,
    parse_scale,
)

logger = get_logger(__name__)


def _normalize_label(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation for tolerant matching."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _cell_provenance(table: ParsedTable, cell: TableCell) -> CellProvenance:
    """Build resolvable provenance for a single resolved cell."""
    return CellProvenance(
        table_id=table.table_id,
        page=table.page,
        row=cell.row,
        col=cell.col,
        section=table.section,
        bbox=table.bbox,
        raw_text=cell.text,
    )


def find_column(table: ParsedTable, label: str) -> int | None:
    """Resolve a column index by (fuzzy) header-label match.

    Prefers exact normalized equality, then substring containment. Returns the
    matched column index, or ``None`` if no header matches.
    """
    target = _normalize_label(label)
    header_cells = [c for c in table.cells if c.is_header]
    # Exact normalized match first.
    for cell in header_cells:
        if _normalize_label(cell.text) == target:
            return cell.col
    for i, header in enumerate(table.headers):
        if _normalize_label(header) == target:
            return i
    # Fall back to containment (either direction).
    for cell in header_cells:
        norm = _normalize_label(cell.text)
        if target and (target in norm or norm in target):
            return cell.col
    for i, header in enumerate(table.headers):
        norm = _normalize_label(header)
        if target and (target in norm or norm in target):
            return i
    return None


def find_row(table: ParsedTable, label: str, *, label_col: int = 0) -> int | None:
    """Resolve a row index by (fuzzy) row-label match in ``label_col``.

    Prefers exact normalized equality, then substring containment.
    """
    target = _normalize_label(label)
    label_cells = [c for c in table.cells if c.col == label_col and not c.is_header]
    for cell in label_cells:
        if _normalize_label(cell.text) == target:
            return cell.row
    for cell in label_cells:
        norm = _normalize_label(cell.text)
        if target and (target in norm or norm in target):
            return cell.row
    return None


def resolve_cell(
    table: ParsedTable,
    *,
    row_label: str,
    col_label: str,
    label_col: int = 0,
) -> tuple[TableCell, CellProvenance]:
    """Locate a single numeric cell by row + column label.

    Raises :class:`NumericGuardError` with a ``cell_not_found`` flag if the
    row/column cannot be resolved, or a ``non_numeric_cell`` flag if the located
    cell has no parsed ``numeric_value`` (we never parse numbers from prose).
    """
    col = find_column(table, col_label)
    row = find_row(table, row_label, label_col=label_col)
    if col is None or row is None:
        raise NumericGuardError(
            NumericFlag(
                kind=FlagKind.cell_not_found,
                message=(
                    f"Could not resolve cell for row={row_label!r}, col={col_label!r} "
                    f"in table {table.table_id}."
                ),
            )
        )
    cell = table.get_cell(row, col)
    if cell is None:
        raise NumericGuardError(
            NumericFlag(
                kind=FlagKind.cell_not_found,
                message=(f"No cell at (row={row}, col={col}) in table {table.table_id}."),
            )
        )
    prov = _cell_provenance(table, cell)
    if cell.numeric_value is None:
        raise NumericGuardError(
            NumericFlag(
                kind=FlagKind.non_numeric_cell,
                message=(
                    f"Cell (row={row}, col={col}) in table {table.table_id} has no parsed "
                    f"numeric_value (text={cell.text!r}); refusing to infer a number from prose."
                ),
                provenance=[prov],
            )
        )
    return cell, prov


def column_scale(table: ParsedTable, col: int) -> Scale | None:
    """Best-effort scale for a column, from its header then the caption."""
    header_cell = next((c for c in table.cells if c.is_header and c.col == col), None)
    candidates: list[str | None] = [
        header_cell.text if header_cell else None,
        table.headers[col] if col < len(table.headers) else None,
        table.caption,
    ]
    for text in candidates:
        scale = parse_scale(text)
        if scale is not None:
            return scale
    return None


def column_period(table: ParsedTable, col: int) -> str | None:
    """Best-effort fiscal period for a column, from its header then the caption."""
    header_cell = next((c for c in table.cells if c.is_header and c.col == col), None)
    for text in (header_cell.text if header_cell else None, table.caption):
        period = parse_fiscal_period(text)
        if period is not None:
            return period
    return None


def column_unit(table: ParsedTable, col: int) -> str | None:
    """The unit label for a column's values, or ``None``.

    Only returns ``"INR"`` when a currency marker (₹ / INR / Rs / rupees) is
    actually present in the column header or caption — a bare magnitude scale
    (e.g. 'lakh') is NOT assumed to be currency, so non-currency columns are not
    mislabelled INR.
    """
    header_cell = next((c for c in table.cells if c.is_header and c.col == col), None)
    candidates: list[str | None] = [
        header_cell.text if header_cell else None,
        table.headers[col] if col < len(table.headers) else None,
        table.caption,
    ]
    if any(is_inr_currency(text) for text in candidates):
        return "INR"
    return None


def _row_label_period(table: ParsedTable, row: int, label_col: int = 0) -> str | None:
    """Best-effort fiscal period from a row's own label cell (e.g. a 'FY22' row)."""
    label_cell = table.get_cell(row, label_col)
    return parse_fiscal_period(label_cell.text) if label_cell else None


def cell_period(table: ParsedTable, prov: CellProvenance, *, label_col: int = 0) -> str | None:
    """Resolve the fiscal period a resolved cell belongs to.

    A period can be encoded in the column header (the common case) or in the row
    label itself (e.g. summing a 'FY22' row with a 'FY23' row — a classic
    mixed-period error). Prefer the column header, then fall back to the row label.
    """
    return column_period(table, prov.col) or _row_label_period(table, prov.row, label_col)


def lookup_value(
    table: ParsedTable,
    *,
    question: str,
    row_label: str,
    col_label: str,
    label_col: int = 0,
) -> TableAnswer:
    """Answer a direct lookup ("what is X for period Y") from structured cells."""
    try:
        cell, prov = resolve_cell(
            table, row_label=row_label, col_label=col_label, label_col=label_col
        )
    except NumericGuardError as exc:
        return TableAnswer(question=question, flags=[exc.flag], abstained=True)
    col = prov.col
    return TableAnswer(
        question=question,
        value=Decimal(str(cell.numeric_value)),
        scale=column_scale(table, col),
        unit=column_unit(table, col),
        provenance=[prov],
    )


def growth_between(
    table: ParsedTable,
    *,
    question: str,
    row_label: str,
    current_col_label: str,
    previous_col_label: str,
    label_col: int = 0,
) -> TableAnswer:
    """Compute a YoY growth rate between two period columns for one row.

    Resolves both cells from structured values, runs the scale guard (mismatched
    or unknown column scales are flagged and the answer abstains), then computes
    the growth rate via :func:`app.reasoning.numeric.growth_rate`.
    """
    try:
        cur_cell, cur_prov = resolve_cell(
            table, row_label=row_label, col_label=current_col_label, label_col=label_col
        )
        prev_cell, prev_prov = resolve_cell(
            table, row_label=row_label, col_label=previous_col_label, label_col=label_col
        )
    except NumericGuardError as exc:
        return TableAnswer(question=question, flags=[exc.flag], abstained=True)

    provenance = [cur_prov, prev_prov]
    cur_scale = column_scale(table, cur_prov.col)
    prev_scale = column_scale(table, prev_prov.col)

    try:
        # Growth is scale-invariant only if both columns share a scale; a
        # mismatch (e.g. crore vs lakh) would silently distort the rate.
        guard_same_scale([cur_scale, prev_scale], provenance=provenance)
    except NumericGuardError as exc:
        return TableAnswer(
            question=question, flags=[exc.flag], abstained=True, provenance=provenance
        )

    # A growth rate is only meaningful between two DISTINCT, known fiscal periods.
    # Comparing a period to itself (or to an unknown period) is a category error —
    # flag rather than emit a spurious "growth".
    cur_period = column_period(table, cur_prov.col)
    prev_period = column_period(table, prev_prov.col)
    if cur_period is None or prev_period is None or cur_period == prev_period:
        return TableAnswer(
            question=question,
            flags=[
                NumericFlag(
                    kind=FlagKind.period_mismatch,
                    message=(
                        "Growth requires two distinct known fiscal periods; got "
                        f"current={cur_period!r}, previous={prev_period!r}."
                    ),
                    provenance=provenance,
                )
            ],
            abstained=True,
            provenance=provenance,
        )

    try:
        calc: CalcResult = numeric.growth_rate(
            cur_cell.numeric_value,  # type: ignore[arg-type]  # guaranteed non-None by resolve_cell
            prev_cell.numeric_value,  # type: ignore[arg-type]
            provenance=provenance,
        )
    except NumericGuardError as exc:
        return TableAnswer(
            question=question, flags=[exc.flag], abstained=True, provenance=provenance
        )

    return TableAnswer(
        question=question,
        value=calc.value,
        unit="%",
        calc=calc,
        provenance=provenance,
    )


def sum_rows(
    table: ParsedTable,
    *,
    question: str,
    row_labels: list[str],
    col_label: str,
    label_col: int = 0,
) -> TableAnswer:
    """Sum several rows within a single period column, with scale guarding.

    All summed cells must share one column (hence one scale/period); resolution
    failures and non-numeric cells are flagged and the answer abstains.
    """
    cells: list[TableCell] = []
    provenance: list[CellProvenance] = []
    for label in row_labels:
        try:
            cell, prov = resolve_cell(
                table, row_label=label, col_label=col_label, label_col=label_col
            )
        except NumericGuardError as exc:
            return TableAnswer(question=question, flags=[exc.flag], abstained=True)
        cells.append(cell)
        provenance.append(prov)

    # A sum must stay within a single fiscal period: summing a 'FY22' row with a
    # 'FY23' row (or any mixed-period set) conflates periods and is flagged.
    periods = [cell_period(table, p, label_col=label_col) for p in provenance]
    try:
        guard_same_period(periods, provenance=provenance)
    except NumericGuardError as exc:
        return TableAnswer(
            question=question, flags=[exc.flag], abstained=True, provenance=provenance
        )

    scale = column_scale(table, provenance[0].col)
    calc = numeric.total(
        [Decimal(str(c.numeric_value)) for c in cells],
        provenance=provenance,
        scale=scale,
    )
    return TableAnswer(
        question=question,
        value=calc.value,
        scale=scale,
        unit=column_unit(table, provenance[0].col),
        calc=calc,
        provenance=provenance,
    )
