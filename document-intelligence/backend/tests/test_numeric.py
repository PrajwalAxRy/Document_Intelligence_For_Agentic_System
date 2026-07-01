"""Tests for Milestone 4.1 — the numeric-fidelity layer.

Run with ``pytest -k numeric``. These are hermetic: no API keys, no infra.

Coverage:
- calculator correctness incl. Decimal exactness and the safe evaluator's
  refusal of non-whitelisted expressions;
- every named helper (total/difference/ratio/percentage_of/growth_rate);
- unit-scale normalization and the reconciliation guard;
- the fiscal-period guard;
- a deliberately-broken unit-mismatch fixture that MUST be flagged;
- table-QA against a hand-built ParsedTable (revenue FY22/FY23 in ₹ crore):
  resolved value + provenance + computed growth rate.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
from app.models.document import ParsedTable, TableCell
from app.models.numeric import FlagKind, NumericGuardError, Scale
from app.reasoning import numeric, table_qa
from app.reasoning.units import (
    guard_same_period,
    guard_same_scale,
    normalize,
    parse_fiscal_period,
    parse_scale,
    to_common_scale,
)

# ── Calculator: exactness and the safe evaluator ─────────────────────────────


def test_numeric_decimal_exactness() -> None:
    # The canonical float trap: 0.1 + 0.2 != 0.3 in binary floats.
    result = numeric.calculate("0.1 + 0.2")
    assert result.value == Decimal("0.3")
    assert float(result.value) == 0.3


def test_numeric_calculate_expression_and_provenance() -> None:
    result = numeric.calculate("(1000 - 250) * 2")
    assert result.value == Decimal("1500")
    assert result.expression == "(1000 - 250) * 2"


def test_numeric_safe_eval_rejects_names() -> None:
    with pytest.raises(ValueError):
        numeric.calculate("__import__('os')")


def test_numeric_safe_eval_rejects_attribute_access() -> None:
    with pytest.raises(ValueError):
        numeric.calculate("(1).__class__")


def test_numeric_safe_eval_whitelisted_functions() -> None:
    assert numeric.calculate("max(3, 7, 5)").value == Decimal("7")
    assert numeric.calculate("abs(-4)").value == Decimal("4")


def test_numeric_calculate_division_by_zero_flags() -> None:
    with pytest.raises(NumericGuardError) as exc:
        numeric.calculate("5 / 0")
    assert exc.value.flag.kind == FlagKind.division_by_zero


# ── Named helpers ────────────────────────────────────────────────────────────


def test_numeric_total() -> None:
    result = numeric.total([Decimal("10.05"), Decimal("20.10"), Decimal("0.85")])
    assert result.value == Decimal("31.00")
    assert result.operands == [Decimal("10.05"), Decimal("20.10"), Decimal("0.85")]


def test_numeric_difference() -> None:
    assert numeric.difference(1000, 750).value == Decimal("250")


def test_numeric_ratio() -> None:
    assert numeric.ratio(3, 4).value == Decimal("0.75")


def test_numeric_ratio_zero_denominator_flags() -> None:
    with pytest.raises(NumericGuardError) as exc:
        numeric.ratio(5, 0)
    assert exc.value.flag.kind == FlagKind.division_by_zero


def test_numeric_percentage_of() -> None:
    result = numeric.percentage_of(25, 200)
    assert result.value == Decimal("12.5")
    assert result.unit == "%"


def test_numeric_growth_rate() -> None:
    # 1200 → 1500 is +25%.
    result = numeric.growth_rate(1500, 1200)
    assert result.value == Decimal("25")
    assert result.unit == "%"


def test_numeric_growth_rate_zero_base_flags() -> None:
    with pytest.raises(NumericGuardError) as exc:
        numeric.growth_rate(100, 0)
    assert exc.value.flag.kind == FlagKind.division_by_zero


# ── Unit / scale normalization ───────────────────────────────────────────────


def test_numeric_parse_scale() -> None:
    assert parse_scale("Revenue (₹ crore)") == Scale.crore
    assert parse_scale("Amounts in ₹ lakhs") == Scale.lakh
    assert parse_scale("Figures in ₹ mn") == Scale.million
    assert parse_scale("in ₹ billion") == Scale.billion
    assert parse_scale("Revenue") is None


def test_numeric_scale_alias_specificity() -> None:
    # "mn" must map to million, not be shadowed by a generic token.
    assert parse_scale("₹ 500 mn") == Scale.million
    assert parse_scale("₹ 12 cr") == Scale.crore


def test_numeric_normalize_crore_to_lakh() -> None:
    # 1 crore = 100 lakh.
    assert normalize(1, Scale.crore, Scale.lakh) == Decimal("100")


def test_numeric_to_common_scale() -> None:
    values = [(Decimal("2"), Scale.crore), (Decimal("50"), Scale.lakh)]
    normalized = to_common_scale(values, Scale.lakh)
    assert normalized == [Decimal("200"), Decimal("50")]
    assert sum(normalized) == Decimal("250")  # 2.5 crore in lakh


def test_numeric_total_normalized_mixed_scales() -> None:
    # 2 crore + 100 lakh = 3 crore, expressed in crore.
    result = numeric.total_normalized(
        [(Decimal("2"), Scale.crore), (Decimal("100"), Scale.lakh)],
        target=Scale.crore,
    )
    assert result.value == Decimal("3")


# ── Guards: the safety-critical, non-silent behavior ─────────────────────────


def test_numeric_guard_same_scale_passes_when_equal() -> None:
    guard_same_scale([Scale.crore, Scale.crore])  # must not raise


def test_numeric_guard_unit_mismatch_is_flagged() -> None:
    # Deliberately-broken fixture: crore vs lakh combined directly.
    with pytest.raises(NumericGuardError) as exc:
        guard_same_scale([Scale.crore, Scale.lakh])
    assert exc.value.flag.kind == FlagKind.unit_mismatch


def test_numeric_guard_unknown_unit_is_flagged() -> None:
    with pytest.raises(NumericGuardError) as exc:
        guard_same_scale([Scale.crore, None])
    assert exc.value.flag.kind == FlagKind.unknown_unit


def test_numeric_total_normalized_refuses_unknown_scale() -> None:
    with pytest.raises(NumericGuardError):
        numeric.total_normalized([(Decimal("2"), Scale.crore)] + [(Decimal("1"), None)])  # type: ignore[list-item]


def test_numeric_parse_fiscal_period() -> None:
    assert parse_fiscal_period("FY22") == "FY2022"
    assert parse_fiscal_period("FY2023") == "FY2023"
    assert parse_fiscal_period("F.Y. 2021-22") == "FY2022"
    assert parse_fiscal_period("Revenue") is None


def test_numeric_period_guard_flags_mismatch() -> None:
    with pytest.raises(NumericGuardError) as exc:
        guard_same_period(["FY2022", "FY2023"])
    assert exc.value.flag.kind == FlagKind.period_mismatch


def test_numeric_period_guard_allows_same_period() -> None:
    guard_same_period(["FY2023", "FY2023", None])  # must not raise


# ── Reconciliation ───────────────────────────────────────────────────────────


def test_numeric_reconcile_total_passes() -> None:
    result = numeric.reconcile_total([100, 200, 300], 600)
    assert not result.is_flagged
    assert result.value == Decimal("600")


def test_numeric_reconcile_total_flags_mismatch() -> None:
    result = numeric.reconcile_total([100, 200, 300], 610)
    assert result.is_flagged
    assert result.flags[0].kind == FlagKind.reconciliation


# ── Table-QA against a hand-built ParsedTable ────────────────────────────────


def _revenue_table() -> ParsedTable:
    """Revenue by fiscal year, ₹ crore. Row 0 headers; row 1 = Revenue."""
    return ParsedTable(
        table_id="T-REV-1",
        page=112,
        section="Financial Information",
        bbox=[50.0, 100.0, 500.0, 260.0],
        caption="Statement of Profit and Loss (₹ crore)",
        headers=["Particulars", "FY22", "FY23"],
        rows=3,
        cols=3,
        cells=[
            TableCell(row=0, col=0, text="Particulars", is_header=True),
            TableCell(row=0, col=1, text="FY22 (₹ crore)", is_header=True),
            TableCell(row=0, col=2, text="FY23 (₹ crore)", is_header=True),
            TableCell(row=1, col=0, text="Revenue from operations"),
            TableCell(row=1, col=1, text="1,200.00", numeric_value=1200.0),
            TableCell(row=1, col=2, text="1,500.00", numeric_value=1500.0),
            TableCell(row=2, col=0, text="Other income"),
            TableCell(row=2, col=1, text="50.00", numeric_value=50.0),
            TableCell(row=2, col=2, text="80.00", numeric_value=80.0),
        ],
    )


def test_numeric_table_qa_lookup_with_provenance() -> None:
    table = _revenue_table()
    answer = table_qa.lookup_value(
        table,
        question="What was revenue from operations in FY23?",
        row_label="Revenue from operations",
        col_label="FY23",
    )
    assert answer.value == Decimal("1500.0")
    assert answer.scale == Scale.crore
    assert not answer.is_flagged
    prov = answer.provenance[0]
    assert prov.table_id == "T-REV-1"
    assert prov.page == 112
    assert (prov.row, prov.col) == (1, 2)
    assert prov.bbox == [50.0, 100.0, 500.0, 260.0]
    assert prov.section == "Financial Information"


def test_numeric_table_qa_growth_rate() -> None:
    table = _revenue_table()
    answer = table_qa.growth_between(
        table,
        question="What was revenue growth from FY22 to FY23?",
        row_label="Revenue from operations",
        current_col_label="FY23",
        previous_col_label="FY22",
    )
    # (1500 - 1200) / 1200 * 100 = 25%.
    assert answer.value == Decimal("25")
    assert answer.unit == "%"
    assert answer.calc is not None
    assert len(answer.provenance) == 2
    assert {p.col for p in answer.provenance} == {1, 2}


def test_numeric_table_qa_sum_rows() -> None:
    table = _revenue_table()
    answer = table_qa.sum_rows(
        table,
        question="Total FY23 income (revenue + other income)?",
        row_labels=["Revenue from operations", "Other income"],
        col_label="FY23",
    )
    assert answer.value == Decimal("1580.0")
    assert answer.scale == Scale.crore
    assert len(answer.provenance) == 2


def test_numeric_table_qa_non_numeric_cell_flagged() -> None:
    table = _revenue_table()
    # The label cell has no numeric_value; asking for it must flag, not guess.
    answer = table_qa.lookup_value(
        table,
        question="broken lookup",
        row_label="Revenue from operations",
        col_label="Particulars",
    )
    assert answer.abstained
    assert answer.flags[0].kind == FlagKind.non_numeric_cell


def test_numeric_table_qa_missing_cell_flagged() -> None:
    table = _revenue_table()
    answer = table_qa.lookup_value(
        table,
        question="unknown row",
        row_label="EBITDA",
        col_label="FY23",
    )
    assert answer.abstained
    assert answer.flags[0].kind == FlagKind.cell_not_found


def test_numeric_table_qa_unit_mismatch_across_columns_is_flagged() -> None:
    """Safety-critical: mismatched column scales must be FLAGGED, not answered.

    FY22 column is in ₹ lakh, FY23 in ₹ crore. A naive growth rate would be off
    by 100x. The scale guard must bite and the answer must abstain.
    """
    table = _revenue_table()
    # Corrupt the FY22 header to declare a different scale (lakh vs crore).
    for cell in table.cells:
        if cell.row == 0 and cell.col == 1:
            cell.text = "FY22 (₹ lakh)"
    answer = table_qa.growth_between(
        table,
        question="FY22→FY23 growth with mismatched units",
        row_label="Revenue from operations",
        current_col_label="FY23",
        previous_col_label="FY22",
    )
    assert answer.abstained
    assert answer.value is None
    assert answer.flags[0].kind == FlagKind.unit_mismatch
