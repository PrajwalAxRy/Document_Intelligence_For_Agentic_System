"""Parse QA gate — automated post-parse validation (Milestone 1.4).

MANDATORY, non-negotiable stage (CLAUDE.md / Draft2 Stage 1): a parse must clear
this gate before ANY of it is indexed. A wrong number sourced from a mis-parsed
cell is worse than "I don't know", so the gate blocks bad parses from poisoning
every downstream stage.

The gate performs three families of checks, per Milestone 1.4:

1. **Table arithmetic reconciliation** — where a table exposes a total / subtotal
   row or column, verify the components sum to the stated total; where a table has
   a "% of total" column, verify the entries sum to ~100%. All arithmetic goes
   through the numeric-fidelity layer (:mod:`app.reasoning.numeric`, Decimal) —
   NEVER free-hand here.
2. **Coverage** — page count > 0, no empty / garbled pages, monotonic reading
   order per page.
3. **Confidence-floor enforcement** — blocks/pages below a configurable OCR
   confidence floor are queued for review.

The output is a persist-ready :class:`~app.models.parse_qa.ParseQAReport`: an
overall pass/fail, per-page ``needs_review`` flags, per-table reconciliation
results, and a flat list of issues each carrying resolvable provenance.

Design notes
------------
- A hard arithmetic contradiction (components do not sum to the stated total) or
  zero coverage is an ``error`` and FAILS the gate. Low confidence, empty pages,
  and non-monotonic reading order are ``warning``\\s: they flag the page for review
  but do not, by themselves, fail the gate. The ingest policy
  (``parse_qa_block_on_fail``) decides what a failed gate does with the version.
- The offline HTML parser emits ``total_pages=1``; the coverage checks are written
  to treat a single genuine content page as clean (no spurious failure).
- The primary-vs-fallback parser diff (a Milestone 1.4 task item) needs two live
  parsers and is deferred with the live-OCR bake-off (blocked on API keys); it is
  not part of the offline gate.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal

from app.core.logging import get_logger
from app.models.document import ParsedDocument, ParsedPage, ParsedTable
from app.models.parse_qa import (
    PageQA,
    ParseQAReport,
    QAIssue,
    QAIssueKind,
    QASeverity,
    TableReconciliation,
)
from app.reasoning.numeric import reconcile_total

log = get_logger(__name__)

# Default tolerances / thresholds. The confidence floor is overridable per call
# (wired from ``Settings.parse_qa_confidence_floor``); the arithmetic tolerances
# are deliberately generous enough to absorb rounding in reported tables but tight
# enough to catch a genuinely wrong subtotal.
DEFAULT_CONFIDENCE_FLOOR = 0.5
# Absolute tolerance for total/subtotal cross-footing (Decimal, in cell units).
_TOTAL_ABS_TOLERANCE = Decimal("0.5")
# Percent-of-total columns must sum to 100 within this band (percentage points).
_PERCENT_TOLERANCE = Decimal("1.0")

# Row/column labels that denote an aggregate the components should sum to.
_TOTAL_LABEL_RE = re.compile(r"\b(?:grand\s+)?(?:sub)?total\b", re.I)
# Header markers for a percent-of-total / SHARE column — the only kind whose data
# entries are expected to sum to ~100%. A share is signalled by explicit
# share/proportion/holding/stake wording, or by an "% of ..." / "... % of total"
# construction. A BARE "%" (or "percentage") does NOT qualify: "Growth %",
# "YoY %", "Margin %", "Change %" are per-row rates that must NOT be cross-footed
# against 100 — treating them as shares wrongly BLOCKS a clean financials table.
_PERCENT_SHARE_RE = re.compile(
    r"""
      \bshare\b
    | \bproportion\b
    | \bholding\b
    | \bstake\b
    | %\s*of\b            # "% of total", "% of shareholding"
    | \bpercent(?:age)?\s+of\b
    | \bof\s+total\b
    """,
    re.I | re.X,
)
# Headers that look percent-ish but are per-row rates, never shares of a total.
_PERCENT_RATE_RE = re.compile(
    r"\b(?:growth|yoy|y-o-y|margin|change|cagr|increase|decrease|rate)\b", re.I
)

# A page is "garbled" if its extracted text is overwhelmingly non-alphanumeric
# (mojibake / OCR noise) despite being non-trivially long.
_GARBLE_MIN_LEN = 40
_GARBLE_ALNUM_RATIO = 0.35


# ── Public API ────────────────────────────────────────────────────────────────


def run_parse_qa(
    doc: ParsedDocument,
    *,
    confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR,
) -> ParseQAReport:
    """Validate a parsed document and return a persist-ready QA report.

    Args:
        doc: The parser output to validate.
        confidence_floor: Blocks/pages with ``confidence`` below this are flagged
            for review (from ``Settings.parse_qa_confidence_floor``).

    Returns:
        A :class:`ParseQAReport`. ``passed`` is ``True`` iff no ``error``-severity
        issue was found; per-page ``needs_review`` captures warnings too.
    """
    all_issues: list[QAIssue] = []
    table_results: list[TableReconciliation] = []

    # Aggregate issues per page so each page gets one PageQA verdict.
    issues_by_page: dict[int, list[QAIssue]] = {}

    def record(issue: QAIssue) -> None:
        all_issues.append(issue)
        issues_by_page.setdefault(issue.page, []).append(issue)

    # 1) Coverage: document-level page count.
    if doc.total_pages <= 0 or not doc.pages:
        record(
            QAIssue(
                kind=QAIssueKind.zero_pages,
                severity=QASeverity.error,
                message=(
                    f"Parse reports {doc.total_pages} page(s) and "
                    f"{len(doc.pages)} page object(s); nothing to index."
                ),
                page=0,
            )
        )

    for page in doc.pages:
        # 2) Per-page coverage (empty / garbled / reading order).
        for issue in _coverage_issues(page):
            record(issue)
        # 3) Confidence-floor enforcement.
        for issue in _confidence_issues(page, confidence_floor):
            record(issue)
        # 1) Table arithmetic reconciliation.
        for table in page.tables:
            result = _reconcile_table(table)
            table_results.append(result)
            for issue in result.issues:
                record(issue)

    pages_qa = _build_page_verdicts(doc.pages, issues_by_page)
    passed = not any(i.severity is QASeverity.error for i in all_issues)

    report = ParseQAReport(
        doc_id=doc.doc_id,
        doc_version=doc.doc_version,
        parser=doc.parser,
        passed=passed,
        total_pages=doc.total_pages,
        pages=pages_qa,
        tables=table_results,
        issues=all_issues,
    )
    log.info(
        "parse_qa_done",
        doc_version=doc.doc_version,
        passed=passed,
        issues=len(all_issues),
        errors=len(report.error_issues),
        pages_needing_review=len(report.pages_needing_review),
    )
    return report


# ── Coverage checks ─────────────────────────────────────────────────────────────


def _coverage_issues(page: ParsedPage) -> list[QAIssue]:
    """Empty-page, garbled-page, and monotonic-reading-order checks for one page."""
    issues: list[QAIssue] = []
    pno = page.page_number

    # The parser itself may have flagged the page during extraction.
    if page.has_errors:
        note = "; ".join(page.error_notes) if page.error_notes else "parser flagged page errors"
        issues.append(
            QAIssue(
                kind=QAIssueKind.garbled_page,
                severity=QASeverity.warning,
                message=f"Parser reported errors on page {pno}: {note}.",
                page=pno,
            )
        )

    text = " ".join(b.text for b in page.blocks).strip()
    has_content = bool(text) or bool(page.tables)
    if not has_content:
        issues.append(
            QAIssue(
                kind=QAIssueKind.empty_page,
                severity=QASeverity.warning,
                message=f"Page {pno} has no extractable text or tables.",
                page=pno,
            )
        )
    elif text and _looks_garbled(text):
        issues.append(
            QAIssue(
                kind=QAIssueKind.garbled_page,
                severity=QASeverity.warning,
                message=(
                    f"Page {pno} text is predominantly non-alphanumeric "
                    "(possible OCR garble / mojibake)."
                ),
                page=pno,
            )
        )

    # Monotonic reading order: block reading_order values must be non-decreasing
    # in list order. A single duplicate/zero default is fine; an out-of-order jump
    # (later block with a smaller order than an earlier one) is the real signal.
    orders = [b.reading_order for b in page.blocks]
    if _has_reading_order_inversion(orders):
        issues.append(
            QAIssue(
                kind=QAIssueKind.reading_order,
                severity=QASeverity.warning,
                message=(
                    f"Page {pno} blocks are not in monotonic reading order "
                    f"(order sequence: {orders})."
                ),
                page=pno,
            )
        )
    return issues


def _looks_garbled(text: str) -> bool:
    """Heuristic: long text that is mostly non-alphanumeric is likely garble."""
    if len(text) < _GARBLE_MIN_LEN:
        return False
    alnum = sum(1 for ch in text if ch.isalnum() or ch.isspace())
    return (alnum / len(text)) < _GARBLE_ALNUM_RATIO


def _has_reading_order_inversion(orders: list[int]) -> bool:
    """True if a later block has a strictly smaller reading order than an earlier one."""
    running_max = None
    for value in orders:
        if running_max is not None and value < running_max:
            return True
        running_max = value if running_max is None else max(running_max, value)
    return False


# ── Confidence-floor enforcement ────────────────────────────────────────────────


def _confidence_issues(page: ParsedPage, floor: float) -> list[QAIssue]:
    """Flag blocks whose OCR/parse confidence is below the floor."""
    issues: list[QAIssue] = []
    for block in page.blocks:
        if block.confidence < floor:
            issues.append(
                QAIssue(
                    kind=QAIssueKind.low_confidence,
                    severity=QASeverity.warning,
                    message=(
                        f"Block {block.block_id} on page {page.page_number} has "
                        f"confidence {block.confidence:.2f} below floor {floor:.2f}."
                    ),
                    page=page.page_number,
                    block_id=block.block_id,
                    bbox=block.bbox,
                )
            )
    return issues


# ── Table arithmetic reconciliation ─────────────────────────────────────────────


def _reconcile_table(table: ParsedTable) -> TableReconciliation:
    """Reconcile total/subtotal rows & columns and %-columns for one table.

    All arithmetic is delegated to :func:`app.reasoning.numeric.reconcile_total`
    (Decimal cross-footing) — no free-hand arithmetic here.
    """
    issues: list[QAIssue] = []
    checked = False

    total_rows = _label_rows(table)
    total_cols = _label_cols(table)

    # Row totals: for each labelled total row, sum the component (non-total) rows
    # per numeric column and cross-foot against the total row's cell.
    for total_row in total_rows:
        for col in _numeric_cols(table):
            total_cell = table.get_cell(total_row, col)
            if total_cell is None or total_cell.numeric_value is None:
                continue
            components = [
                cell.numeric_value
                for cell in table.cells
                if cell.col == col
                and cell.row != total_row
                and cell.row not in total_rows
                and not cell.is_header
                and cell.numeric_value is not None
            ]
            if not components:
                continue
            checked = True
            issue = _cross_foot(
                table,
                components,
                stated=total_cell.numeric_value,
                where=f"total row {total_row}, column {col}",
            )
            if issue is not None:
                issues.append(issue)

    # Column totals: for each labelled total column, sum component columns per row
    # and cross-foot against the total column's cell. Labelled TOTAL rows are
    # excluded here: their (total-row, total-column) cell is already cross-footed by
    # the row-total loop above, so reconciling it again would emit a duplicate issue.
    for total_col in total_cols:
        for row in _data_rows(table):
            if row in total_rows:
                continue
            total_cell = table.get_cell(row, total_col)
            if total_cell is None or total_cell.numeric_value is None:
                continue
            components = [
                cell.numeric_value
                for cell in table.cells
                if cell.row == row
                and cell.col != total_col
                and cell.col not in total_cols
                and not cell.is_header
                and cell.numeric_value is not None
            ]
            if not components:
                continue
            checked = True
            issue = _cross_foot(
                table,
                components,
                stated=total_cell.numeric_value,
                where=f"row {row}, total column {total_col}",
            )
            if issue is not None:
                issues.append(issue)

    # Percent-of-total columns: the data-row entries should sum to ~100.
    for col in _percent_cols(table):
        values = [
            cell.numeric_value
            for cell in table.cells
            if cell.col == col
            and not cell.is_header
            and cell.row not in total_rows
            and cell.numeric_value is not None
        ]
        if len(values) < 2:
            continue
        checked = True
        issue = _check_percent_column(table, values, col)
        if issue is not None:
            issues.append(issue)

    passed = not any(i.severity is QASeverity.error for i in issues)
    return TableReconciliation(
        table_id=table.table_id,
        page=table.page,
        checked=checked,
        passed=passed,
        issues=issues,
    )


def _cross_foot(
    table: ParsedTable,
    components: Sequence[Decimal | float | int],
    *,
    stated: float,
    where: str,
) -> QAIssue | None:
    """Cross-foot ``components`` against ``stated`` via the numeric layer.

    Returns a reconciliation ``error`` issue when they disagree beyond tolerance,
    else ``None``.
    """
    result = reconcile_total(list(components), stated, tolerance=_TOTAL_ABS_TOLERANCE)
    if not result.flags:
        return None
    computed = result.value
    return QAIssue(
        kind=QAIssueKind.table_reconciliation,
        severity=QASeverity.error,
        message=(
            f"Table {table.table_id} does not cross-foot at {where}: components "
            f"sum to {computed} but the stated total is {Decimal(str(stated))} "
            f"(delta {computed - Decimal(str(stated))})."
        ),
        page=table.page,
        table_id=table.table_id,
        bbox=table.bbox,
    )


def _check_percent_column(
    table: ParsedTable, values: Sequence[Decimal | float | int], col: int
) -> QAIssue | None:
    """Verify a %-of-total column's data entries sum to ~100%."""
    result = reconcile_total(list(values), 100, tolerance=_PERCENT_TOLERANCE)
    if not result.flags:
        return None
    return QAIssue(
        kind=QAIssueKind.percent_column,
        severity=QASeverity.error,
        message=(
            f"Table {table.table_id} percent column {col} entries sum to "
            f"{result.value}%, not ~100% (tolerance {_PERCENT_TOLERANCE}pp)."
        ),
        page=table.page,
        table_id=table.table_id,
        bbox=table.bbox,
    )


# ── Table structure helpers ─────────────────────────────────────────────────────


def _label_rows(table: ParsedTable) -> set[int]:
    """Rows whose label cell (column 0) names a total / subtotal / grand total."""
    rows: set[int] = set()
    for cell in table.cells:
        if cell.col == 0 and not cell.is_header and _TOTAL_LABEL_RE.search(cell.text):
            rows.add(cell.row)
    return rows


def _label_cols(table: ParsedTable) -> set[int]:
    """Columns whose header names a total / subtotal (a total column)."""
    cols: set[int] = set()
    for cell in table.cells:
        if cell.is_header and _TOTAL_LABEL_RE.search(cell.text):
            cols.add(cell.col)
    for i, header in enumerate(table.headers):
        if _TOTAL_LABEL_RE.search(header):
            cols.add(i)
    return cols


def _is_share_header(text: str) -> bool:
    """True iff a header denotes a percent-of-total SHARE (sums to ~100).

    A per-row rate header (growth / margin / change / YoY / CAGR) is explicitly
    excluded even if it also matches a share cue, so a "Growth % of total sales"
    style label is treated as a rate, not a share.
    """
    if _PERCENT_RATE_RE.search(text):
        return False
    return bool(_PERCENT_SHARE_RE.search(text))


def _percent_cols(table: ParsedTable) -> set[int]:
    """Columns whose header marks a percent-of-total share (should sum to ~100%).

    Only SHARE columns are returned. A bare "%" / growth / margin / change header
    is a per-row rate and is deliberately NOT included: cross-footing it against
    100 is a false positive that wrongly blocks a valid table.
    """
    cols: set[int] = set()
    for cell in table.cells:
        if cell.is_header and _is_share_header(cell.text):
            cols.add(cell.col)
    for i, header in enumerate(table.headers):
        if _is_share_header(header):
            cols.add(i)
    return cols


def _numeric_cols(table: ParsedTable) -> list[int]:
    """Columns that carry at least one parsed numeric data value."""
    cols: set[int] = set()
    for cell in table.cells:
        if not cell.is_header and cell.numeric_value is not None:
            cols.add(cell.col)
    return sorted(cols)


def _data_rows(table: ParsedTable) -> list[int]:
    """Non-header rows (i.e. candidate data rows)."""
    rows: set[int] = set()
    for cell in table.cells:
        if not cell.is_header:
            rows.add(cell.row)
    return sorted(rows)


# ── Page verdicts ───────────────────────────────────────────────────────────────


def _build_page_verdicts(
    pages: list[ParsedPage],
    issues_by_page: dict[int, list[QAIssue]],
) -> list[PageQA]:
    """Roll per-page issues up into one ``needs_review`` verdict per page.

    A page needs review if it carries ANY issue (warning or error) — errors are a
    superset of "needs a human to look".
    """
    verdicts: list[PageQA] = []
    for page in pages:
        page_issues = issues_by_page.get(page.page_number, [])
        verdicts.append(
            PageQA(
                page_number=page.page_number,
                needs_review=bool(page_issues),
                issues=page_issues,
            )
        )
    return verdicts


__all__ = ["run_parse_qa", "DEFAULT_CONFIDENCE_FLOOR"]
