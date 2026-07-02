"""Pydantic models for the Parse QA gate (Milestone 1.4).

The gate runs after parsing and BEFORE indexing (see :mod:`app.ingestion.parse_qa`
and :mod:`app.ingestion.service`). Its job is to block mis-parsed content from
poisoning every downstream stage: a wrong number sourced from a mis-parsed cell is
worse than "I don't know."

These models are the persist-ready shape of that verdict: an overall pass/fail, a
per-page ``needs_review`` list, per-table arithmetic-reconciliation results, and a
flat list of issues each carrying resolvable provenance (page / table_id / bbox).
They are deliberately serialisable (Pydantic) so a store can persist the report
alongside the parsed document version.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class QASeverity(StrEnum):
    """How badly an issue compromises trust in the parse.

    ``error`` is a hard failure (arithmetic contradiction, zero coverage) that
    fails the gate; ``warning`` marks a page for human review but does not, on its
    own, fail the gate.
    """

    warning = "warning"
    error = "error"


class QAIssueKind(StrEnum):
    """Categories of parse-QA findings (maps to the Milestone 1.4 check list)."""

    # Table arithmetic reconciliation.
    table_reconciliation = "table_reconciliation"
    percent_column = "percent_column"
    # Coverage.
    zero_pages = "zero_pages"
    empty_page = "empty_page"
    garbled_page = "garbled_page"
    reading_order = "reading_order"
    # Confidence-floor enforcement.
    low_confidence = "low_confidence"


class QAIssue(BaseModel):
    """A single parse-QA finding with resolvable provenance.

    Every issue points back to where it was found (``page`` always; ``table_id`` /
    ``bbox`` / ``block_id`` when applicable) so a reviewer can jump straight to the
    offending content — the same provenance contract the rest of the system holds.
    """

    kind: QAIssueKind
    severity: QASeverity
    message: str
    page: int
    table_id: str | None = None
    block_id: str | None = None
    bbox: list[float] | None = None


class TableReconciliation(BaseModel):
    """Result of arithmetic-reconciling a single table.

    ``passed`` is the AND of every attempted check on the table. ``checked`` is
    ``False`` when the table had no reconcilable structure (no total/subtotal row
    or column, no %-column) — an un-checkable table is not a failure.
    """

    table_id: str
    page: int
    checked: bool
    passed: bool
    issues: list[QAIssue] = Field(default_factory=list)


class PageQA(BaseModel):
    """Per-page QA verdict."""

    page_number: int
    needs_review: bool
    issues: list[QAIssue] = Field(default_factory=list)


class ParseQAReport(BaseModel):
    """The full parse-QA verdict for one parsed document version.

    ``passed`` is the gate outcome: ``True`` only when there are no ``error``
    severity issues. Warnings (low confidence, empty page, non-monotonic reading
    order) set ``needs_review`` on the affected pages without failing the gate;
    the ingest policy (``parse_qa_block_on_fail``) decides what a failed gate does.
    """

    doc_id: str
    doc_version: str
    parser: str
    passed: bool
    total_pages: int
    pages: list[PageQA] = Field(default_factory=list)
    tables: list[TableReconciliation] = Field(default_factory=list)
    issues: list[QAIssue] = Field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        """Whether any page is flagged for human review (regardless of pass/fail)."""
        return any(p.needs_review for p in self.pages)

    @property
    def pages_needing_review(self) -> list[int]:
        """Sorted page numbers flagged for review — the persist-ready flag list."""
        return sorted(p.page_number for p in self.pages if p.needs_review)

    @property
    def error_issues(self) -> list[QAIssue]:
        return [i for i in self.issues if i.severity is QASeverity.error]


__all__ = [
    "QASeverity",
    "QAIssueKind",
    "QAIssue",
    "TableReconciliation",
    "PageQA",
    "ParseQAReport",
]
