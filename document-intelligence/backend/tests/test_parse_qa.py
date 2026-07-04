"""Tests for the mandatory Parse QA gate (Milestone 1.4).

Run with ``pytest -k parse_qa``. Fully hermetic: no API keys, no network, no live
parser — fixtures build :class:`ParsedDocument` objects directly, and the ingest
integration uses the real offline HTML parser on the in-repo sample.

Coverage (maps to the milestone DoD + task list):
- table arithmetic reconciliation: good table passes; a corrupted subtotal is
  caught (arithmetic check bites); percent-of-total column that misses 100% fails;
- coverage: empty page, garbled page, and non-monotonic reading-order violations
  each flag their page; a clean single-page doc passes with no review flag;
- confidence-floor: a low-confidence block flags its page needs_review;
- ingest integration: ``ingest_document`` attaches a retrievable ParseQAReport;
- parser resolution honors ``Settings.primary_parser`` and raises clearly for an
  unimplemented live parser.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.core.config import Settings
from app.ingestion.parse_qa import DEFAULT_CONFIDENCE_FLOOR, run_parse_qa
from app.ingestion.parser import (
    HTMLParser,
    ParserNotImplementedError,
    TextParser,
    get_parser,
    resolve_parser_by_name,
)
from app.ingestion.service import ingest_document
from app.ingestion.store import InMemoryDocumentStore
from app.models.document import (
    ContentType,
    ParsedBlock,
    ParsedDocument,
    ParsedPage,
    ParsedTable,
    TableCell,
)
from app.models.parse_qa import ParseQAReport, QAIssueKind

_SAMPLE_HTML = Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"


# ── fixture builders ────────────────────────────────────────────────────────────


def _cell(row: int, col: int, text: str, *, header: bool = False) -> TableCell:
    from app.ingestion.parser import _to_numeric

    return TableCell(row=row, col=col, text=text, is_header=header, numeric_value=_to_numeric(text))


def _table_with_total(total_value: str, table_id: str = "table-1") -> ParsedTable:
    """A 1-column-of-numbers table with a labelled 'Total' row summing components.

    Components are 100 + 200 + 300 = 600. Pass ``total_value`` to make the total
    correct ("600") or corrupted (e.g. "700").
    """
    cells = [
        _cell(0, 0, "Item", header=True),
        _cell(0, 1, "Amount", header=True),
        _cell(1, 0, "Segment A"),
        _cell(1, 1, "100"),
        _cell(2, 0, "Segment B"),
        _cell(2, 1, "200"),
        _cell(3, 0, "Segment C"),
        _cell(3, 1, "300"),
        _cell(4, 0, "Total"),
        _cell(4, 1, total_value),
    ]
    return ParsedTable(
        table_id=table_id,
        page=1,
        headers=["Item", "Amount"],
        rows=5,
        cols=2,
        cells=cells,
    )


def _percent_table(entries: list[str], table_id: str = "table-p") -> ParsedTable:
    """A table with a '% of total' column carrying ``entries`` in the data rows."""
    cells = [
        _cell(0, 0, "Segment", header=True),
        _cell(0, 1, "% of total", header=True),
    ]
    for i, val in enumerate(entries, start=1):
        cells.append(_cell(i, 0, f"Seg {i}"))
        cells.append(_cell(i, 1, val))
    return ParsedTable(
        table_id=table_id,
        page=1,
        headers=["Segment", "% of total"],
        rows=len(entries) + 1,
        cols=2,
        cells=cells,
    )


def _table_with_total_row_and_col(grand_total: str, table_id: str = "table-rc") -> ParsedTable:
    """A grid with BOTH a labelled Total row and a Total column.

    Layout (headers row 0): Label | Q1 | Q2 | Total
        A     10  20  30
        B     30  40  70
        Total 40  60  <grand_total>
    The grand-total cell (Total row, Total col) is reconciled ONCE by the row-total
    pass (40+60). Set ``grand_total="999"`` to corrupt it and prove exactly one
    issue is emitted (no duplicate from the column-total pass).
    """
    cells = [
        _cell(0, 0, "Label", header=True),
        _cell(0, 1, "Q1", header=True),
        _cell(0, 2, "Q2", header=True),
        _cell(0, 3, "Total", header=True),
        _cell(1, 0, "A"),
        _cell(1, 1, "10"),
        _cell(1, 2, "20"),
        _cell(1, 3, "30"),
        _cell(2, 0, "B"),
        _cell(2, 1, "30"),
        _cell(2, 2, "40"),
        _cell(2, 3, "70"),
        _cell(3, 0, "Total"),
        _cell(3, 1, "40"),
        _cell(3, 2, "60"),
        _cell(3, 3, grand_total),
    ]
    return ParsedTable(
        table_id=table_id,
        page=1,
        headers=["Label", "Q1", "Q2", "Total"],
        rows=4,
        cols=4,
        cells=cells,
    )


def _doc_with_table(table: ParsedTable) -> ParsedDocument:
    block = ParsedBlock(
        block_id="block-1",
        page=1,
        content_type=ContentType.paragraph,
        text="Segment breakdown follows.",
        reading_order=1,
    )
    table_block = ParsedBlock(
        block_id="block-2",
        page=1,
        content_type=ContentType.table,
        text="table",
        table_id=table.table_id,
        reading_order=2,
    )
    page = ParsedPage(page_number=1, blocks=[block, table_block], tables=[table])
    return ParsedDocument(
        doc_id="doc-fixture",
        doc_version="v-fixture",
        parser="html",
        filename="fixture.html",
        total_pages=1,
        pages=[page],
    )


# ── table arithmetic reconciliation ─────────────────────────────────────────────


def test_good_table_passes_reconciliation() -> None:
    report = run_parse_qa(_doc_with_table(_table_with_total("600")))
    assert report.passed is True
    assert report.tables[0].checked is True
    assert report.tables[0].passed is True
    assert not report.error_issues


def test_corrupted_subtotal_is_caught() -> None:
    """A subtotal that doesn't add up fails the arithmetic check (DoD)."""
    report = run_parse_qa(_doc_with_table(_table_with_total("700")))
    assert report.passed is False
    recon = report.tables[0]
    assert recon.checked is True and recon.passed is False
    kinds = {i.kind for i in report.error_issues}
    assert QAIssueKind.table_reconciliation in kinds
    # Provenance points at the offending table.
    bad = next(i for i in report.error_issues if i.kind is QAIssueKind.table_reconciliation)
    assert bad.table_id == "table-1" and bad.page == 1


def test_total_row_and_total_col_grid_passes_without_duplicate_issue() -> None:
    """A well-formed grid with BOTH a total row and total column reconciles cleanly
    (no duplicate pass over the shared grand-total cell)."""
    report = run_parse_qa(_doc_with_table(_table_with_total_row_and_col("100")))
    assert report.passed is True
    assert report.tables[0].checked is True
    assert not report.error_issues


def test_corrupt_grand_total_emits_single_issue_not_duplicate() -> None:
    """The shared (total row, total col) cell is cross-footed ONCE. A corrupted
    grand total yields exactly one reconciliation issue, not a duplicated pair."""
    report = run_parse_qa(_doc_with_table(_table_with_total_row_and_col("999")))
    recon = report.tables[0]
    grand_total_issues = [
        i for i in recon.issues if i.kind is QAIssueKind.table_reconciliation and "999" in i.message
    ]
    assert len(grand_total_issues) == 1, [i.message for i in recon.issues]


def test_percent_column_summing_to_100_passes() -> None:
    report = run_parse_qa(_doc_with_table(_percent_table(["25", "25", "50"])))
    assert report.passed is True
    assert report.tables[0].checked is True


def test_percent_column_not_100_fails() -> None:
    report = run_parse_qa(_doc_with_table(_percent_table(["25", "25", "30"])))
    assert report.passed is False
    assert any(i.kind is QAIssueKind.percent_column for i in report.error_issues)


def _pct_like_table(header: str, entries: list[str], table_id: str = "table-pl") -> ParsedTable:
    """A 2-col table whose second column carries ``header`` and ``entries``.

    Used to distinguish a percent-of-total SHARE column (should sum to ~100) from a
    per-row RATE column (Growth %, Margin %, …) that must NOT be cross-footed.
    """
    cells = [
        _cell(0, 0, "Segment", header=True),
        _cell(0, 1, header, header=True),
    ]
    for i, val in enumerate(entries, start=1):
        cells.append(_cell(i, 0, f"Seg {i}"))
        cells.append(_cell(i, 1, val))
    return ParsedTable(
        table_id=table_id,
        page=1,
        headers=["Segment", header],
        rows=len(entries) + 1,
        cols=2,
        cells=cells,
    )


@pytest.mark.parametrize(
    "header",
    ["Growth %", "YoY %", "Margin %", "Change %", "CAGR %", "%", "Percentage"],
)
def test_rate_percent_column_does_not_fail_gate(header: str) -> None:
    """A per-row rate column that does NOT sum to 100 must NOT block the gate.

    This is the false positive being fixed: "Growth %" and friends are not shares
    of a total, so the parse must PASS and the column must not be treated as a
    percent-of-total column at all.
    """
    report = run_parse_qa(_doc_with_table(_pct_like_table(header, ["12", "45", "8"])))
    assert report.passed is True
    assert not any(i.kind is QAIssueKind.percent_column for i in report.issues)


@pytest.mark.parametrize(
    "header",
    ["% of total shareholding", "% holding", "Ownership share", "Proportion of total"],
)
def test_share_percent_column_not_100_fails(header: str) -> None:
    """A genuine share-of-total column that does not sum to ~100 DOES fail."""
    report = run_parse_qa(_doc_with_table(_pct_like_table(header, ["25", "25", "30"])))
    assert report.passed is False
    assert any(i.kind is QAIssueKind.percent_column for i in report.error_issues)


def test_share_percent_column_summing_to_100_passes() -> None:
    report = run_parse_qa(
        _doc_with_table(_pct_like_table("% of total holding", ["25", "25", "50"]))
    )
    assert report.passed is True


def test_table_without_totals_is_not_checked_and_passes() -> None:
    table = ParsedTable(
        table_id="table-x",
        page=1,
        headers=["A", "B"],
        rows=2,
        cols=2,
        cells=[
            _cell(0, 0, "A", header=True),
            _cell(0, 1, "B", header=True),
            _cell(1, 0, "10"),
            _cell(1, 1, "20"),
        ],
    )
    report = run_parse_qa(_doc_with_table(table))
    assert report.passed is True
    assert report.tables[0].checked is False


# ── coverage checks ─────────────────────────────────────────────────────────────


def _single_text_page_doc(blocks: list[ParsedBlock]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="doc-cov",
        doc_version="v-cov",
        parser="html",
        filename="cov.html",
        total_pages=1,
        pages=[ParsedPage(page_number=1, blocks=blocks)],
    )


def test_clean_single_page_passes_no_review() -> None:
    doc = _single_text_page_doc(
        [
            ParsedBlock(
                block_id="b1",
                page=1,
                content_type=ContentType.heading,
                text="Overview",
                reading_order=1,
            ),
            ParsedBlock(
                block_id="b2",
                page=1,
                content_type=ContentType.paragraph,
                text="The company operates plants across India and reports growth.",
                reading_order=2,
            ),
        ]
    )
    report = run_parse_qa(doc)
    assert report.passed is True
    assert report.needs_review is False
    assert report.pages_needing_review == []


def test_zero_pages_hard_fails() -> None:
    doc = ParsedDocument(
        doc_id="d",
        doc_version="v",
        parser="html",
        filename="f.html",
        total_pages=0,
        pages=[],
    )
    report = run_parse_qa(doc)
    assert report.passed is False
    assert any(i.kind is QAIssueKind.zero_pages for i in report.error_issues)


def test_empty_page_flagged() -> None:
    doc = _single_text_page_doc([])
    report = run_parse_qa(doc)
    assert 1 in report.pages_needing_review
    assert any(i.kind is QAIssueKind.empty_page for i in report.issues)
    # Empty page is a warning, not a hard gate failure.
    assert report.passed is True


def test_garbled_page_flagged() -> None:
    doc = _single_text_page_doc(
        [
            ParsedBlock(
                block_id="g1",
                page=1,
                content_type=ContentType.paragraph,
                text="@#$%^&*()_+{}|:<>?~`@#$%^&*()_+{}|:<>?~`@#$%^&*()",
                reading_order=1,
            )
        ]
    )
    report = run_parse_qa(doc)
    assert any(i.kind is QAIssueKind.garbled_page for i in report.issues)
    assert 1 in report.pages_needing_review


def test_reading_order_inversion_flagged() -> None:
    doc = _single_text_page_doc(
        [
            ParsedBlock(
                block_id="r1",
                page=1,
                content_type=ContentType.paragraph,
                text="First block by list order.",
                reading_order=5,
            ),
            ParsedBlock(
                block_id="r2",
                page=1,
                content_type=ContentType.paragraph,
                text="Second block, but smaller reading order.",
                reading_order=2,
            ),
        ]
    )
    report = run_parse_qa(doc)
    assert any(i.kind is QAIssueKind.reading_order for i in report.issues)
    assert 1 in report.pages_needing_review


# ── confidence-floor enforcement ────────────────────────────────────────────────


def test_low_confidence_block_flags_page() -> None:
    doc = _single_text_page_doc(
        [
            ParsedBlock(
                block_id="c1",
                page=1,
                content_type=ContentType.paragraph,
                text="Readable, high confidence content on the page.",
                reading_order=1,
                confidence=0.95,
            ),
            ParsedBlock(
                block_id="c2",
                page=1,
                content_type=ContentType.paragraph,
                text="Barely legible low confidence content.",
                reading_order=2,
                confidence=0.2,
            ),
        ]
    )
    report = run_parse_qa(doc, confidence_floor=DEFAULT_CONFIDENCE_FLOOR)
    low = [i for i in report.issues if i.kind is QAIssueKind.low_confidence]
    assert len(low) == 1 and low[0].block_id == "c2"
    assert 1 in report.pages_needing_review
    # A low-confidence block is a warning, not a hard fail.
    assert report.passed is True


def test_confidence_floor_is_configurable() -> None:
    doc = _single_text_page_doc(
        [
            ParsedBlock(
                block_id="c1",
                page=1,
                content_type=ContentType.paragraph,
                text="Content at 0.6 confidence.",
                reading_order=1,
                confidence=0.6,
            )
        ]
    )
    # Floor below the block's confidence: not flagged.
    assert run_parse_qa(doc, confidence_floor=0.5).needs_review is False
    # Floor above it: flagged.
    assert run_parse_qa(doc, confidence_floor=0.7).needs_review is True


# ── ingest integration ──────────────────────────────────────────────────────────


def test_ingest_attaches_parse_qa_report() -> None:
    """ingest_document runs the gate and attaches a retrievable report (DoD)."""
    raw = _SAMPLE_HTML.read_bytes()
    store = InMemoryDocumentStore()
    doc_version, stored = ingest_document(raw, "tiger.html", store)

    assert isinstance(stored.parse_qa_report, ParseQAReport)
    # The stored report is retrievable from the store, not just the return value.
    from_store = store.get_by_version(doc_version)
    assert from_store is not None
    assert isinstance(from_store.parse_qa_report, ParseQAReport)
    assert from_store.parse_qa_report.doc_version == doc_version
    assert stored.metadata["parse_qa_passed"] == str(stored.parse_qa_report.passed)


def test_clean_sample_doc_passes_gate() -> None:
    """The real sample document passes the gate (no spurious failure, DoD)."""
    raw = _SAMPLE_HTML.read_bytes()
    store = InMemoryDocumentStore()
    _, stored = ingest_document(raw, "tiger.html", store)
    assert stored.parse_qa_report is not None
    assert stored.parse_qa_report.passed is True, [
        i.message for i in stored.parse_qa_report.error_issues
    ]


def test_ingest_block_on_fail_marks_needs_review() -> None:
    """A hard-failing parse marks the version needs_review under the block policy."""
    corrupted = _doc_with_table(_table_with_total("700"))

    class _CorruptParser:
        name = "html"

        def parse(self, raw: bytes, *, doc_id: str, doc_version: str, filename: str):  # type: ignore[no-untyped-def]
            return corrupted.model_copy(update={"doc_id": doc_id, "doc_version": doc_version})

    store = InMemoryDocumentStore()
    cfg = _hermetic_settings(parse_qa_block_on_fail=True)
    _, stored = ingest_document(
        b"<html></html>", "bad.html", store, parser=_CorruptParser(), settings=cfg
    )
    assert stored.parse_qa_report is not None
    assert stored.parse_qa_report.passed is False
    assert stored.needs_review is True
    # A hard-failed parse is marked non-indexable so the indexing gate refuses it.
    assert stored.indexable is False


def test_ingest_honors_config_parser_in_real_path() -> None:
    """ingest_document passes Settings.primary_parser into get_parser (real path).

    Selecting an unimplemented live parser must fail loudly at INGEST — proving the
    config seam is live in production, not only when a parser is passed in tests.
    """
    store = InMemoryDocumentStore()
    cfg = _hermetic_settings(primary_parser="mistral")
    with pytest.raises(ParserNotImplementedError, match="mistral"):
        ingest_document(_SAMPLE_HTML.read_bytes(), "tiger.html", store, settings=cfg)


def test_ingest_default_auto_parser_ingests_sample() -> None:
    """With the default primary_parser='auto', the sample doc ingests cleanly."""
    store = InMemoryDocumentStore()
    cfg = _hermetic_settings()  # primary_parser defaults to "auto"
    assert cfg.primary_parser == "auto"
    _, stored = ingest_document(_SAMPLE_HTML.read_bytes(), "tiger.html", store, settings=cfg)
    assert stored.parser == "html"  # auto content-detected HTML
    assert stored.indexable is True


# ── parser resolution ───────────────────────────────────────────────────────────


def _hermetic_settings(**overrides: object) -> Settings:
    base: dict[str, object] = dict(
        anthropic_api_key="test-anthropic-key",
        openai_api_key="test-openai-key",
    )
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_get_parser_honors_primary_parser_html() -> None:
    cfg = _hermetic_settings(primary_parser="html")
    # Even for plain-text-looking input, an explicit html config selects HTMLParser.
    parser = get_parser("data.txt", b"plain text body", settings=cfg)
    assert isinstance(parser, HTMLParser)


def test_get_parser_honors_primary_parser_text() -> None:
    cfg = _hermetic_settings(primary_parser="text")
    parser = get_parser("data.html", b"<html><body>x</body></html>", settings=cfg)
    assert isinstance(parser, TextParser)


def test_get_parser_auto_detects_without_settings() -> None:
    assert isinstance(get_parser("x.html", b"<html><table></table></html>"), HTMLParser)
    assert isinstance(get_parser("x.txt", b"just words here"), TextParser)


def test_get_parser_auto_setting_content_detects() -> None:
    cfg = _hermetic_settings(primary_parser="auto")
    assert isinstance(
        get_parser("x.html", b"<html><table></table></html>", settings=cfg), HTMLParser
    )
    assert isinstance(get_parser("x.txt", b"just words here", settings=cfg), TextParser)


def test_get_parser_raises_on_unimplemented_live_parser() -> None:
    cfg = _hermetic_settings(primary_parser="mistral")
    with pytest.raises(ParserNotImplementedError, match="mistral"):
        get_parser("x.html", b"<html></html>", settings=cfg)


def test_resolve_parser_by_name_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown parser"):
        resolve_parser_by_name("nope")


def test_resolve_parser_by_name_docling_not_implemented() -> None:
    with pytest.raises(ParserNotImplementedError, match="docling"):
        resolve_parser_by_name("docling")
