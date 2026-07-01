"""Tests for Milestone 2.4 — hierarchical section/chapter/document summaries.

Uses monkeypatched LLM so tests run without API keys.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from app.chunking.chunker import chunk_document
from app.chunking.summaries import build_hierarchical_summaries
from app.models.document import (
    ContentType,
    HeadingLevel,
    ParsedBlock,
    ParsedDocument,
    ParsedPage,
)
from app.models.summaries import HierarchicalSummaryStore, SummaryLevel
from app.structure.tree import build_tree

# ── Helpers ───────────────────────────────────────────────────────────────────


def _block(
    block_id: str,
    page: int,
    text: str,
    content_type: ContentType = ContentType.paragraph,
    heading_level: HeadingLevel | None = None,
    reading_order: int = 0,
) -> ParsedBlock:
    return ParsedBlock(
        block_id=block_id,
        page=page,
        content_type=content_type,
        text=text,
        heading_level=heading_level,
        reading_order=reading_order,
    )


def _sample_doc() -> ParsedDocument:
    p1 = ParsedPage(
        page_number=1,
        blocks=[
            _block("b1", 1, "Risk Factors", ContentType.heading, HeadingLevel.h1, 0),
            _block("b2", 1, "Market Risk", ContentType.heading, HeadingLevel.h2, 1),
            _block(
                "b3",
                1,
                "Rising interest rates could materially affect the company. "
                "Global macroeconomic conditions remain uncertain.",
                reading_order=2,
            ),
        ],
    )
    p2 = ParsedPage(
        page_number=2,
        blocks=[
            _block("b4", 2, "Financial Highlights", ContentType.heading, HeadingLevel.h1, 0),
            _block("b5", 2, "Revenue Summary", ContentType.heading, HeadingLevel.h2, 1),
            _block(
                "b6",
                2,
                "Revenue grew from ₹1,000 crore in FY23 to ₹1,200 crore in FY24, "
                "representing 20% growth.",
                reading_order=2,
            ),
        ],
    )
    return ParsedDocument(
        doc_id="doc-sum",
        doc_version="v1",
        parser="mistral",
        filename="sample.pdf",
        total_pages=2,
        pages=[p1, p2],
    )


def _section_llm_response(text: str = "A faithful section summary.") -> str:
    return json.dumps(
        {
            "summary": text,
            "cited_claims": [
                {
                    "text": "Rising interest rates.",
                    "page": 1,
                    "section": "Market Risk",
                    "excerpt": "Rising interest rates",
                }
            ],
        }
    )


def _compose_llm_response(text: str = "A composed summary.") -> str:
    return json.dumps(
        {
            "summary": text,
            "cited_claims": [
                {
                    "text": "Revenue grew 20%.",
                    "page": 2,
                    "section": "Revenue Summary",
                    "excerpt": "20% growth",
                }
            ],
        }
    )


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_summaries_store_returned() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch(
        "app.chunking.summaries.complete",
        side_effect=[
            _section_llm_response("Market risk summary."),
            _compose_llm_response("Risk Factors chapter summary."),
            _section_llm_response("Revenue summary."),
            _compose_llm_response("Financials chapter summary."),
            _compose_llm_response("Executive document summary."),
        ],
    ):
        store = build_hierarchical_summaries(doc, tree, chunks)

    assert isinstance(store, HierarchicalSummaryStore)
    assert store.doc_version == "v1"


def test_section_summaries_exist() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch("app.chunking.summaries.complete", return_value=_section_llm_response()):
        store = build_hierarchical_summaries(doc, tree, chunks)

    section_sums = store.get_section_summaries()
    assert len(section_sums) >= 1


def test_document_summary_exists() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch("app.chunking.summaries.complete", return_value=_compose_llm_response()):
        store = build_hierarchical_summaries(doc, tree, chunks)

    doc_sum = store.get_document_summary()
    assert doc_sum is not None
    assert doc_sum.level == SummaryLevel.document


def test_section_summaries_have_citations() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch("app.chunking.summaries.complete", return_value=_section_llm_response()):
        store = build_hierarchical_summaries(doc, tree, chunks)

    for sec_sum in store.get_section_summaries():
        assert (
            len(sec_sum.cited_claims) >= 1
        ), f"Section summary {sec_sum.summary_id} has no citations"


def test_summary_char_count_populated() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch(
        "app.chunking.summaries.complete", return_value=_section_llm_response("Summary text here.")
    ):
        store = build_hierarchical_summaries(doc, tree, chunks)

    for s in store.summaries.values():
        assert s.char_count > 0


def test_document_summary_links_to_chapter_summaries() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch(
        "app.chunking.summaries.complete",
        side_effect=[
            _section_llm_response("Market risk."),
            _compose_llm_response("Risk chapter."),
            _section_llm_response("Revenue."),
            _compose_llm_response("Financial chapter."),
            _compose_llm_response("Exec summary."),
        ],
    ):
        store = build_hierarchical_summaries(doc, tree, chunks)

    doc_sum = store.get_document_summary()
    if doc_sum:
        # If chapters were found, doc summary should link to them
        chap_sums = store.get_chapter_summaries()
        if chap_sums:
            assert len(doc_sum.child_summary_ids) == len(chap_sums)


def test_malformed_llm_response_does_not_crash() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch("app.chunking.summaries.complete", return_value="not json at all"):
        store = build_hierarchical_summaries(doc, tree, chunks)

    assert isinstance(store, HierarchicalSummaryStore)


def test_section_summary_level_correct() -> None:
    doc = _sample_doc()
    tree = build_tree(doc)
    chunks, _ = chunk_document(doc, tree)

    with patch("app.chunking.summaries.complete", return_value=_section_llm_response()):
        store = build_hierarchical_summaries(doc, tree, chunks)

    for s in store.get_section_summaries():
        assert s.level == SummaryLevel.section
