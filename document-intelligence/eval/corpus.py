"""Shared, deterministic eval corpus builder (Milestone 6.3 fixture hardening).

The eval sample document (``eval/sample_docs/tiger.txt``) is a single unbroken
line of text with no blank lines. Splitting it on ``"\n\n"`` yields exactly ONE
paragraph, which pins recall@k / mrr@k at 1.0 for any non-empty retriever and
makes the regression gate toothless (a wrong-content retriever still "hits" the
single page-1 chunk). See ``docs/eval_thresholds.md`` § "Fixture".

This module builds a *realistically chunked, multi-page* corpus from that same
document so that retrieving the wrong chunk actually lowers recall/MRR:

  1. The body is partitioned at the document's own section headings (its table of
     contents), in body order.
  2. Each section is further split into fixed-size word windows (``WORDS_PER_CHUNK``)
     so a section spans several chunks.
  3. Chunks are numbered sequentially and assigned DISTINCT, MONOTONIC page numbers
     (``CHUNKS_PER_PAGE`` chunks per page), so different pieces of evidence land on
     different pages.

The mapping is **deterministic** and shared by every consumer (``run_eval.py``
retrieval + agent pipelines, ``embedding_bakeoff.py``, and the golden-span
re-alignment tool), so the gold pages recorded in ``seed_v0.2.json`` stay valid.

``locate_excerpt`` maps a golden excerpt back to the page it lands on, which the
alignment tool (``python -m eval.align_golden``) uses to keep the golden set's
``source_spans`` pages consistent with this chunking.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.models.chunks import Chunk, ChunkMetadata, ChunkType

SAMPLE_DOC = Path(__file__).parent / "sample_docs" / "tiger.txt"

# Section headings in body order (the document's own table of contents). The
# first heading is the article title, which introduces the lead-in prose.
SECTION_HEADINGS: list[str] = [
    "General-Purpose vs. Domain-Specific Embedding Models: How to Choose?",
    "Embedding Models Compared: General vs. Domain-Specialized",
    "Do Models Understand Financial Context?",
    "Setting Up the Test Environment",
    "The Evaluation Logic",
    "The Evaluation Code",
    "The Results",
    "How To Choose An Embedding Model",
    "Conclusion",
]

# Chunking granularity. Small windows give many chunks per section so evidence is
# spread across pages and a wrong-chunk retrieval measurably lowers recall/MRR.
WORDS_PER_CHUNK = 60
CHUNKS_PER_PAGE = 2

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    """Collapse whitespace for robust substring matching."""
    return _WS.sub(" ", text).strip()


def _section_spans(text: str) -> list[tuple[str, str]]:
    """Partition the body into (section_heading, section_text) in body order.

    Each heading's BODY occurrence is used (``rfind``) because every heading also
    appears earlier in the table of contents. Text before the first heading (site
    chrome / nav) is dropped; it carries no golden evidence.
    """
    # Locate the body position of each heading.
    positions: list[tuple[int, str]] = []
    for h in SECTION_HEADINGS:
        idx = text.rfind(h)
        if idx == -1:
            raise ValueError(f"Section heading not found in sample doc: {h!r}")
        positions.append((idx, h))
    positions.sort()

    spans: list[tuple[str, str]] = []
    for i, (start, heading) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        body = text[start + len(heading) : end]
        spans.append((heading, body))
    return spans


def build_eval_chunks(doc_path: Path | None = None) -> list[Chunk]:
    """Build the deterministic, multi-page eval chunk corpus from the sample doc.

    Returns chunks with distinct, monotonically increasing page numbers grouped
    ``CHUNKS_PER_PAGE`` per page and the owning section recorded on each chunk.
    """
    path = doc_path or SAMPLE_DOC
    text = path.read_text(encoding="utf-8", errors="ignore")

    chunks: list[Chunk] = []
    seq = 0
    for heading, body in _section_spans(text):
        words = _norm(body).split(" ")
        # Slide non-overlapping word windows across the section.
        for w in range(0, len(words), WORDS_PER_CHUNK):
            window = " ".join(words[w : w + WORDS_PER_CHUNK]).strip()
            if len(window) < 40:  # skip trailing scraps
                continue
            page = seq // CHUNKS_PER_PAGE + 1
            meta = ChunkMetadata(
                doc_id="tiger",
                doc_version="v1",
                parser="text",
                page_start=page,
                page_end=page,
                node_id=f"n{seq}",
                section=heading,
                content_type=ChunkType.text,
                char_count=len(window),
            )
            chunks.append(Chunk(chunk_id=f"c{seq}", text=window, metadata=meta))
            seq += 1
    return chunks


def locate_excerpt(excerpt: str, chunks: list[Chunk]) -> int | None:
    """Return the page of the chunk that best contains ``excerpt``.

    Matching is whitespace-normalised and tolerant: it first tries a substring
    match of the (normalised) excerpt, then falls back to the chunk with the most
    shared word-tokens. Returns ``None`` if nothing overlaps at all.
    """
    ex = _norm(excerpt).lower()
    if not ex:
        return None

    # 1) Direct substring containment (strongest signal).
    for c in chunks:
        if ex in _norm(c.text).lower():
            return c.metadata.page_start

    # 2) Fall back to the chunk sharing the most excerpt tokens (ties -> lowest
    #    page, i.e. earliest occurrence, which is deterministic).
    ex_tokens = [t for t in re.findall(r"[a-z0-9]+", ex) if len(t) > 2]
    ex_set = set(ex_tokens)
    if not ex_set:
        return None
    best_page: int | None = None
    best_overlap = 0
    for c in chunks:
        c_set = set(re.findall(r"[a-z0-9]+", _norm(c.text).lower()))
        overlap = len(ex_set & c_set)
        if overlap > best_overlap or (
            overlap == best_overlap and best_page is not None and c.metadata.page_start < best_page
        ):
            best_overlap = overlap
            best_page = c.metadata.page_start
    return best_page if best_overlap > 0 else None
