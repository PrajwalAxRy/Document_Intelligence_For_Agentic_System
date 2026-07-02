"""Hierarchical summary generation (Milestone 2.4).

Produces section → chapter → document summaries using an LLM with a
faithfulness-biased prompt. Every claim in the output must cite a
source span from the document.

Strategy:
  1. Summarize each section-level node from its paragraph/table chunks.
  2. Compose chapter summaries from their section summaries.
  3. Compose the document summary from chapter summaries.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import cast

from app.core.cache_integration import cached_summary, content_hash_of
from app.core.config import get_settings
from app.core.llm import complete
from app.models.chunks import Chunk
from app.models.document import ParsedDocument
from app.models.structure import DocumentTree, NodeType
from app.models.summaries import (
    CitedClaim,
    HierarchicalSummaryStore,
    Summary,
    SummaryLevel,
)

# ── Prompts ───────────────────────────────────────────────────────────────────

_SECTION_SYSTEM = """\
You are a precise financial analyst. Summarize the provided document section
faithfully and concisely. Every claim you make MUST cite the exact page number
and section it comes from.

Return ONLY valid JSON (no markdown, no commentary):
{
  "summary": "Concise faithful summary text. Prefer 'omitted for space' over loose paraphrase.",
  "cited_claims": [
    {
      "text": "claim text",
      "page": <page number>,
      "section": "section heading",
      "excerpt": "exact verbatim quote ≤ 100 chars supporting this claim"
    }
  ]
}

Rules:
- Do NOT add information not present in the source text.
- If a number is uncertain, say so; never guess.
- Keep the summary under 250 words.
"""

_SECTION_USER = """\
Document: {filename}
Section: {section_path}
Page(s): {pages}

Source text:
{text}

Summarize this section faithfully with citations."""


_COMPOSE_SYSTEM = """\
You are a precise financial analyst. Compose a higher-level summary from the
provided sub-section summaries. Every claim must be traceable to one of the
sub-sections listed. Return ONLY valid JSON:
{
  "summary": "Composed summary text.",
  "cited_claims": [
    {
      "text": "claim text",
      "page": <page number or null>,
      "section": "source section",
      "excerpt": "brief excerpt or null"
    }
  ]
}
Keep the composed summary under 400 words. Do not invent information.
"""

_COMPOSE_USER = """\
Compose a summary for: {title}

Sub-section summaries:
{sub_summaries}"""

_DOC_SYSTEM = """\
You are a precise financial analyst. Compose an executive-level document summary
from the provided chapter summaries. Every claim must be traceable to a chapter.
Return ONLY valid JSON:
{
  "summary": "Executive summary text covering the full document.",
  "cited_claims": [
    {
      "text": "claim text",
      "page": <page number or null>,
      "section": "source chapter",
      "excerpt": null
    }
  ]
}
Keep under 600 words. Do not invent information.
"""

_DOC_USER = """\
Document: {filename}

Chapter summaries:
{chapter_summaries}

Write the executive summary."""


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_id(prefix: str = "sum") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _parse_summary_response(raw: str) -> tuple[str, list[CitedClaim]]:
    raw = re.sub(r"^```(?:json)?\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip(), []
    text = data.get("summary", "").strip()
    claims_raw = data.get("cited_claims", [])
    claims: list[CitedClaim] = []
    for cr in claims_raw:
        try:
            claims.append(
                CitedClaim(
                    text=cr.get("text", ""),
                    page=cr.get("page"),
                    section=cr.get("section"),
                    excerpt=cr.get("excerpt"),
                )
            )
        except Exception:
            continue
    return text, claims


def _chunks_for_node(node_id: str, chunks: list[Chunk]) -> list[Chunk]:
    return [
        c for c in chunks if c.metadata.node_id == node_id or c.metadata.parent_node_id == node_id
    ]


def _chunks_for_subtree(
    node_id: str,
    tree: DocumentTree,
    chunks: list[Chunk],
    visited: set[str] | None = None,
) -> list[Chunk]:
    """Recursively gather all chunks from node and its descendants."""
    if visited is None:
        visited = set()
    if node_id in visited:
        return []
    visited.add(node_id)
    result = _chunks_for_node(node_id, chunks)
    node = tree.nodes.get(node_id)
    if node:
        for cid in node.children_ids:
            result.extend(_chunks_for_subtree(cid, tree, chunks, visited))
    return result


def _text_from_chunks(chunks: list[Chunk]) -> str:
    return "\n\n".join(c.text for c in chunks if c.text.strip())


def _page_range(chunks: list[Chunk]) -> str:
    pages = sorted({c.metadata.page_start for c in chunks})
    if not pages:
        return "unknown"
    if len(pages) == 1:
        return str(pages[0])
    return f"{pages[0]}–{pages[-1]}"


# ── Section summarizer ────────────────────────────────────────────────────────


def _summarize_section(
    node_id: str,
    tree: DocumentTree,
    chunks: list[Chunk],
    doc: ParsedDocument,
) -> Summary | None:
    node = tree.nodes.get(node_id)
    if node is None:
        return None

    section_chunks = _chunks_for_subtree(node_id, tree, chunks)
    text = _text_from_chunks(section_chunks)
    if not text.strip():
        return None

    section_path = tree.section_path_for(node_id)
    pages = _page_range(section_chunks)

    prompt = _SECTION_USER.format(
        filename=doc.filename,
        section_path=section_path or (node.title or ""),
        pages=pages,
        text=text[:5000],
    )
    raw = complete(
        messages=[{"role": "user", "content": prompt}],
        system=_SECTION_SYSTEM,
        max_tokens=1024,
        temperature=0.0,
    )
    summary_text, cited_claims = _parse_summary_response(raw)
    if not summary_text:
        return None

    return Summary(
        summary_id=_make_id("sec"),
        doc_version=doc.doc_version,
        level=SummaryLevel.section,
        node_id=node_id,
        title=node.title or section_path,
        text=summary_text,
        cited_claims=cited_claims,
        source_node_ids=[node_id] + node.children_ids,
    )


# ── Chapter composer ──────────────────────────────────────────────────────────


def _compose_chapter(
    node_id: str,
    tree: DocumentTree,
    section_summaries: dict[str, Summary],
    doc: ParsedDocument,
) -> Summary | None:
    node = tree.nodes.get(node_id)
    if node is None:
        return None

    child_sums = [section_summaries[cid] for cid in node.children_ids if cid in section_summaries]
    if not child_sums:
        return None

    sub_text = "\n\n".join(f"[{s.title or s.node_id}]\n{s.text}" for s in child_sums)
    prompt = _COMPOSE_USER.format(title=node.title or "Chapter", sub_summaries=sub_text[:6000])
    raw = complete(
        messages=[{"role": "user", "content": prompt}],
        system=_COMPOSE_SYSTEM,
        max_tokens=1024,
        temperature=0.0,
    )
    summary_text, cited_claims = _parse_summary_response(raw)
    if not summary_text:
        return None

    return Summary(
        summary_id=_make_id("chap"),
        doc_version=doc.doc_version,
        level=SummaryLevel.chapter,
        node_id=node_id,
        title=node.title,
        text=summary_text,
        cited_claims=cited_claims,
        source_node_ids=[node_id] + node.children_ids,
        child_summary_ids=[s.summary_id for s in child_sums],
    )


# ── Document composer ─────────────────────────────────────────────────────────


def _compose_document(
    tree: DocumentTree,
    chapter_summaries: list[Summary],
    doc: ParsedDocument,
) -> Summary | None:
    if not chapter_summaries:
        return None

    chap_text = "\n\n".join(f"[{s.title or s.node_id}]\n{s.text}" for s in chapter_summaries)
    prompt = _DOC_USER.format(filename=doc.filename, chapter_summaries=chap_text[:8000])
    raw = complete(
        messages=[{"role": "user", "content": prompt}],
        system=_DOC_SYSTEM,
        max_tokens=2048,
        temperature=0.0,
    )
    summary_text, cited_claims = _parse_summary_response(raw)
    if not summary_text:
        return None

    return Summary(
        summary_id=_make_id("doc"),
        doc_version=doc.doc_version,
        level=SummaryLevel.document,
        node_id=tree.root_id,
        title=doc.filename,
        text=summary_text,
        cited_claims=cited_claims,
        source_node_ids=[tree.root_id],
        child_summary_ids=[s.summary_id for s in chapter_summaries],
    )


# ── Main entry point ──────────────────────────────────────────────────────────


def build_hierarchical_summaries(
    doc: ParsedDocument,
    tree: DocumentTree,
    chunks: list[Chunk],
) -> HierarchicalSummaryStore:
    """Generate section → chapter → document summaries.

    Calls the LLM for each section, then composes upward.
    Returns a HierarchicalSummaryStore with all levels populated.

    Content-addressed caching (Milestone 7.2): the whole store is keyed by
    (summary model, hash of the source text this summary is derived from) and
    scoped to ``doc_version`` so it invalidates with the document version. A repeat
    build on unchanged content is served from cache without any LLM calls. No-op
    when ``cache_enabled`` is False.
    """
    cfg = get_settings()
    content_hash = content_hash_of(doc.doc_version, *(c.text for c in chunks))
    return cast(
        HierarchicalSummaryStore,
        cached_summary(
            model=cfg.anthropic_model_routine,
            content_hash=content_hash,
            scope=doc.doc_version,
            compute=lambda: _build_hierarchical_summaries_uncached(doc, tree, chunks),
            settings=cfg,
        ),
    )


def _build_hierarchical_summaries_uncached(
    doc: ParsedDocument,
    tree: DocumentTree,
    chunks: list[Chunk],
) -> HierarchicalSummaryStore:
    """The uncached section→chapter→document summary build (LLM-backed)."""
    store = HierarchicalSummaryStore(doc_version=doc.doc_version)
    section_summaries: dict[str, Summary] = {}
    chapter_summaries: list[Summary] = []

    root = tree.nodes.get(tree.root_id)
    if root is None:
        return store

    # Level 1: chapters
    for chapter_id in root.children_ids:
        chapter_node = tree.nodes.get(chapter_id)
        if chapter_node is None:
            continue

        # Level 2: sections within this chapter
        for section_id in chapter_node.children_ids:
            section_node = tree.nodes.get(section_id)
            if section_node is None:
                continue
            if section_node.node_type not in (
                NodeType.section,
                NodeType.subsection,
                NodeType.paragraph,
            ):
                continue
            sec_sum = _summarize_section(section_id, tree, chunks, doc)
            if sec_sum:
                section_summaries[section_id] = sec_sum
                store.summaries[section_id] = sec_sum

        # Compose chapter summary from section summaries
        chap_sum = _compose_chapter(chapter_id, tree, section_summaries, doc)
        if chap_sum:
            chapter_summaries.append(chap_sum)
            store.summaries[chapter_id] = chap_sum

    # Level 0: document summary from chapters
    doc_sum = _compose_document(tree, chapter_summaries, doc)
    if doc_sum:
        store.summaries[tree.root_id] = doc_sum

    return store
