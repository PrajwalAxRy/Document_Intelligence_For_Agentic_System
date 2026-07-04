"""Ingestion service: raw bytes → parsed, versioned, stored document (Milestone 5.1).

Ties the parser and the document store together behind one entry point,
:func:`ingest_document`. The document *version* is content-addressed — a SHA-256
of the raw bytes — so ingestion is **idempotent**: re-submitting identical bytes
resolves to the exact same version and never re-parses or duplicates storage.

This is the minimal-but-real Phase 1 path (see :mod:`app.ingestion.parser`): it
uses the offline HTML/text parser today and will use the config-selected live-OCR
parser once that adapter lands, with no change to callers.
"""

from __future__ import annotations

import hashlib
from typing import cast

from app.core.cache_integration import cached_parse, invalidate_doc_version
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.ingestion.parse_qa import run_parse_qa
from app.ingestion.parser import Parser, get_parser
from app.ingestion.store import DocumentStore, StoredDocument
from app.models.document import ParsedDocument

log = get_logger(__name__)


def _content_version(raw: bytes) -> str:
    """Content-addressed version id: ``v-<first 16 hex of sha256(bytes)>``."""
    digest = hashlib.sha256(raw).hexdigest()
    return f"v-{digest[:16]}"


def _doc_id_for(filename: str) -> str:
    """Stable logical document id derived from the filename stem.

    A logical document (``doc_id``) can have many content versions
    (``doc_version``). Deriving the id from the filename keeps re-ingests of the
    same file under one logical document while each distinct-bytes upload gets its
    own version.
    """
    stem = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = stem.rsplit(".", 1)[0] or stem
    normalized = "".join(ch.lower() if ch.isalnum() else "-" for ch in stem).strip("-")
    return f"doc-{normalized or 'document'}"


def ingest_document(
    raw: bytes,
    filename: str,
    store: DocumentStore,
    *,
    parser: Parser | None = None,
    settings: Settings | None = None,
) -> tuple[str, StoredDocument]:
    """Parse, run the MANDATORY Parse QA gate, version, and persist a document.

    Idempotent on identical bytes. The Parse QA gate (Milestone 1.4) runs after
    parsing and BEFORE the parse is exposed to any downstream/indexing stage: the
    :class:`~app.models.parse_qa.ParseQAReport` is attached to the stored document
    and a hard gate failure (arithmetic contradiction / zero coverage) marks the
    version ``needs_review`` under the ``parse_qa_block_on_fail`` policy rather
    than silently indexing a mis-parse.

    Args:
        raw: The raw document bytes (HTML or text for the offline path).
        filename: Original filename — drives parser selection and the logical
            ``doc_id``.
        store: The :class:`DocumentStore` to persist into (injected).
        parser: Optional explicit parser; defaults to :func:`get_parser`
            (HTML/text auto-detect). Live-OCR parsers pass through here later.
        settings: Optional settings (parse-QA thresholds / policy); defaults to
            :func:`get_settings`.

    Returns:
        ``(doc_version, stored)`` — the content-addressed version and the stored
        record (raw + parsed document + page count + Parse QA report).
    """
    if not raw:
        raise ValueError("cannot ingest empty document bytes")

    cfg = settings or get_settings()

    doc_version = _content_version(raw)
    doc_id = _doc_id_for(filename)

    existing = store.get_by_version(doc_version)
    if existing is not None:
        # Idempotent: identical bytes → same version, already parsed and stored.
        log.info("ingest_idempotent_hit", doc_version=doc_version, filename=filename)
        return doc_version, existing

    # A newly-registered version must never serve retrieval results computed
    # against a prior index for the same version token (there should be none, but
    # this guarantees a new version starts with a clean retrieval cache scope).
    invalidate_doc_version(doc_version)

    # Honor Settings.primary_parser in the REAL path (not only when a parser is
    # passed in tests): "auto" content-detects, "html"/"text" force a parser, and a
    # live-OCR key ("mistral"/"docling") raises ParserNotImplementedError until its
    # adapter lands — so config selection is live in production.
    chosen = parser or get_parser(filename, raw, settings=cfg)
    # Content-addressed parse cache (Milestone 7.2): keyed by (parser, content
    # hash). Identical bytes + same parser reuse the parsed artifact without a
    # re-parse (belt-and-braces alongside the store-level idempotency, and the
    # reuse path when a store miss coincides with a warm cache).
    parsed = cast(
        ParsedDocument,
        cached_parse(
            raw,
            parser_name=chosen.name,
            compute=lambda: chosen.parse(
                raw, doc_id=doc_id, doc_version=doc_version, filename=filename
            ),
        ),
    )

    # MANDATORY Parse QA gate — runs after parsing and BEFORE anything is indexed.
    # A wrong number from a mis-parsed cell is worse than "I don't know".
    qa_report = run_parse_qa(parsed, confidence_floor=cfg.parse_qa_confidence_floor)
    # A version is marked needs-review when the gate hard-fails under the block-on-
    # fail policy, OR whenever any page carries a review flag (warnings). The flag
    # is conservative: it never silently indexes a hard-failed parse.
    hard_block = (not qa_report.passed) and cfg.parse_qa_block_on_fail
    needs_review = hard_block or qa_report.needs_review
    # HARD gate: a version that hard-failed under the block-on-fail policy is NOT
    # indexable. The indexing entrypoint refuses it (guard_indexable), so the gate
    # actually blocks indexing rather than blocking only by accident. Warnings
    # (needs_review without a hard fail) do NOT block indexing.
    indexable = not hard_block

    stored = StoredDocument(
        doc_id=doc_id,
        doc_version=doc_version,
        filename=filename,
        parser=chosen.name,
        total_pages=parsed.total_pages,
        raw=raw,
        parsed=parsed,
        parse_qa_report=qa_report,
        needs_review=needs_review,
        indexable=indexable,
        metadata={
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "parse_qa_passed": str(qa_report.passed),
            "parse_qa_needs_review": str(needs_review),
            "indexable": str(indexable),
        },
    )
    store.put(stored)
    if not qa_report.passed:
        log.warning(
            "ingest_parse_qa_failed",
            doc_id=doc_id,
            doc_version=doc_version,
            errors=len(qa_report.error_issues),
            blocked=hard_block,
        )
    log.info(
        "ingest_done",
        doc_id=doc_id,
        doc_version=doc_version,
        parser=chosen.name,
        total_pages=parsed.total_pages,
        parse_qa_passed=qa_report.passed,
        needs_review=needs_review,
        filename=filename,
    )
    return doc_version, stored


__all__ = ["ingest_document"]
