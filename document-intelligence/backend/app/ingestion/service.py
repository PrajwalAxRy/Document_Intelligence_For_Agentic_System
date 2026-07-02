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
from app.core.logging import get_logger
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
) -> tuple[str, StoredDocument]:
    """Parse, version, and persist a document; idempotent on identical bytes.

    Args:
        raw: The raw document bytes (HTML or text for the offline path).
        filename: Original filename — drives parser selection and the logical
            ``doc_id``.
        store: The :class:`DocumentStore` to persist into (injected).
        parser: Optional explicit parser; defaults to :func:`get_parser`
            (HTML/text auto-detect). Live-OCR parsers pass through here later.

    Returns:
        ``(doc_version, stored)`` — the content-addressed version and the stored
        record (raw + parsed document + page count).
    """
    if not raw:
        raise ValueError("cannot ingest empty document bytes")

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

    chosen = parser or get_parser(filename, raw)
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

    stored = StoredDocument(
        doc_id=doc_id,
        doc_version=doc_version,
        filename=filename,
        parser=chosen.name,
        total_pages=parsed.total_pages,
        raw=raw,
        parsed=parsed,
        metadata={"content_sha256": hashlib.sha256(raw).hexdigest()},
    )
    store.put(stored)
    log.info(
        "ingest_done",
        doc_id=doc_id,
        doc_version=doc_version,
        parser=chosen.name,
        total_pages=parsed.total_pages,
        filename=filename,
    )
    return doc_version, stored


__all__ = ["ingest_document"]
