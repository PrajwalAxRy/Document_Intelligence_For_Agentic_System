"""Seed script — ingest → parse → chunk → index → ready-to-query (Milestone 5.4).

Runs the offline ingestion path end-to-end against the in-repo sample RHP and,
when a Qdrant instance and embedding key are available, indexes the resulting
chunks so the deployed stack is immediately queryable. It is written to run in a
*partial* environment: missing Qdrant or a missing embeddings key does not crash
the seed — it completes the ingest/parse/chunk stages, clearly reports what was
and was not done, and exits with a distinct status so an operator (or compose)
knows the difference between "fully seeded" and "ingested-but-not-indexed".

Idempotency
-----------
- Ingestion is content-addressed, so re-running never duplicates a version.
- Indexing skips a ``doc_version`` whose chunks are already present in Qdrant.
Re-running the script on an unchanged document is therefore a cheap no-op.

Usage
-----
    # From the backend package root (or inside the backend container):
    python scripts/seed.py                       # seed the bundled sample doc
    python scripts/seed.py --doc /path/to/rhp.html
    python scripts/seed.py --skip-index          # ingest/parse/chunk only

Exit codes
----------
    0  fully seeded (indexed) OR indexing intentionally skipped/unavailable but
       ingest+chunk succeeded — the system is at least ready for offline tools.
    2  a hard failure (document unreadable, parse/chunk error).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# Make `app` importable when run as a bare script (`python scripts/seed.py`)
# from the backend root, mirroring how the container invokes it.
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from app.chunking.chunker import chunk_document  # noqa: E402
from app.core.logging import get_logger  # noqa: E402
from app.ingestion.service import ingest_document  # noqa: E402
from app.ingestion.store import InMemoryDocumentStore, StoredDocument  # noqa: E402
from app.models.chunks import Chunk  # noqa: E402
from app.structure.tree import build_tree  # noqa: E402

log = get_logger(__name__)

# The bundled sample lives under the repo's eval/sample_docs (two levels above
# the backend package root: <repo>/backend and <repo>/eval are siblings).
_DEFAULT_DOC = _BACKEND_ROOT.parent / "eval" / "sample_docs" / "tiger.html"


@dataclass
class SeedResult:
    """Outcome of a seed run — enough for an operator to see exactly what ran."""

    doc_id: str
    doc_version: str
    total_pages: int
    chunk_count: int
    indexed: int | None  # None = indexing not attempted; int = points upserted
    index_note: str


def seed(doc_path: Path, *, skip_index: bool = False) -> SeedResult:
    """Ingest, parse, chunk, and (best-effort) index one document.

    Raises:
        FileNotFoundError / ValueError: on an unreadable or empty document — a
            hard failure the caller surfaces as a non-zero exit.
    """
    raw = doc_path.read_bytes()

    store = InMemoryDocumentStore()
    _, stored = ingest_document(raw, doc_path.name, store)
    log.info(
        "seed_ingested",
        doc_id=stored.doc_id,
        doc_version=stored.doc_version,
        total_pages=stored.total_pages,
    )

    chunks = _build_chunks(stored)
    log.info("seed_chunked", doc_version=stored.doc_version, chunk_count=len(chunks))

    indexed, note = _maybe_index(chunks, stored, skip_index=skip_index)

    return SeedResult(
        doc_id=stored.doc_id,
        doc_version=stored.doc_version,
        total_pages=stored.total_pages,
        chunk_count=len(chunks),
        indexed=indexed,
        index_note=note,
    )


def _build_chunks(stored: StoredDocument) -> list[Chunk]:
    """Structure tree → structure-aware chunks for the stored version."""
    tree = build_tree(stored.parsed)
    chunks, _ = chunk_document(stored.parsed, tree)
    return chunks


def _maybe_index(
    chunks: list[Chunk], stored: StoredDocument, *, skip_index: bool
) -> tuple[int | None, str]:
    """Index into Qdrant when reachable + an embeddings key exists; else degrade.

    Returns ``(points_upserted_or_None, human_note)``. Any infrastructure gap
    (no Qdrant, no key, network error) is reported as a note and treated as a
    soft outcome — the seed still succeeds so offline tools remain usable.

    ``stored`` is passed to :func:`index_chunks` so the mandatory Parse QA gate is
    ENFORCED on the real seeding path: a hard-parse-QA-failed version
    (``indexable=False``) raises :class:`ParseGateBlockedError` and is never
    embedded/upserted.
    """
    if skip_index:
        return None, "indexing skipped (--skip-index)"
    if not chunks:
        return None, "indexing skipped (no chunks produced)"

    # Import inside the function so the ingest/chunk path never hard-depends on
    # the vector stack — the script must run where qdrant-client is present but
    # no server is up.
    try:
        from app.core.config import get_settings
        from app.indexing.qdrant import ParseGateBlockedError, index_chunks
    except Exception as exc:  # pragma: no cover - import-time env issues
        return None, f"indexing unavailable (import error: {exc})"

    settings = get_settings()

    if not _embeddings_key_present(settings):
        return None, (
            "indexing skipped: no embeddings API key configured "
            f"(provider={settings.embedding_provider}). Ingest+chunk complete; "
            "set the key and re-run to index."
        )

    try:
        upserted = index_chunks(chunks, stored, settings=settings)
    except ParseGateBlockedError:
        # A hard Parse-QA failure is NOT an infrastructure gap: it means the parse
        # is untrustworthy and must never be indexed. Surface it as a hard failure
        # so the operator resolves the parse rather than silently shipping it.
        raise
    except Exception as exc:
        # Connection refused / collection error / auth — never fatal for the seed.
        return None, (
            f"indexing skipped: Qdrant unreachable or index error at "
            f"{settings.qdrant_url} ({exc}). Ingest+chunk complete; start Qdrant "
            "and re-run to index."
        )
    return upserted, f"indexed {upserted} points into '{settings.qdrant_collection}'"


def _embeddings_key_present(settings: object) -> bool:
    """Whether the configured embedding provider has a usable API key."""
    provider = str(getattr(settings, "embedding_provider", ""))
    if provider.endswith("openai"):
        return bool(getattr(settings, "openai_api_key", ""))
    if provider.endswith("voyageai"):
        return bool(getattr(settings, "voyageai_api_key", ""))
    return False


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seed the RHP Document Intelligence stack.")
    parser.add_argument(
        "--doc",
        type=Path,
        default=_DEFAULT_DOC,
        help=f"Path to the document to seed (default: {_DEFAULT_DOC}).",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Ingest/parse/chunk only; do not touch Qdrant.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    doc_path: Path = args.doc

    if not doc_path.exists():
        print(f"[seed] ERROR: document not found: {doc_path}", file=sys.stderr)
        return 2

    from app.indexing.qdrant import ParseGateBlockedError

    try:
        result = seed(doc_path, skip_index=args.skip_index)
    except ParseGateBlockedError as exc:
        print(
            f"[seed] ERROR: Parse QA gate blocked indexing: {exc}",
            file=sys.stderr,
        )
        return 2
    except (ValueError, OSError) as exc:
        print(f"[seed] ERROR: {exc}", file=sys.stderr)
        return 2

    print("[seed] done")
    print(f"       doc_id       : {result.doc_id}")
    print(f"       doc_version  : {result.doc_version}")
    print(f"       total_pages  : {result.total_pages}")
    print(f"       chunks       : {result.chunk_count}")
    print(f"       index        : {result.index_note}")
    if result.indexed is None:
        print(
            "[seed] NOTE: the document is ingested and chunked but not indexed. "
            "Vector retrieval is unavailable until Qdrant + an embeddings key are "
            "present and the seed is re-run."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
