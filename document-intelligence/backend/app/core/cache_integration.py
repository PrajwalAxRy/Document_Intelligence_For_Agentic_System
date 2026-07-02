"""Caching wrappers for the expensive artifacts (Milestone 7.2).

Thin, opt-in wrappers around the four costly computations the plan names —
**parse, embed, summaries, retrieval** — so a repeat call on unchanged inputs is
served from the content-addressed :mod:`app.core.cache` without recomputation.

Why wrappers (not edits to the callees)
---------------------------------------
The milestone requires *not* changing the public function signatures in a breaking
way. Each wrapper therefore:
  - builds a content-addressed key from the *semantically-relevant* inputs,
  - returns the cached value on a hit,
  - otherwise calls the underlying compute function (injectable, so tests can spy
    on it and assert it ran exactly once), stores the result, and returns it.
Every wrapper is a no-op passthrough when ``Settings.cache_enabled`` is ``False``:
it always recomputes and never touches the cache — the reference behaviour.

Provenance is preserved: the wrappers cache the full provenance-bearing objects
(``ParsedDocument``, embeddings-with-order, ``HierarchicalSummaryStore`` /
``ExecutiveSummary``, ``list[SearchResult]``) — never stripped text.
"""

from __future__ import annotations

from collections.abc import Callable

from app.core.cache import (
    _MISS,
    Cache,
    cache_enabled,
    get_cache,
    hash_bytes,
    hash_text,
    make_key,
    normalize_text,
)
from app.core.config import Settings, get_settings
from app.core.llm import Embedding
from app.core.logging import get_logger

log = get_logger(__name__)


def _resolve(cache: Cache | None, settings: Settings | None) -> tuple[Cache, Settings]:
    cfg = settings or get_settings()
    return (cache or get_cache(cfg), cfg)


# ── Parse cache ───────────────────────────────────────────────────────────────
# Keyed by (parser, content hash). The ingest path already content-addresses the
# document version off the raw bytes, so the parse for identical bytes + the same
# parser is stable and safe to reuse.


def cached_parse(
    raw: bytes,
    *,
    parser_name: str,
    compute: Callable[[], object],
    scope: str | None = None,
    cache: Cache | None = None,
    settings: Settings | None = None,
) -> object:
    """Return a cached ``ParsedDocument`` for ``(parser_name, content-hash)``.

    ``compute`` performs the real parse on a miss (kept as a zero-arg callable so
    the caller decides exactly how to invoke its parser). ``scope`` defaults to the
    content hash so a parse entry is naturally scoped to its content.
    """
    cache_obj, cfg = _resolve(cache, settings)
    if not cache_enabled(cfg):
        return compute()
    content_hash = hash_bytes(raw)
    key = make_key("parse", scope or content_hash, parser_name, content_hash)
    hit = cache_obj.get(key, _MISS)
    if hit is not _MISS:
        log.debug("cache_hit", namespace="parse", parser=parser_name)
        return hit
    value = compute()
    cache_obj.set(key, value)
    return value


# ── Embedding cache ───────────────────────────────────────────────────────────
# Keyed by (model, normalized text) per text. A batch is resolved text-by-text so
# a partially-overlapping batch reuses previously-embedded strings and only the
# genuinely new texts are recomputed.


def cached_embed(
    texts: list[str],
    *,
    model: str,
    compute: Callable[[list[str]], list[Embedding]],
    cache: Cache | None = None,
    settings: Settings | None = None,
) -> list[Embedding]:
    """Embed ``texts`` with per-text caching keyed by ``(model, normalized text)``.

    ``compute`` is called with **only the uncached texts** (possibly empty) and
    must return one vector per input text, in order. This means a fully-cached
    batch never calls ``compute`` at all, and a partially-cached batch calls it
    once with just the misses — which the hit/miss test asserts by spying on
    ``compute``.
    """
    cache_obj, cfg = _resolve(cache, settings)
    if not cache_enabled(cfg):
        return compute(texts)

    keys = [make_key("embed", model, normalize_text(t)) for t in texts]
    results: list[Embedding | None] = [None] * len(texts)
    missing_idx: list[int] = []
    for i, key in enumerate(keys):
        hit = cache_obj.get(key, _MISS)
        if hit is _MISS:
            missing_idx.append(i)
        else:
            results[i] = hit

    if missing_idx:
        missing_texts = [texts[i] for i in missing_idx]
        computed = compute(missing_texts)
        if len(computed) != len(missing_texts):
            raise ValueError(
                f"embed compute returned {len(computed)} vectors for " f"{len(missing_texts)} texts"
            )
        for pos, i in enumerate(missing_idx):
            results[i] = computed[pos]
            cache_obj.set(keys[i], computed[pos])

    # Every slot is filled: cached hits + freshly computed misses.
    return [r for r in results if r is not None]


# ── Summary cache ─────────────────────────────────────────────────────────────
# Keyed by (model, node/doc content hash). The "content hash" is supplied by the
# caller (a hash of the source text/summaries the summary is derived from) so the
# summary is reused only while its underlying content is unchanged.


def cached_summary(
    *,
    model: str,
    content_hash: str,
    compute: Callable[[], object],
    scope: str | None = None,
    cache: Cache | None = None,
    settings: Settings | None = None,
) -> object:
    """Return a cached summary object for ``(model, content_hash)``.

    ``compute`` runs the real (LLM-backed) summary generation on a miss. ``scope``
    defaults to ``content_hash``; pass the ``doc_version`` when the summary should
    be invalidated with the document version.
    """
    cache_obj, cfg = _resolve(cache, settings)
    if not cache_enabled(cfg):
        return compute()
    key = make_key("summary", scope or content_hash, model, content_hash)
    hit = cache_obj.get(key, _MISS)
    if hit is not _MISS:
        log.debug("cache_hit", namespace="summary", model=model)
        return hit
    value = compute()
    cache_obj.set(key, value)
    return value


# ── Retrieval cache ───────────────────────────────────────────────────────────
# Keyed by (doc_version, normalized query, top_k, rerank, expand). The scope is
# the doc_version so a version change misses and ``invalidate(doc_version)`` drops
# exactly that version's cached results — a new version never serves stale hits.


def cached_retrieve(
    query: str,
    doc_version: str,
    *,
    top_k: int,
    rerank: bool,
    expand: bool,
    compute: Callable[[], object],
    cache: Cache | None = None,
    settings: Settings | None = None,
) -> object:
    """Return cached retrieval results for the query configuration.

    The key includes every parameter that changes the result set
    (``doc_version``, normalized ``query``, ``top_k``, ``rerank``, ``expand``) so
    two genuinely different queries never collide, while an identical repeat is
    served from cache. ``compute`` runs the real hybrid retrieval on a miss.
    """
    cache_obj, cfg = _resolve(cache, settings)
    if not cache_enabled(cfg):
        return compute()
    key = make_key(
        "retrieval",
        doc_version,
        normalize_text(query),
        int(top_k),
        bool(rerank),
        bool(expand),
    )
    hit = cache_obj.get(key, _MISS)
    if hit is not _MISS:
        log.debug("cache_hit", namespace="retrieval", doc_version=doc_version)
        return hit
    value = compute()
    cache_obj.set(key, value)
    return value


def invalidate_doc_version(
    doc_version: str,
    *,
    cache: Cache | None = None,
    settings: Settings | None = None,
) -> int:
    """Drop every cached retrieval result for ``doc_version``.

    Wire this into the ingest / reindex path: when a new document version is
    registered (or an existing one reindexed), call this so a subsequent query on
    that version never returns results computed against a prior index. Returns the
    number of dropped entries.
    """
    cache_obj, cfg = _resolve(cache, settings)
    if not cache_enabled(cfg):
        return 0
    return cache_obj.invalidate(doc_version)


def content_hash_of(*parts: str) -> str:
    """Stable content hash over one or more text parts (for summary keying)."""
    return hash_text("\x00".join(parts))


__all__ = [
    "cached_parse",
    "cached_embed",
    "cached_summary",
    "cached_retrieve",
    "invalidate_doc_version",
    "content_hash_of",
]
