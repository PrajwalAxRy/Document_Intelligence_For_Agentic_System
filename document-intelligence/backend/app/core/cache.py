"""Content-addressed caching layer (Milestone 7.2).

Caches the four expensive artifacts the plan names — **parses, embeddings,
summaries, and repeated retrievals** — so a repeat call on unchanged inputs
returns the stored value without recomputation. The goal is cost + reproducibility
(quality > latency > cost): a re-ingest or a re-query of an unchanged document must
never re-parse / re-embed / re-run the LLM or the vector search.

Design
------
- **Content-addressed keys.** Every cache key is a deterministic hash of the
  *semantically-relevant* inputs (see :func:`make_key`), so identical inputs always
  resolve to the same entry and distinct inputs never collide in practice:
    - embeddings  → (model, normalized text)
    - parses      → (parser, content hash)
    - summaries   → (model, node/doc content hash)
    - retrieval   → (doc_version, normalized query, top_k, rerank, expand)
- **Swappable backend behind a Protocol.** :class:`Cache` is the contract; two
  dependency-light impls ship — :class:`InMemoryCache` (a process dict) and
  :class:`DiskCache` (content-addressed files). A ``RedisCache`` is a documented
  future impl that need only satisfy the same Protocol — it is intentionally not
  built here.
- **Provenance preserved.** We cache the *full* provenance-bearing objects
  (Pydantic ``SearchResult`` / ``Summary`` / ``ParsedDocument`` etc.), never
  stripped text. The disk backend uses :mod:`pickle` precisely so these objects
  round-trip byte-for-byte without a lossy hand-rolled schema.
- **Opt-in, easy to disable.** Caching is applied via thin wrappers
  (:mod:`app.core.cache_integration`) that are no-ops when
  ``Settings.cache_enabled`` is ``False`` — the public function signatures do not
  change and the uncached path stays the reference behaviour.
- **Invalidation.** Keys carry a *namespace* (e.g. ``"retrieval"``) and a *scope*
  token (e.g. the ``doc_version``). :meth:`Cache.invalidate` drops every entry for
  a scope, so registering a new document version conceptually calls
  ``invalidate(new_version)`` and a stale version's entries are never served for
  the new one.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import threading
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

log = get_logger(__name__)


# ── Key construction ──────────────────────────────────────────────────────────

_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Canonicalise text for keying: collapse whitespace, strip, lowercase.

    Used for both embeddings (per-text) and retrieval queries so that trivially
    different spellings of the *same* request (extra spaces, casing) hit the same
    cache entry. Semantic content is unchanged; this only removes noise that must
    not force a recompute.
    """
    return _WS_RE.sub(" ", text.strip()).lower()


def hash_text(text: str) -> str:
    """Stable SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_bytes(raw: bytes) -> str:
    """Stable SHA-256 hex digest of raw bytes (e.g. a document's content)."""
    return hashlib.sha256(raw).hexdigest()


def make_key(namespace: str, scope: str, *parts: Any) -> str:
    """Build a deterministic, content-addressed cache key.

    Args:
        namespace: Logical cache family — ``"parse"`` | ``"embed"`` |
            ``"summary"`` | ``"retrieval"``. Keeps families separate and makes
            keys legible in the disk backend.
        scope: Invalidation scope token. For retrieval this is the ``doc_version``
            so a version change can drop exactly that version's entries; for other
            families use the natural scope (parser name, embedding model, ...).
        *parts: The remaining semantically-relevant inputs. Each is serialised
            deterministically (``sort_keys`` for dicts) before hashing so
            identical inputs → identical key regardless of dict ordering.

    Returns:
        A key of the form ``"{namespace}:{scope}:{sha256-hex}"``.
    """
    payload = json.dumps(
        [scope, *parts],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{namespace}:{scope}:{digest}"


# ── Cache protocol ────────────────────────────────────────────────────────────

_MISS = object()  # sentinel distinguishing "absent" from a stored ``None``


@runtime_checkable
class Cache(Protocol):
    """Swappable content-addressed cache contract.

    Implementations must treat ``None`` as a legitimate stored value (use
    :meth:`get`'s ``default`` sentinel to detect a miss) and must key
    invalidation on the ``scope`` embedded in keys built by :func:`make_key`.
    """

    def get(self, key: str, default: Any = _MISS) -> Any:
        """Return the stored value for ``key`` or ``default`` on a miss."""
        ...

    def set(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key`` (overwriting any prior entry)."""
        ...

    def invalidate(self, scope: str) -> int:
        """Drop every entry whose key belongs to ``scope``. Returns the count."""
        ...

    def clear(self) -> None:
        """Drop all entries (primarily for tests)."""
        ...


def _scope_of(key: str) -> str | None:
    """Extract the scope segment from a ``namespace:scope:digest`` key."""
    parts = key.split(":", 2)
    if len(parts) < 3:
        return None
    return parts[1]


# ── In-memory backend ─────────────────────────────────────────────────────────


class InMemoryCache:
    """Process-local, thread-safe dict cache. Values stored by reference.

    Fast and dependency-free; cleared on restart and not shared across processes.
    Because values are held by reference, cached provenance-bearing objects are
    returned as-is — callers must treat them as read-only (the wrappers do).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, Any] = {}

    def get(self, key: str, default: Any = _MISS) -> Any:
        with self._lock:
            return self._store.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = value

    def invalidate(self, scope: str) -> int:
        with self._lock:
            doomed = [k for k in self._store if _scope_of(k) == scope]
            for k in doomed:
                del self._store[k]
        if doomed:
            log.info("cache_invalidate", backend="memory", scope=scope, dropped=len(doomed))
        return len(doomed)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


# ── Disk backend ──────────────────────────────────────────────────────────────


class DiskCache:
    """Content-addressed file cache under ``root`` (survives restarts).

    Each entry is a single ``<sha256-of-key>.pkl`` file holding a small envelope
    ``{"key": <full key>, "value": <object>}`` pickled together. The envelope
    records the full key so invalidation-by-scope works without a separate index,
    and so a hash collision (astronomically unlikely with SHA-256) would surface
    as a key mismatch rather than a silent wrong hit.

    Pickle (not JSON) is used deliberately: the cached artifacts are Pydantic
    models carrying provenance (``ParsedDocument``, ``SearchResult``,
    ``Summary`` ...). Pickle round-trips them exactly, so a value survives a fresh
    :class:`DiskCache` instance pointed at the same directory (the content-addressed
    key is stable across instances).
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._lock = threading.Lock()
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # File name is the hash of the *full* key so it is filesystem-safe and
        # fixed-length regardless of the (possibly long) logical key.
        return self._root / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.pkl"

    def get(self, key: str, default: Any = _MISS) -> Any:
        path = self._path(key)
        with self._lock:
            if not path.exists():
                return default
            try:
                with path.open("rb") as fh:
                    envelope = pickle.load(fh)
            except (OSError, pickle.UnpicklingError, EOFError) as exc:
                log.warning("cache_read_failed", backend="disk", key=key, error=str(exc))
                return default
        # Guard against the (near-impossible) hash collision: only serve on an
        # exact key match.
        if not isinstance(envelope, dict) or envelope.get("key") != key:
            return default
        return envelope.get("value", default)

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        envelope = {"key": key, "value": value}
        with self._lock:
            tmp = path.with_suffix(".pkl.tmp")
            with tmp.open("wb") as fh:
                pickle.dump(envelope, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)  # atomic on the same filesystem

    def invalidate(self, scope: str) -> int:
        dropped = 0
        with self._lock:
            for path in self._root.glob("*.pkl"):
                try:
                    with path.open("rb") as fh:
                        envelope = pickle.load(fh)
                except (OSError, pickle.UnpicklingError, EOFError):
                    continue
                key = envelope.get("key") if isinstance(envelope, dict) else None
                if isinstance(key, str) and _scope_of(key) == scope:
                    try:
                        path.unlink()
                        dropped += 1
                    except OSError:  # pragma: no cover - defensive
                        continue
        if dropped:
            log.info("cache_invalidate", backend="disk", scope=scope, dropped=dropped)
        return dropped

    def clear(self) -> None:
        with self._lock:
            for path in self._root.glob("*.pkl"):
                try:
                    path.unlink()
                except OSError:  # pragma: no cover - defensive
                    continue


# ── Backend construction + process singleton ──────────────────────────────────


def build_cache(settings: Settings | None = None) -> Cache:
    """Construct a :class:`Cache` from config (``cache_backend`` / ``cache_dir``).

    Unknown backends fall back to in-memory with a warning rather than failing —
    caching is an optimisation, never a correctness dependency.
    """
    cfg = settings or get_settings()
    backend = cfg.cache_backend.lower()
    if backend == "disk":
        return DiskCache(cfg.cache_dir)
    if backend != "memory":
        log.warning("cache_backend_unknown", backend=cfg.cache_backend, fallback="memory")
    return InMemoryCache()


_CACHE: Cache | None = None
_CACHE_LOCK = threading.Lock()


def get_cache(settings: Settings | None = None) -> Cache:
    """Return the process-wide cache singleton (built lazily from config)."""
    global _CACHE
    if _CACHE is None:
        with _CACHE_LOCK:
            if _CACHE is None:
                _CACHE = build_cache(settings)
    return _CACHE


def set_cache(cache: Cache | None) -> None:
    """Override (or reset with ``None``) the process-wide cache. For tests/wiring."""
    global _CACHE
    with _CACHE_LOCK:
        _CACHE = cache


def cache_enabled(settings: Settings | None = None) -> bool:
    """Whether caching is on for this process (``Settings.cache_enabled``)."""
    cfg = settings or get_settings()
    return cfg.cache_enabled


__all__ = [
    "Cache",
    "InMemoryCache",
    "DiskCache",
    "make_key",
    "normalize_text",
    "hash_text",
    "hash_bytes",
    "build_cache",
    "get_cache",
    "set_cache",
    "cache_enabled",
]
