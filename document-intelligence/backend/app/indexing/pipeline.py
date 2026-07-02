"""Embedding pipeline — batched, retry-guarded embedding for indexing (Milestone 3.1)."""

from __future__ import annotations

import time

from app.core.cache_integration import cached_embed
from app.core.config import Settings, get_settings
from app.core.llm import Embedding, embed
from app.core.logging import get_logger
from app.models.chunks import Chunk

log = get_logger(__name__)

_DEFAULT_BATCH = 64
_MAX_RETRIES = 3
_RETRY_DELAY = 2.0  # seconds


def embed_chunks(
    chunks: list[Chunk],
    *,
    batch_size: int = _DEFAULT_BATCH,
    model: str | None = None,
) -> list[Embedding]:
    """Embed all chunks in batches with retry logic.

    Returns one embedding vector per chunk, preserving input order.
    """
    texts = [c.text for c in chunks]
    return embed_texts(texts, batch_size=batch_size, model=model)


def embed_texts(
    texts: list[str],
    *,
    batch_size: int = _DEFAULT_BATCH,
    model: str | None = None,
    settings: Settings | None = None,
) -> list[Embedding]:
    """Embed a list of raw strings in batches with retry logic.

    Content-addressed caching (Milestone 7.2) is applied per text: already-embedded
    strings are served from cache and only genuinely new texts are sent to the
    (batched, retry-guarded) embedding call. A no-op passthrough when
    ``cache_enabled`` is False.
    """
    cfg = settings or get_settings()
    effective_model = model or cfg.openai_embedding_model

    def _compute(missing: list[str]) -> list[Embedding]:
        # Only the cache misses reach the provider; still batched + retried.
        out: list[Embedding] = []
        for batch_start in range(0, len(missing), batch_size):
            batch = missing[batch_start : batch_start + batch_size]
            out.extend(_embed_with_retry(batch, model=model))
        return out

    return cached_embed(
        texts,
        model=effective_model,
        compute=_compute,
        settings=cfg,
    )


def _embed_with_retry(texts: list[str], *, model: str | None) -> list[Embedding]:
    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return embed(texts, model=model)
        except Exception as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                log.warning(
                    "embed_retry",
                    attempt=attempt,
                    error=str(exc),
                    batch_size=len(texts),
                )
                time.sleep(_RETRY_DELAY * attempt)
    raise RuntimeError(f"Embedding failed after {_MAX_RETRIES} retries: {last_exc}") from last_exc
