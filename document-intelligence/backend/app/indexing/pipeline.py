"""Embedding pipeline — batched, retry-guarded embedding for indexing (Milestone 3.1)."""

from __future__ import annotations

import time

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
) -> list[Embedding]:
    """Embed a list of raw strings in batches with retry logic."""
    all_embeddings: list[Embedding] = []

    for batch_start in range(0, len(texts), batch_size):
        batch = texts[batch_start : batch_start + batch_size]
        batch_embeddings = _embed_with_retry(batch, model=model)
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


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
