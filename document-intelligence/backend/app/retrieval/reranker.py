"""Cross-encoder reranker — Cohere Rerank (config-driven model, default
``rerank-english-v3.0``) behind a swappable interface (Milestone 3.4).

The Reranker protocol defines the interface; CohereReranker is the default implementation.
Swapping to a different reranker is a single-line config change — any callable that
satisfies the protocol will work.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.retrieval import SearchResult

log = get_logger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Protocol for all reranker implementations."""

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_n: int,
    ) -> list[SearchResult]:
        """Re-order results by cross-encoder relevance score.

        Must return at most top_n items, labelled source='reranked', with
        updated score and rank fields.  Provenance metadata is preserved.
        """
        ...


class CohereReranker:
    """Cohere Rerank adapter (default model ``rerank-english-v3.0``, config-driven
    via ``cohere_rerank_model``; swappable via the Reranker protocol)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._cfg = settings or get_settings()

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_n: int,
    ) -> list[SearchResult]:
        if not results:
            return []

        import cohere

        client = cohere.Client(api_key=self._cfg.cohere_api_key)
        documents = [r.text for r in results]

        response = client.rerank(
            model=self._cfg.cohere_rerank_model,
            query=query,
            documents=documents,
            top_n=min(top_n, len(results)),
        )

        reranked: list[SearchResult] = []
        for new_rank, hit in enumerate(response.results, start=1):
            base = results[hit.index]
            reranked.append(
                base.model_copy(
                    update={
                        "score": float(hit.relevance_score),
                        "rank": new_rank,
                        "source": "reranked",
                    }
                )
            )

        log.debug(
            "cohere_rerank",
            query_len=len(query),
            input=len(results),
            output=len(reranked),
        )
        return reranked


def resolve_reranker_by_name(name: str, settings: Settings | None = None) -> Reranker:
    """Resolve a reranker implementation by config name (swappable seam).

    Parity with the parser / web-provider seams: the implementation is selected
    by ``reranker_provider`` name. "cohere" returns the Cohere Rerank adapter;
    an unknown/unimplemented name is refused loudly (rather than silently falling
    back to a default) so a misconfiguration surfaces at wiring time.
    """
    if name == "cohere":
        return CohereReranker(settings=settings)
    raise ValueError(
        f"reranker_provider={name!r} is unknown/unimplemented. Configure a "
        "supported reranker (currently only 'cohere')."
    )


def get_default_reranker(settings: Settings | None = None) -> Reranker:
    cfg = settings or get_settings()
    return resolve_reranker_by_name(cfg.reranker_provider, settings=cfg)
