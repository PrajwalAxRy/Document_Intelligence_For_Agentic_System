"""Reciprocal Rank Fusion — combine multiple ranked result lists (Milestone 3.3).

RRF score for document d = Σ_list 1 / (k + rank_list(d))
where k=60 is the standard smoothing constant.

Results not present in a given list are simply omitted from its term — this is
equivalent to assigning them an infinite rank.
"""

from __future__ import annotations

from app.models.retrieval import SearchResult

_K = 60  # standard RRF smoothing constant


def rrf_fuse(
    result_lists: list[list[SearchResult]],
    top_k: int = 20,
    k: int = _K,
) -> list[SearchResult]:
    """Fuse ranked result lists via Reciprocal Rank Fusion.

    Args:
        result_lists: One list per retrieval source, each sorted best-first.
        top_k: Maximum number of results to return.
        k: RRF smoothing constant (default 60).

    Returns:
        Merged, deduplicated list sorted by descending RRF score, labelled
        source='hybrid'.  Provenance metadata is taken from the first list
        that contains the chunk.
    """
    scores: dict[str, float] = {}
    meta: dict[str, SearchResult] = {}

    for ranked_list in result_lists:
        for rank, result in enumerate(ranked_list, start=1):
            cid = result.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in meta:
                meta[cid] = result

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    output: list[SearchResult] = []
    for new_rank, (cid, rrf_score) in enumerate(fused, start=1):
        base = meta[cid]
        output.append(
            base.model_copy(update={"score": rrf_score, "rank": new_rank, "source": "hybrid"})
        )

    return output
