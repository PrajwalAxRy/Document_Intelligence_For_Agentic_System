"""Component-level eval metrics (Milestone 6.1).

This module computes RAGAS-style *generation* metrics — faithfulness, answer
relevance, context precision, context recall — plus **citation correctness**,
and it attributes each item's failure to either the *retrieval* stage or the
*generation* stage so the two never get conflated in the report.

Two scorers sit behind the :class:`MetricScorer` interface:

* :class:`DeterministicScorer` — the default. Reference-based and fully hermetic:
  it compares the predicted answer / cited spans / retrieved context against the
  gold :class:`~app.models.eval.GoldenItem` using token-overlap and span
  matching. No LLM, no network, no keys. This is what CI and the unit tests use.

* :class:`RagasScorer` — optional. Only usable when the ``ragas`` package is
  installed *and* an LLM key is present (see ``[project.optional-dependencies]
  eval-ragas`` in ``pyproject.toml``). It is imported lazily and is never a hard
  dependency; :func:`get_scorer` falls back to the deterministic scorer whenever
  RAGAS is unavailable, so the harness stays green in a lean/offline install.

Metric semantics (deterministic scorer)
---------------------------------------
All metrics are in ``[0, 1]``.

* **faithfulness** — fraction of the predicted answer's salient tokens that are
  supported by the retrieved context (or, absent context, the gold spans'
  excerpts). A wrong answer that invents content not in the evidence scores low.
* **answer_relevance** — token-overlap F1 between the predicted answer and the
  gold ``expected_answer`` (does the answer address the question as gold does).
* **context_precision** — fraction of retrieved spans that hit a gold page.
* **context_recall** — fraction of gold pages that were retrieved.
* **citation_correctness** — fraction of *cited* spans that resolve to a gold
  span (correct page, and section if the gold span names one). Retrieved-but-
  uncited answers score low here even when retrieval itself was perfect.

Failure attribution
-------------------
See :func:`attribute_failure`. Retrieval misses (a gold span was never
retrieved) are flagged as ``retrieval`` failures and are *not* also counted as
generation failures — the generator can't be blamed for evidence it never saw.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from app.core.logging import get_logger
from app.models.eval import (
    FailureMode,
    GenerationMetrics,
    GoldenItem,
    ItemResult,
    QuestionCategory,
    RetrievalMetrics,
    SourceSpan,
)

logger = get_logger(__name__)

# A generation is judged "good enough not to be a generation failure" when its
# answer relevance and faithfulness both clear this floor. Kept deliberately
# modest — the per-slice *quality gate* lives in docs/eval_thresholds.md; this is
# only the coarse pass/fail used for failure attribution.
_GEN_PASS_FAITHFULNESS = 0.5
_GEN_PASS_RELEVANCE = 0.5

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "this",
        "these",
        "those",
        "which",
        "what",
        "whats",
        "who",
        "whom",
        "whose",
        "how",
        "many",
        "much",
        "does",
        "do",
        "did",
        "not",
        "no",
        "than",
        "then",
        "their",
        "they",
        "them",
        "there",
        "here",
    ]
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?%?", re.IGNORECASE)


def _tokens(text: str | None) -> list[str]:
    """Lowercase content tokens; keeps numbers/percentages intact (e.g. ``54%``)."""
    if not text:
        return []
    raw = _TOKEN_RE.findall(text.lower())
    return [t for t in raw if t not in _STOPWORDS]


def _token_set(text: str | None) -> set[str]:
    return set(_tokens(text))


def _overlap_f1(pred: str | None, ref: str | None) -> float:
    """Token-overlap F1 between two strings (order-insensitive)."""
    p, r = _token_set(pred), _token_set(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    inter = len(p & r)
    if inter == 0:
        return 0.0
    precision = inter / len(p)
    recall = inter / len(r)
    return 2 * precision * recall / (precision + recall)


def _support_tokens(item: GoldenItem, retrieved_context: list[str] | None) -> set[str]:
    """Tokens the answer is *allowed* to draw on: retrieved context if present,
    else the gold spans' excerpts (so faithfulness is still checkable offline)."""
    if retrieved_context:
        joined = " ".join(retrieved_context)
        toks = _token_set(joined)
        if toks:
            return toks
    excerpts = " ".join(s.excerpt or "" for s in item.source_spans)
    return _token_set(excerpts)


# ── Span matching ──────────────────────────────────────────────────────────────


def _span_matches_gold(span: SourceSpan, gold: list[SourceSpan]) -> bool:
    """A span resolves to gold if some gold span shares its page and (when the
    gold span names a section) the same section, compared case-insensitively."""
    for g in gold:
        if span.page != g.page:
            continue
        if (
            g.section
            and span.section
            and _normalize_section(span.section) != _normalize_section(g.section)
        ):
            continue
        return True
    return False


def _normalize_section(section: str) -> str:
    return re.sub(r"\s+", " ", section.strip().lower())


def _gold_pages(item: GoldenItem) -> set[int]:
    return {s.page for s in item.source_spans}


def _retrieved_pages(spans: list[SourceSpan]) -> set[int]:
    return {s.page for s in spans}


# ── Scorer interface ────────────────────────────────────────────────────────────


class MetricScorer(ABC):
    """Scores one :class:`ItemResult` against its gold :class:`GoldenItem`.

    Implementations MUST be pure with respect to the passed arguments and MUST
    populate a :class:`GenerationMetrics` (retrieval metrics are computed
    separately by the harness, which owns the ranked results).
    """

    name: str

    @abstractmethod
    def score(
        self,
        item: GoldenItem,
        result: ItemResult,
        retrieved_context: list[str] | None = None,
    ) -> GenerationMetrics:  # pragma: no cover - interface
        ...


class DeterministicScorer(MetricScorer):
    """Hermetic, reference-based scorer used in CI and unit tests."""

    name = "deterministic"

    def score(
        self,
        item: GoldenItem,
        result: ItemResult,
        retrieved_context: list[str] | None = None,
    ) -> GenerationMetrics:
        is_abstain_gold = item.category == QuestionCategory.not_in_doc

        # not_in_doc: the only correct behaviour is to abstain. Score it on that
        # axis rather than on token overlap with a (non-existent) gold answer.
        if is_abstain_gold:
            correct = 1.0 if result.abstained else 0.0
            return GenerationMetrics(
                faithfulness=correct,
                answer_relevance=correct,
                citation_coverage=correct,
                citation_correctness=1.0 if result.abstained else 0.0,
                context_precision=None,
                context_recall=None,
            )

        # Abstaining on an answerable item is a full miss on generation axes.
        if result.abstained or result.predicted_answer is None:
            return GenerationMetrics(
                faithfulness=0.0,
                answer_relevance=0.0,
                citation_coverage=0.0,
                citation_correctness=0.0,
                context_precision=self._context_precision(item, result),
                context_recall=self._context_recall(item, result),
            )

        answer = result.predicted_answer
        support = _support_tokens(item, retrieved_context)
        answer_toks = _token_set(answer)

        faithfulness = len(answer_toks & support) / len(answer_toks) if answer_toks else 0.0
        relevance = _overlap_f1(answer, item.expected_answer)
        citation_coverage = 1.0 if result.cited_spans else 0.0
        citation_correctness = self._citation_correctness(item, result)

        return GenerationMetrics(
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(relevance, 4),
            citation_coverage=citation_coverage,
            citation_correctness=citation_correctness,
            context_precision=self._context_precision(item, result),
            context_recall=self._context_recall(item, result),
        )

    @staticmethod
    def _citation_correctness(item: GoldenItem, result: ItemResult) -> float:
        if not result.cited_spans:
            return 0.0
        good = sum(1 for c in result.cited_spans if _span_matches_gold(c, item.source_spans))
        return round(good / len(result.cited_spans), 4)

    @staticmethod
    def _context_precision(item: GoldenItem, result: ItemResult) -> float | None:
        if not result.retrieved_spans:
            return None
        gold = _gold_pages(item)
        if not gold:
            return None
        hits = sum(1 for s in result.retrieved_spans if s.page in gold)
        return round(hits / len(result.retrieved_spans), 4)

    @staticmethod
    def _context_recall(item: GoldenItem, result: ItemResult) -> float | None:
        gold = _gold_pages(item)
        if not gold:
            return None
        retrieved = _retrieved_pages(result.retrieved_spans)
        return round(len(gold & retrieved) / len(gold), 4)


class RagasScorer(MetricScorer):
    """Optional RAGAS-backed scorer. Lazily imports ``ragas``; requires an LLM key.

    Not used in CI. Enable by installing the optional extra and providing keys::

        uv pip install -e '.[eval-ragas]'
        export OPENAI_API_KEY=...      # RAGAS's default judge/embeddings
        python eval/run_eval.py --full --scorer ragas

    If ``ragas`` is missing or scoring raises, :func:`get_scorer` returns the
    deterministic scorer instead, so a lean install never breaks.
    """

    name = "ragas"

    def __init__(self) -> None:
        # Fail loudly at construction if ragas isn't installed, so get_scorer can
        # catch it and fall back deterministically.
        import ragas  # noqa: F401  (import-to-verify-availability)

    def score(
        self,
        item: GoldenItem,
        result: ItemResult,
        retrieved_context: list[str] | None = None,
    ) -> GenerationMetrics:  # pragma: no cover - requires ragas + live key
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )

        contexts = retrieved_context or [s.excerpt or "" for s in item.source_spans]
        ds = Dataset.from_dict(
            {
                "question": [item.question],
                "answer": [result.predicted_answer or ""],
                "contexts": [contexts],
                "ground_truth": [item.expected_answer],
            }
        )
        scores = evaluate(
            ds,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
        )
        df = scores.to_pandas()

        def _get(col: str) -> float | None:
            try:
                val = float(df[col].iloc[0])
            except (KeyError, ValueError, TypeError):
                return None
            return None if val != val else round(val, 4)  # NaN guard

        # Citation correctness is not a RAGAS metric — compute it deterministically
        # so it is always present regardless of scorer.
        cit = DeterministicScorer._citation_correctness(item, result)
        return GenerationMetrics(
            faithfulness=_get("faithfulness"),
            answer_relevance=_get("answer_relevancy"),
            context_precision=_get("context_precision"),
            context_recall=_get("context_recall"),
            citation_coverage=1.0 if result.cited_spans else 0.0,
            citation_correctness=cit,
        )


def get_scorer(name: str = "deterministic") -> MetricScorer:
    """Return the requested scorer, falling back to deterministic if RAGAS is
    unavailable. ``name`` is one of ``"deterministic"`` | ``"ragas"``."""
    if name == "ragas":
        try:
            return RagasScorer()
        except Exception as exc:  # ragas not installed, or import failed
            logger.warning(
                "ragas_scorer_unavailable_falling_back",
                error=str(exc),
            )
            return DeterministicScorer()
    return DeterministicScorer()


# ── Failure attribution ──────────────────────────────────────────────────────────


def retrieval_hit(item: GoldenItem, result: ItemResult) -> bool:
    """True when every gold page was retrieved (evidence reached the generator).

    Uses page-level recall == 1.0. Section is intentionally ignored here: a gold
    span's *page* being present means the evidence was available to read.
    """
    gold = _gold_pages(item)
    if not gold:
        # not_in_doc has no gold pages; retrieval can never "miss".
        return True
    retrieved = _retrieved_pages(result.retrieved_spans)
    return gold.issubset(retrieved)


def attribute_failure(
    item: GoldenItem, result: ItemResult, generation: GenerationMetrics
) -> FailureMode:
    """Classify an item into a single :class:`FailureMode`.

    Order matters:
      1. hard pipeline error → ``error``.
      2. not_in_doc: correct iff abstained, else ``abstention``.
      3. answerable but abstained → ``abstention``.
      4. a gold span was not retrieved → ``retrieval`` (never blame generation).
      5. retrieved but answer is wrong/unfaithful/uncited → ``generation``.
      6. otherwise → ``none`` (passed).
    """
    if result.error is not None:
        return FailureMode.error

    if item.category == QuestionCategory.not_in_doc:
        return FailureMode.none if result.abstained else FailureMode.abstention

    if result.abstained or result.predicted_answer is None:
        return FailureMode.abstention

    if not retrieval_hit(item, result):
        return FailureMode.retrieval

    faithful = (generation.faithfulness or 0.0) >= _GEN_PASS_FAITHFULNESS
    relevant = (generation.answer_relevance or 0.0) >= _GEN_PASS_RELEVANCE
    cited = (generation.citation_correctness or 0.0) > 0.0
    if faithful and relevant and cited:
        return FailureMode.none
    return FailureMode.generation


def score_item(
    item: GoldenItem,
    result: ItemResult,
    retrieved_context: list[str] | None = None,
    scorer: MetricScorer | None = None,
) -> ItemResult:
    """Populate ``result.generation`` and ``result.failure_mode`` in place-style.

    Returns a new :class:`ItemResult` (Pydantic copy) with generation metrics and
    the attributed failure mode filled in. Retrieval metrics already present on
    ``result`` are preserved.
    """
    scorer = scorer or DeterministicScorer()
    gen = scorer.score(item, result, retrieved_context=retrieved_context)
    mode = attribute_failure(item, result, gen)
    return result.model_copy(update={"generation": gen, "failure_mode": mode})


# ── Aggregation ──────────────────────────────────────────────────────────────────


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate_retrieval(results: list[ItemResult]) -> RetrievalMetrics:
    p = [r.retrieval.precision_at_k for r in results if r.retrieval.precision_at_k is not None]
    rc = [r.retrieval.recall_at_k for r in results if r.retrieval.recall_at_k is not None]
    m = [r.retrieval.mrr_at_k for r in results if r.retrieval.mrr_at_k is not None]
    return RetrievalMetrics(
        precision_at_k=_mean(p),
        recall_at_k=_mean(rc),
        mrr_at_k=_mean(m),
    )


def aggregate_generation(results: list[ItemResult]) -> GenerationMetrics:
    def col(attr: str) -> list[float]:
        return [
            getattr(r.generation, attr) for r in results if getattr(r.generation, attr) is not None
        ]

    return GenerationMetrics(
        faithfulness=_mean(col("faithfulness")),
        citation_coverage=_mean(col("citation_coverage")),
        answer_relevance=_mean(col("answer_relevance")),
        context_precision=_mean(col("context_precision")),
        context_recall=_mean(col("context_recall")),
        citation_correctness=_mean(col("citation_correctness")),
    )
