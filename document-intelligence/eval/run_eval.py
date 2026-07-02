#!/usr/bin/env python
"""Evaluation harness for the RHP Document Intelligence System.

Usage:
    python eval/run_eval.py --pipeline dummy
    python eval/run_eval.py --pipeline retrieval
    python eval/run_eval.py --pipeline retrieval --rerank on
    python eval/run_eval.py --pipeline agent
    python eval/run_eval.py --full
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent
_BACKEND = _REPO_ROOT / "backend"
_VENV_PYTHON_WIN = _BACKEND / ".venv" / "Scripts" / "python.exe"
_VENV_PYTHON_UNIX = _BACKEND / ".venv" / "bin" / "python"


# Re-launch under the backend venv if we're not already inside it
def _in_venv() -> bool:
    return hasattr(sys, "real_prefix") or (
        hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix
    )


if not _in_venv():
    venv_py = _VENV_PYTHON_WIN if _VENV_PYTHON_WIN.exists() else _VENV_PYTHON_UNIX
    if venv_py.exists():
        result = subprocess.run([str(venv_py), __file__] + sys.argv[1:])
        sys.exit(result.returncode)

# Make backend importable from repo root
sys.path.insert(0, str(_BACKEND))

from app.models.eval import (  # noqa: E402  (import after sys.path bootstrap, by design)
    EvalReport,
    GenerationMetrics,
    GoldenItem,
    GoldenSet,
    ItemResult,
    QuestionCategory,
    RetrievalMetrics,
    SourceSpan,
)

GOLDEN_DIR = Path(__file__).parent / "golden"
REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ── Pipeline callable protocol ────────────────────────────────────────────────
# A pipeline is any callable with signature:
#   (question: str, item: GoldenItem) -> ItemResult


def _dummy_pipeline(question: str, item: GoldenItem) -> ItemResult:
    """Stub pipeline: returns a fixed placeholder result for every item."""
    abstained = item.category == QuestionCategory.not_in_doc
    return ItemResult(
        item_id=item.id,
        category=item.category,
        predicted_answer="[dummy pipeline — no real answer]" if not abstained else None,
        abstained=abstained,
        retrieval=RetrievalMetrics(
            precision_at_k=None, recall_at_k=None, mrr_at_k=None
        ),
        generation=GenerationMetrics(faithfulness=None, citation_coverage=None),
    )


# ── Retrieval pipeline ────────────────────────────────────────────────────────


def _make_retrieval_pipeline(rerank: bool = False):  # type: ignore[no-untyped-def]
    """Build a retrieval pipeline function bound to the doc_version in the golden set.

    The pipeline requires:
      - A running Qdrant instance (dense search)
      - The BM25 index and chunk_map pre-built from the indexed document

    If Qdrant is unavailable, results fall back to BM25-only with a warning.
    """
    _state: dict[str, object] = {}  # lazy-initialised shared state

    def _init() -> bool:
        """Lazy-init: build BM25 index and chunk_map from the eval sample doc."""
        if _state.get("ready"):
            return True
        try:
            from app.retrieval.sparse import build_bm25_index

            sample_txt = Path(__file__).parent / "sample_docs" / "tiger.txt"
            if not sample_txt.exists():
                print(
                    "  [WARN] eval/sample_docs/tiger.txt not found — retrieval pipeline unavailable"
                )
                return False

            text = sample_txt.read_text(encoding="utf-8", errors="ignore")
            # Build a minimal chunk_map from the raw text (paragraph-split)
            from app.models.chunks import Chunk, ChunkMetadata, ChunkType

            paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
            chunks: list[Chunk] = []
            for i, para in enumerate(paragraphs):
                meta = ChunkMetadata(
                    doc_id="tiger",
                    doc_version="v1",
                    parser="text",
                    page_start=max(1, i // 3 + 1),
                    page_end=max(1, i // 3 + 1),
                    content_type=ChunkType.text,
                    char_count=len(para),
                )
                chunks.append(Chunk(chunk_id=f"p{i}", text=para, metadata=meta))

            idx = build_bm25_index(chunks)
            _state["bm25_index"] = idx
            _state["chunk_map"] = {c.chunk_id: c for c in chunks}
            _state["ready"] = True
            print(
                f"  [INFO] Retrieval pipeline ready — {len(chunks)} chunks from sample doc"
            )
            return True
        except Exception as exc:
            print(f"  [WARN] Could not initialise retrieval pipeline: {exc}")
            return False

    def _hit_pages(results: list) -> set[int]:  # type: ignore[type-arg]
        pages: set[int] = set()
        for r in results:
            for p in range(r.metadata.page_start, r.metadata.page_end + 1):
                pages.add(p)
        return pages

    def _retrieval_metrics(
        results: list, gold_spans: list[SourceSpan], k: int
    ) -> RetrievalMetrics:
        if not results or not gold_spans:
            return RetrievalMetrics()

        gold_pages: set[int] = {s.page for s in gold_spans}
        top_k = results[:k]
        hit_pages = _hit_pages(top_k)

        relevant_retrieved = len(gold_pages & hit_pages)
        precision = relevant_retrieved / k if k > 0 else 0.0
        recall = relevant_retrieved / len(gold_pages) if gold_pages else 0.0

        # MRR: rank of first relevant hit
        mrr = 0.0
        for rank, r in enumerate(results, start=1):
            if any(
                r.metadata.page_start <= s.page <= r.metadata.page_end
                for s in gold_spans
            ):
                mrr = 1.0 / rank
                break

        return RetrievalMetrics(
            precision_at_k=precision,
            recall_at_k=recall,
            mrr_at_k=mrr,
            k=k,
        )

    def pipeline(question: str, item: GoldenItem) -> ItemResult:
        if not _init():
            return ItemResult(
                item_id=item.id,
                category=item.category,
                error="retrieval pipeline not initialised",
            )

        from app.retrieval.retriever import retrieve

        try:
            results = retrieve(
                question,
                "v1",
                chunk_map=_state["chunk_map"],  # type: ignore[arg-type]
                bm25_index=_state["bm25_index"],  # type: ignore[arg-type]
                top_k=10,
                rerank=rerank,
                expand=False,  # expansion requires a full DocumentTree
            )
        except Exception as exc:
            return ItemResult(
                item_id=item.id,
                category=item.category,
                error=str(exc),
            )

        retrieved_spans = [
            SourceSpan(page=r.metadata.page_start, section=r.metadata.section)
            for r in results
        ]

        metrics = _retrieval_metrics(results, item.source_spans, k=5)

        return ItemResult(
            item_id=item.id,
            category=item.category,
            retrieved_spans=retrieved_spans,
            retrieval=metrics,
        )

    return pipeline


# ── Agent pipeline ────────────────────────────────────────────────────────────


def _make_agent_pipeline():  # type: ignore[no-untyped-def]
    """Build the Part B agent pipeline (Milestone 4.4), bound to the sample doc.

    Runs the full tool-calling agent end-to-end over an in-memory chunk_map + BM25
    index built from the sample document. Degrades gracefully with no live LLM key
    or Qdrant: the agent's tool loop catches an LLM failure and abstains, and dense
    search failures fall back to BM25 — so the harness always completes. Items that
    error are marked ``error``; abstentions are marked ``abstained`` (correct for
    not_in_doc items).
    """
    _state: dict[str, object] = {}

    def _init() -> bool:
        if _state.get("ready"):
            return True
        try:
            from app.core.config import get_settings
            from app.models.chunks import Chunk, ChunkMetadata, ChunkType
            from app.reasoning.tools import ToolContext
            from app.retrieval.sparse import build_bm25_index

            sample_txt = Path(__file__).parent / "sample_docs" / "tiger.txt"
            if not sample_txt.exists():
                print(
                    "  [WARN] eval/sample_docs/tiger.txt not found — agent pipeline unavailable"
                )
                return False

            text = sample_txt.read_text(encoding="utf-8", errors="ignore")
            paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
            chunks: list[Chunk] = []
            for i, para in enumerate(paragraphs):
                meta = ChunkMetadata(
                    doc_id="tiger",
                    doc_version="v1",
                    parser="text",
                    page_start=max(1, i // 3 + 1),
                    page_end=max(1, i // 3 + 1),
                    node_id=f"n{i}",
                    content_type=ChunkType.text,
                    char_count=len(para),
                )
                chunks.append(Chunk(chunk_id=f"p{i}", text=para, metadata=meta))

            chunk_map = {c.chunk_id: c for c in chunks}
            ctx = ToolContext(
                doc_version="v1",
                settings=get_settings(),
                chunk_map=chunk_map,
                bm25_index=build_bm25_index(chunks),
            )
            _state["ctx"] = ctx
            _state["ready"] = True
            print(
                f"  [INFO] Agent pipeline ready — {len(chunks)} chunks from sample doc"
            )
            return True
        except Exception as exc:
            print(f"  [WARN] Could not initialise agent pipeline: {exc}")
            return False

    def pipeline(question: str, item: GoldenItem) -> ItemResult:
        if not _init():
            return ItemResult(
                item_id=item.id,
                category=item.category,
                error="agent pipeline not initialised",
            )

        from app.reasoning.agent import run_agent

        try:
            answer = run_agent(question, _state["ctx"])  # type: ignore[arg-type]
        except Exception as exc:
            return ItemResult(item_id=item.id, category=item.category, error=str(exc))

        retrieved_spans = [
            SourceSpan(page=c.page_start, section=c.section)
            for c in answer.citations
            if c.page_start is not None
        ]
        coverage = 0.0 if answer.abstained else 1.0
        return ItemResult(
            item_id=item.id,
            category=item.category,
            predicted_answer=None if answer.abstained else answer.answer_text,
            retrieved_spans=retrieved_spans,
            abstained=answer.abstained,
            generation=GenerationMetrics(citation_coverage=coverage),
            metadata={
                "tool_calls_used": answer.tool_calls_used,
                "budget_exceeded": answer.budget_exceeded,
                "web_citations": sum(
                    1 for c in answer.citations if c.source_class.value == "web"
                ),
            },
        )

    return pipeline


PIPELINES: dict[str, object] = {
    "dummy": _dummy_pipeline,
    # retrieval + agent pipelines are built lazily in main()
}


# ── Metric computation ────────────────────────────────────────────────────────


def _compute_retrieval_metrics(results: list[ItemResult]) -> RetrievalMetrics:
    """Aggregate retrieval metrics over all results that have them."""
    p_vals = [
        r.retrieval.precision_at_k
        for r in results
        if r.retrieval.precision_at_k is not None
    ]
    r_vals = [
        r.retrieval.recall_at_k for r in results if r.retrieval.recall_at_k is not None
    ]
    m_vals = [r.retrieval.mrr_at_k for r in results if r.retrieval.mrr_at_k is not None]

    return RetrievalMetrics(
        precision_at_k=sum(p_vals) / len(p_vals) if p_vals else None,
        recall_at_k=sum(r_vals) / len(r_vals) if r_vals else None,
        mrr_at_k=sum(m_vals) / len(m_vals) if m_vals else None,
    )


def _compute_generation_metrics(results: list[ItemResult]) -> GenerationMetrics:
    """Aggregate generation metrics over all results that have them."""
    f_vals = [
        r.generation.faithfulness
        for r in results
        if r.generation.faithfulness is not None
    ]
    c_vals = [
        r.generation.citation_coverage
        for r in results
        if r.generation.citation_coverage is not None
    ]

    return GenerationMetrics(
        faithfulness=sum(f_vals) / len(f_vals) if f_vals else None,
        citation_coverage=sum(c_vals) / len(c_vals) if c_vals else None,
    )


# ── Runner ────────────────────────────────────────────────────────────────────


def load_golden_set(path: Path) -> GoldenSet:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return GoldenSet.model_validate(raw)


def run_pipeline(
    golden: GoldenSet,
    pipeline_name: str,
    pipeline_fn: object,
    rerank: bool = False,
) -> EvalReport:
    results: list[ItemResult] = []
    by_category: dict[str, int] = {}

    for item in golden.items:
        cat = item.category.value
        by_category[cat] = by_category.get(cat, 0) + 1
        try:
            result = pipeline_fn(item.question, item)  # type: ignore[operator]
        except Exception as exc:
            result = ItemResult(
                item_id=item.id,
                category=item.category,
                error=str(exc),
            )
        results.append(result)

    return EvalReport(
        pipeline=pipeline_name,
        golden_set_version=golden.version,
        total_items=len(golden.items),
        by_category=by_category,
        retrieval=_compute_retrieval_metrics(results),
        generation=_compute_generation_metrics(results),
        results=results,
        metadata={"rerank": rerank, "source_document": golden.source_document},
    )


def write_report(report: EvalReport, pipeline_name: str) -> Path:
    out = REPORTS_DIR / f"eval_{pipeline_name}.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the eval harness")
    parser.add_argument(
        "--pipeline",
        choices=["dummy", "retrieval", "agent"],
        default="dummy",
        help="Pipeline to evaluate",
    )
    parser.add_argument(
        "--rerank",
        choices=["on", "off"],
        default="off",
        help="Enable reranking stage (retrieval pipeline only)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run all pipelines (dummy, retrieval, agent) and emit a combined report",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=GOLDEN_DIR / "seed_v0.1.json",
        help="Path to golden set JSON file",
    )
    args = parser.parse_args()

    golden = load_golden_set(args.golden)
    print(
        f"Loaded golden set v{golden.version} with {len(golden.items)} items from '{golden.source_document}'"
    )

    rerank = args.rerank == "on"

    # Register the retrieval pipeline (bound to the current rerank flag) + agent.
    PIPELINES["retrieval"] = _make_retrieval_pipeline(rerank=rerank)
    PIPELINES["agent"] = _make_agent_pipeline()

    pipelines_to_run: list[str]
    if args.full:
        pipelines_to_run = ["dummy", "retrieval", "agent"]
    else:
        pipelines_to_run = [args.pipeline]

    for name in pipelines_to_run:
        fn = PIPELINES.get(name)
        if fn is None:
            print(f"  [WARN] Pipeline '{name}' not implemented yet — skipping")
            continue

        print(f"\nRunning pipeline: {name} (rerank={rerank})")
        report = run_pipeline(golden, name, fn, rerank=rerank)
        out_path = write_report(report, name)
        print(f"  Items: {report.total_items}")
        print(f"  By category: {report.by_category}")
        if report.retrieval.precision_at_k is not None:
            print(
                f"  Precision@k={report.retrieval.k}: {report.retrieval.precision_at_k:.3f}"
            )
        if report.retrieval.recall_at_k is not None:
            print(
                f"  Recall@k={report.retrieval.k}:    {report.retrieval.recall_at_k:.3f}"
            )
        if report.retrieval.mrr_at_k is not None:
            print(
                f"  MRR@k={report.retrieval.k}:       {report.retrieval.mrr_at_k:.3f}"
            )
        print(f"  Report written: {out_path}")


if __name__ == "__main__":
    main()
