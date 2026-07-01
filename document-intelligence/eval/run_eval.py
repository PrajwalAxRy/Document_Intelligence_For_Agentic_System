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

from app.models.eval import (
    EvalReport,
    GenerationMetrics,
    GoldenItem,
    GoldenSet,
    ItemResult,
    QuestionCategory,
    RetrievalMetrics,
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
        retrieval=RetrievalMetrics(precision_at_k=None, recall_at_k=None, mrr_at_k=None),
        generation=GenerationMetrics(faithfulness=None, citation_coverage=None),
    )


PIPELINES: dict[str, object] = {
    "dummy": _dummy_pipeline,
}


# ── Metric computation ────────────────────────────────────────────────────────


def _compute_retrieval_metrics(results: list[ItemResult]) -> RetrievalMetrics:
    """Aggregate retrieval metrics over all results that have them."""
    p_vals = [r.retrieval.precision_at_k for r in results if r.retrieval.precision_at_k is not None]
    r_vals = [r.retrieval.recall_at_k for r in results if r.retrieval.recall_at_k is not None]
    m_vals = [r.retrieval.mrr_at_k for r in results if r.retrieval.mrr_at_k is not None]

    return RetrievalMetrics(
        precision_at_k=sum(p_vals) / len(p_vals) if p_vals else None,
        recall_at_k=sum(r_vals) / len(r_vals) if r_vals else None,
        mrr_at_k=sum(m_vals) / len(m_vals) if m_vals else None,
    )


def _compute_generation_metrics(results: list[ItemResult]) -> GenerationMetrics:
    """Aggregate generation metrics over all results that have them."""
    f_vals = [r.generation.faithfulness for r in results if r.generation.faithfulness is not None]
    c_vals = [r.generation.citation_coverage for r in results if r.generation.citation_coverage is not None]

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
    print(f"Loaded golden set v{golden.version} with {len(golden.items)} items from '{golden.source_document}'")

    pipelines_to_run = list(PIPELINES.keys()) if args.full else [args.pipeline]
    rerank = args.rerank == "on"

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
            print(f"  Precision@k={report.retrieval.k}: {report.retrieval.precision_at_k:.3f}")
        if report.retrieval.recall_at_k is not None:
            print(f"  Recall@k={report.retrieval.k}:    {report.retrieval.recall_at_k:.3f}")
        if report.retrieval.mrr_at_k is not None:
            print(f"  MRR@k={report.retrieval.k}:       {report.retrieval.mrr_at_k:.3f}")
        print(f"  Report written: {out_path}")


if __name__ == "__main__":
    main()
