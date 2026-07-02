#!/usr/bin/env python
"""Evaluation harness for the RHP Document Intelligence System.

Usage:
    python eval/run_eval.py --pipeline dummy
    python eval/run_eval.py --pipeline retrieval
    python eval/run_eval.py --pipeline retrieval --rerank on
    python eval/run_eval.py --pipeline agent
    python eval/run_eval.py --full
    python eval/run_eval.py --pipeline retrieval --gate   # CI regression gate (exits non-zero on breach)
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


# Only re-launch when invoked as a script (python eval/run_eval.py). Importing
# this module (e.g. from tests) must never re-exec or call sys.exit.
if __name__ == "__main__" and not _in_venv():
    venv_py = _VENV_PYTHON_WIN if _VENV_PYTHON_WIN.exists() else _VENV_PYTHON_UNIX
    if venv_py.exists():
        result = subprocess.run([str(venv_py), __file__] + sys.argv[1:])
        sys.exit(result.returncode)

# Make backend importable from repo root, and the eval/ dir importable (for the
# sibling `gate` module) regardless of the invoking cwd.
sys.path.insert(0, str(_BACKEND))
sys.path.insert(0, str(Path(__file__).parent))

from app.models.eval import (  # noqa: E402  (import after sys.path bootstrap, by design)
    EvalReport,
    FailureMode,
    GenerationMetrics,
    GoldenItem,
    GoldenSet,
    ItemResult,
    QuestionCategory,
    RetrievalMetrics,
    SliceReport,
    SourceSpan,
)
from app.reasoning.eval_metrics import (  # noqa: E402
    aggregate_generation,
    aggregate_retrieval,
    get_scorer,
    score_item,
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
            print(f"  [INFO] Retrieval pipeline ready — {len(chunks)} chunks from sample doc")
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

    def _retrieval_metrics(results: list, gold_spans: list[SourceSpan], k: int) -> RetrievalMetrics:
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
            if any(r.metadata.page_start <= s.page <= r.metadata.page_end for s in gold_spans):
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
            SourceSpan(page=r.metadata.page_start, section=r.metadata.section) for r in results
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
                print("  [WARN] eval/sample_docs/tiger.txt not found — agent pipeline unavailable")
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
            print(f"  [INFO] Agent pipeline ready — {len(chunks)} chunks from sample doc")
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

        cited_spans = [
            SourceSpan(page=c.page_start, section=c.section)
            for c in answer.citations
            if c.page_start is not None
        ]
        return ItemResult(
            item_id=item.id,
            category=item.category,
            predicted_answer=None if answer.abstained else answer.answer_text,
            retrieved_spans=cited_spans,
            cited_spans=cited_spans,
            abstained=answer.abstained,
            metadata={
                "tool_calls_used": answer.tool_calls_used,
                "budget_exceeded": answer.budget_exceeded,
                "web_citations": sum(1 for c in answer.citations if c.source_class.value == "web"),
            },
        )

    return pipeline


PIPELINES: dict[str, object] = {
    "dummy": _dummy_pipeline,
    # retrieval + agent pipelines are built lazily in main()
}


# ── Slicing & failure tallies ──────────────────────────────────────────────────


def _build_slices(golden: GoldenSet, results: list[ItemResult]) -> list[SliceReport]:
    """Group results by category and aggregate retrieval + generation per slice,
    plus the retrieval-vs-generation failure counts that keep the two separable."""
    by_cat: dict[QuestionCategory, list[ItemResult]] = {}
    for r in results:
        by_cat.setdefault(r.category, []).append(r)

    slices: list[SliceReport] = []
    for category in QuestionCategory:
        bucket = by_cat.get(category, [])
        if not bucket:
            continue
        slices.append(
            SliceReport(
                category=category,
                count=len(bucket),
                retrieval=aggregate_retrieval(bucket),
                generation=aggregate_generation(bucket),
                retrieval_failures=sum(
                    1 for r in bucket if r.failure_mode == FailureMode.retrieval
                ),
                generation_failures=sum(
                    1 for r in bucket if r.failure_mode == FailureMode.generation
                ),
                errors=sum(1 for r in bucket if r.failure_mode == FailureMode.error),
                abstentions=sum(1 for r in bucket if r.failure_mode == FailureMode.abstention),
            )
        )
    return slices


# ── Runner ────────────────────────────────────────────────────────────────────


def load_golden_set(path: Path) -> GoldenSet:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return GoldenSet.model_validate(raw)


def run_pipeline(
    golden: GoldenSet,
    pipeline_name: str,
    pipeline_fn: object,
    rerank: bool = False,
    scorer_name: str = "deterministic",
) -> EvalReport:
    scorer = get_scorer(scorer_name)
    items_by_id: dict[str, GoldenItem] = {it.id: it for it in golden.items}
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
        # Score generation metrics + attribute the failure mode. The retrieved
        # spans' excerpts are the deterministic scorer's context proxy.
        gold = items_by_id.get(result.item_id, item)
        context = [s.excerpt for s in result.retrieved_spans if s.excerpt] or None
        result = score_item(gold, result, retrieved_context=context, scorer=scorer)
        results.append(result)

    return EvalReport(
        pipeline=pipeline_name,
        golden_set_version=golden.version,
        total_items=len(golden.items),
        by_category=by_category,
        retrieval=aggregate_retrieval(results),
        generation=aggregate_generation(results),
        slices=_build_slices(golden, results),
        retrieval_failures=sum(1 for r in results if r.failure_mode == FailureMode.retrieval),
        generation_failures=sum(1 for r in results if r.failure_mode == FailureMode.generation),
        errors=sum(1 for r in results if r.failure_mode == FailureMode.error),
        abstentions=sum(1 for r in results if r.failure_mode == FailureMode.abstention),
        results=results,
        metadata={
            "rerank": rerank,
            "scorer": scorer.name,
            "source_document": golden.source_document,
        },
    )


def write_report(report: EvalReport, pipeline_name: str) -> Path:
    out = REPORTS_DIR / f"eval_{pipeline_name}.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out


# ── Regression gate (Milestone 6.3) ────────────────────────────────────────────


def run_retrieval_report(
    golden: GoldenSet,
    rerank: bool = False,
    pipeline_fn: object | None = None,
) -> EvalReport:
    """Run the hermetic retrieval pipeline over ``golden`` and return the report.

    Always uses the deterministic scorer (no LLM). ``pipeline_fn`` may be injected
    (e.g. a deliberately degraded retriever) for the seeded-regression test; when
    omitted the standard BM25-degrade retrieval pipeline is built.
    """
    fn = pipeline_fn if pipeline_fn is not None else _make_retrieval_pipeline(rerank=rerank)
    return run_pipeline(golden, "retrieval", fn, rerank=rerank, scorer_name="deterministic")


def _run_gate(golden: GoldenSet, rerank: bool = False) -> None:
    """Run the hermetic retrieval gate and ``sys.exit`` with 0 (pass) or 1 (fail)."""
    from gate import evaluate_gate, format_gate_table, load_baseline  # noqa: E402

    print("\nRunning retrieval regression gate (hermetic BM25 path, deterministic scorer)")
    report = run_retrieval_report(golden, rerank=rerank)
    write_report(report, "retrieval")
    _print_report(report)

    result = evaluate_gate(report, baseline=load_baseline())
    print("\nGate results (per-slice + overall vs baseline and documented floors):")
    print(format_gate_table(result))

    if not result.passed:
        print(
            f"\nEVAL REGRESSION GATE FAILED — {len(result.failures)} metric breach(es). "
            "See table above.",
            file=sys.stderr,
        )
        sys.exit(1)
    print("\nEVAL REGRESSION GATE PASSED — retrieval within tolerance and above floors.")
    sys.exit(0)


def _update_baseline(golden: GoldenSet, rerank: bool = False) -> None:
    """Re-capture the hermetic retrieval baseline, preserving tolerance/comments."""
    from gate import DEFAULT_BASELINE_PATH  # noqa: E402

    report = run_retrieval_report(golden, rerank=rerank)
    _print_report(report)

    existing = json.loads(DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))
    existing["golden_set"] = golden.source_document and "seed_v0.2.json"
    existing["golden_set_version"] = golden.version
    existing["overall"] = {
        "precision_at_k": report.retrieval.precision_at_k,
        "recall_at_k": report.retrieval.recall_at_k,
        "mrr_at_k": report.retrieval.mrr_at_k,
    }
    slices: dict[str, object] = {}
    for s in report.slices:
        if s.category == QuestionCategory.not_in_doc:
            continue
        slices[s.category.value] = {
            "count": s.count,
            "precision_at_k": s.retrieval.precision_at_k,
            "recall_at_k": s.retrieval.recall_at_k,
            "mrr_at_k": s.retrieval.mrr_at_k,
        }
    existing["slices"] = slices
    DEFAULT_BASELINE_PATH.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"\nBaseline updated: {DEFAULT_BASELINE_PATH}")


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
        default=GOLDEN_DIR / "seed_v0.2.json",
        help="Path to golden set JSON file (defaults to the current v0.2 set)",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help=(
            "Run the hermetic retrieval eval and check per-slice + overall metrics "
            "against the committed baseline (within tolerance) AND the documented "
            "floor thresholds. Prints a pass/fail table and EXITS NON-ZERO on breach. "
            "Forces --pipeline retrieval + --scorer deterministic (fully hermetic)."
        ),
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help=(
            "Re-capture the hermetic retrieval baseline from the current run and "
            "overwrite eval/baselines/retrieval_baseline.json (keeps its tolerance/"
            "comments). Use only after an intentional, reviewed quality change."
        ),
    )
    parser.add_argument(
        "--scorer",
        choices=["deterministic", "ragas"],
        default="deterministic",
        help=(
            "Generation metric scorer. 'deterministic' is hermetic (default, used "
            "in CI); 'ragas' requires the eval-ragas extra + an LLM key and falls "
            "back to deterministic if unavailable."
        ),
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

    # ── Regression-gate mode (M6.3) ──────────────────────────────────────────
    # Hermetic: force the retrieval pipeline + deterministic scorer, run once,
    # compare to baseline + floors, and exit non-zero on breach.
    if args.update_baseline:
        _update_baseline(golden, rerank=rerank)
        return

    if args.gate:
        _run_gate(golden, rerank=rerank)
        return  # unreachable (SystemExit raised inside _run_gate)

    pipelines_to_run: list[str] = ["dummy", "retrieval", "agent"] if args.full else [args.pipeline]

    for name in pipelines_to_run:
        fn = PIPELINES.get(name)
        if fn is None:
            print(f"  [WARN] Pipeline '{name}' not implemented yet — skipping")
            continue

        print(f"\nRunning pipeline: {name} (rerank={rerank}, scorer={args.scorer})")
        report = run_pipeline(golden, name, fn, rerank=rerank, scorer_name=args.scorer)
        out_path = write_report(report, name)
        _print_report(report)
        print(f"  Report written: {out_path}")


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "  n/a"


def _print_report(report: EvalReport) -> None:
    print(f"  Items: {report.total_items}  By category: {report.by_category}")
    print(
        f"  Failures — retrieval: {report.retrieval_failures}  "
        f"generation: {report.generation_failures}  "
        f"abstention: {report.abstentions}  error: {report.errors}"
    )
    print("  Per-slice metrics (retrieval P/R/MRR | generation F/AR/CP/CR/CIT):")
    header = (
        f"    {'slice':<12}{'n':>3}  "
        f"{'P':>6}{'R':>6}{'MRR':>6}  "
        f"{'faith':>6}{'ans_r':>6}{'ctx_p':>6}{'ctx_r':>6}{'cite':>6}  "
        f"{'ret_f':>6}{'gen_f':>6}"
    )
    print(header)
    for s in report.slices:
        g = s.generation
        r = s.retrieval
        print(
            f"    {s.category.value:<12}{s.count:>3}  "
            f"{_fmt(r.precision_at_k):>6}{_fmt(r.recall_at_k):>6}{_fmt(r.mrr_at_k):>6}  "
            f"{_fmt(g.faithfulness):>6}{_fmt(g.answer_relevance):>6}"
            f"{_fmt(g.context_precision):>6}{_fmt(g.context_recall):>6}"
            f"{_fmt(g.citation_correctness):>6}  "
            f"{s.retrieval_failures:>6}{s.generation_failures:>6}"
        )
    ov_r = report.retrieval
    ov_g = report.generation
    print(
        f"    {'OVERALL':<12}{report.total_items:>3}  "
        f"{_fmt(ov_r.precision_at_k):>6}{_fmt(ov_r.recall_at_k):>6}{_fmt(ov_r.mrr_at_k):>6}  "
        f"{_fmt(ov_g.faithfulness):>6}{_fmt(ov_g.answer_relevance):>6}"
        f"{_fmt(ov_g.context_precision):>6}{_fmt(ov_g.context_recall):>6}"
        f"{_fmt(ov_g.citation_correctness):>6}  "
        f"{report.retrieval_failures:>6}{report.generation_failures:>6}"
    )


if __name__ == "__main__":
    main()
