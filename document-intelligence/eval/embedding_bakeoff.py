#!/usr/bin/env python
"""Embedding model bake-off — compare OpenAI vs a challenger on the golden set (Milestone 3.6).

Usage:
    python eval/embedding_bakeoff.py
    python eval/embedding_bakeoff.py --docs eval/sample_docs

Produces a scored report at eval/reports/embedding_bakeoff.json and prints a
summary table.  The selected model should be committed to docs/embedding_selection.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).parent.parent
_BACKEND = _REPO_ROOT / "backend"
_VENV_PYTHON_WIN = _BACKEND / ".venv" / "Scripts" / "python.exe"
_VENV_PYTHON_UNIX = _BACKEND / ".venv" / "bin" / "python"


def _in_venv() -> bool:
    return hasattr(sys, "real_prefix") or (
        hasattr(sys, "base_prefix") and sys.base_prefix != sys.prefix
    )


if not _in_venv():
    venv_py = _VENV_PYTHON_WIN if _VENV_PYTHON_WIN.exists() else _VENV_PYTHON_UNIX
    if venv_py.exists():
        result = subprocess.run([str(venv_py), __file__] + sys.argv[1:])
        sys.exit(result.returncode)

sys.path.insert(0, str(_BACKEND))
sys.path.insert(0, str(Path(__file__).parent))

from app.models.chunks import Chunk, ChunkMetadata, ChunkType  # noqa: E402
from app.models.eval import GoldenSet  # noqa: E402
from corpus import SAMPLE_DOC, build_eval_chunks  # noqa: E402

GOLDEN_DIR = Path(__file__).parent / "golden"
REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


# ── Model candidates ──────────────────────────────────────────────────────────

CANDIDATES = [
    {
        "name": "openai/text-embedding-3-large",
        "provider": "openai",
        "model": "text-embedding-3-large",
        "dim": 3072,
    },
    {
        "name": "voyageai/voyage-finance-2",
        "provider": "voyageai",
        "model": "voyage-finance-2",
        "dim": 1024,
    },
]


# ── Helpers ───────────────────────────────────────────────────────────────────


def _load_chunks_from_docs(docs_dir: Path) -> list[Chunk]:
    """Build the chunk corpus from text files in ``docs_dir``.

    For the eval sample document (``tiger.txt``) this reuses the shared, multi-page
    :func:`eval.corpus.build_eval_chunks` so the chunk/page map matches the one the
    golden set's ``source_spans`` were aligned against — otherwise recall/MRR here
    would be measured against a different page layout than the golden pages. Any
    other ``.txt`` docs fall back to a paragraph split.
    """
    chunks: list[Chunk] = []
    idx = 0
    for path in sorted(docs_dir.glob("*.txt")):
        if path.resolve() == SAMPLE_DOC.resolve():
            chunks.extend(build_eval_chunks(path))
            idx = len(chunks)
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for para in (p.strip() for p in text.split("\n\n") if len(p.strip()) > 50):
            meta = ChunkMetadata(
                doc_id=path.stem,
                doc_version="bakeoff",
                parser="text",
                page_start=max(1, idx // 3 + 1),
                page_end=max(1, idx // 3 + 1),
                content_type=ChunkType.text,
                char_count=len(para),
            )
            chunks.append(Chunk(chunk_id=f"p{idx}", text=para, metadata=meta))
            idx += 1
    return chunks


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    # strict=True: the two vectors are from the same embedding model and MUST be the
    # same dimension — a length mismatch is a bug, not something to silently truncate.
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _recall_at_k(
    query_vec: list[float],
    chunk_vecs: list[tuple[str, list[float]]],
    gold_pages: set[int],
    chunk_map: dict[str, Chunk],
    k: int = 5,
) -> float:
    """Recall@k: fraction of gold pages present in top-k retrieved pages."""
    if not gold_pages:
        return 0.0
    scored = sorted(
        ((cid, _cosine_similarity(query_vec, vec)) for cid, vec in chunk_vecs),
        key=lambda x: x[1],
        reverse=True,
    )[:k]
    hit_pages: set[int] = set()
    for cid, _ in scored:
        c = chunk_map.get(cid)
        if c:
            for p in range(c.metadata.page_start, c.metadata.page_end + 1):
                hit_pages.add(p)
    return len(gold_pages & hit_pages) / len(gold_pages)


def _mrr_at_k(
    query_vec: list[float],
    chunk_vecs: list[tuple[str, list[float]]],
    gold_pages: set[int],
    chunk_map: dict[str, Chunk],
    k: int = 5,
) -> float:
    """MRR@k: reciprocal rank of first relevant result."""
    scored = sorted(
        ((cid, _cosine_similarity(query_vec, vec)) for cid, vec in chunk_vecs),
        key=lambda x: x[1],
        reverse=True,
    )[:k]
    for rank, (cid, _) in enumerate(scored, start=1):
        c = chunk_map.get(cid)
        if c and any(c.metadata.page_start <= p <= c.metadata.page_end for p in gold_pages):
            return 1.0 / rank
    return 0.0


def _evaluate_candidate(
    candidate: dict[str, Any],
    golden: GoldenSet,
    chunks: list[Chunk],
    chunk_map: dict[str, Chunk],
    k: int = 5,
) -> dict[str, Any]:
    """Embed all chunks + queries with a given model and compute retrieval metrics."""
    try:
        # Override embedding settings for this candidate
        import os

        provider_str = candidate["provider"]
        model = candidate["model"]

        if provider_str == "openai":
            from openai import OpenAI

            api_key = os.environ.get("OPENAI_API_KEY", "")
            if not api_key:
                return {"error": "OPENAI_API_KEY not set", "skipped": True}
            client = OpenAI(api_key=api_key)
            chunk_texts = [c.text for c in chunks]
            # Batch embed
            batch_size = 64
            chunk_vecs: list[list[float]] = []
            for i in range(0, len(chunk_texts), batch_size):
                resp = client.embeddings.create(model=model, input=chunk_texts[i : i + batch_size])
                chunk_vecs.extend(item.embedding for item in resp.data)
        elif provider_str == "voyageai":
            try:
                import voyageai
            except ImportError:
                return {"error": "voyageai package not installed", "skipped": True}
            api_key = os.environ.get("VOYAGEAI_API_KEY", "")
            if not api_key:
                return {"error": "VOYAGEAI_API_KEY not set", "skipped": True}
            vc = voyageai.Client(api_key=api_key)
            chunk_vecs = vc.embed([c.text for c in chunks], model=model).embeddings
        else:
            return {"error": f"Unknown provider: {provider_str}", "skipped": True}

        # strict=True: one embedding vector per chunk — a length mismatch means the
        # provider dropped/added rows and the id↔vector alignment is broken.
        chunk_vecs_with_ids = list(zip([c.chunk_id for c in chunks], chunk_vecs, strict=True))

        recalls: list[float] = []
        mrrs: list[float] = []

        for item in golden.items:
            if not item.source_spans:
                continue
            gold_pages = {s.page for s in item.source_spans}

            # Embed the question
            if provider_str == "openai":
                q_resp = client.embeddings.create(model=model, input=[item.question])
                q_vec = q_resp.data[0].embedding
            else:
                q_vec = vc.embed([item.question], model=model).embeddings[0]

            recalls.append(_recall_at_k(q_vec, chunk_vecs_with_ids, gold_pages, chunk_map, k=k))
            mrrs.append(_mrr_at_k(q_vec, chunk_vecs_with_ids, gold_pages, chunk_map, k=k))

        n = len(recalls)
        return {
            "recall_at_k": sum(recalls) / n if n > 0 else None,
            "mrr_at_k": sum(mrrs) / n if n > 0 else None,
            "k": k,
            "n_queries": n,
        }

    except Exception as exc:
        return {"error": str(exc), "skipped": True}


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Embedding model bake-off")
    parser.add_argument(
        "--docs",
        type=Path,
        default=Path(__file__).parent / "sample_docs",
        help="Directory of .txt documents to build the chunk corpus from",
    )
    parser.add_argument("--k", type=int, default=5, help="Recall@k / MRR@k cutoff")
    parser.add_argument("--golden", type=Path, default=GOLDEN_DIR / "seed_v0.2.json")
    args = parser.parse_args()

    golden_raw = json.loads(args.golden.read_text(encoding="utf-8"))
    golden = GoldenSet.model_validate(golden_raw)
    print(f"Golden set: v{golden.version}, {len(golden.items)} items")

    chunks = _load_chunks_from_docs(args.docs)
    if not chunks:
        print(f"No chunks loaded from {args.docs} — aborting")
        sys.exit(1)
    chunk_map = {c.chunk_id: c for c in chunks}
    print(f"Corpus: {len(chunks)} chunks from {args.docs}")

    results: dict[str, Any] = {
        "k": args.k,
        "corpus_size": len(chunks),
        "candidates": {},
    }

    print(f"\n{'Model':<40} {'Recall@'+str(args.k):<14} {'MRR@'+str(args.k):<14} {'Note'}")
    print("-" * 80)

    best_name = None
    best_recall = -1.0

    for candidate in CANDIDATES:
        name = candidate["name"]
        print(f"  Evaluating {name} ... ", end="", flush=True)
        metrics = _evaluate_candidate(candidate, golden, chunks, chunk_map, k=args.k)
        results["candidates"][name] = metrics

        if metrics.get("skipped"):
            print(f"SKIPPED — {metrics.get('error', '?')}")
        else:
            recall = metrics.get("recall_at_k") or 0.0
            mrr = metrics.get("mrr_at_k") or 0.0
            print(f"{recall:.3f}          {mrr:.3f}")
            if recall > best_recall:
                best_recall = recall
                best_name = name

    print("-" * 80)
    if best_name:
        print(f"\nRecommended: {best_name}  (Recall@{args.k}={best_recall:.3f})")
        results["recommended"] = best_name
        results["recommended_recall"] = best_recall

    out_path = REPORTS_DIR / "embedding_bakeoff.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Report written: {out_path}")


if __name__ == "__main__":
    main()
