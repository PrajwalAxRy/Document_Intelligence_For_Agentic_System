#!/usr/bin/env python
"""Re-align golden-set source-span pages to the deterministic eval chunking.

Run once (and after any change to ``eval/corpus.py`` chunking parameters) to keep
each golden item's ``source_spans[].page`` pointing at the page its excerpt
actually lands on under :func:`eval.corpus.build_eval_chunks`. This is what makes
the retrieval gate meaningful: the metric compares the CORRECT chunk/page, so a
wrong-content retriever measurably loses recall/MRR.

Usage (from repo root ``document-intelligence/``)::

    backend/.venv/Scripts/python.exe eval/align_golden.py            # dry run (report)
    backend/.venv/Scripts/python.exe eval/align_golden.py --write    # rewrite seed_v0.2.json

Only the ``page`` of each span is rewritten; ``section``/``excerpt`` and the
verified ``expected_answer`` are left untouched. Items whose excerpt cannot be
located are reported and left unchanged (so the run is safe to inspect first).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent
_BACKEND = _REPO_ROOT / "backend"
sys.path.insert(0, str(_BACKEND))
sys.path.insert(0, str(Path(__file__).parent))

from corpus import build_eval_chunks, locate_excerpt  # noqa: E402

GOLDEN_PATH = Path(__file__).parent / "golden" / "seed_v0.2.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-align golden spans to eval chunking")
    ap.add_argument("--write", action="store_true", help="Rewrite the golden JSON in place")
    ap.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    args = ap.parse_args()

    chunks = build_eval_chunks()
    max_page = max(c.metadata.page_start for c in chunks)
    print(f"Corpus: {len(chunks)} chunks across {max_page} pages\n")

    data = json.loads(args.golden.read_text(encoding="utf-8"))
    unresolved: list[str] = []
    changes = 0

    for item in data["items"]:
        for span in item.get("source_spans", []):
            excerpt = span.get("excerpt")
            if not excerpt:
                continue
            page = locate_excerpt(excerpt, chunks)
            if page is None:
                unresolved.append(f"{item['id']}: excerpt not located: {excerpt[:60]!r}")
                continue
            if span.get("page") != page:
                changes += 1
            print(f"  {item['id']:<16} page {span.get('page')} -> {page}")
            span["page"] = page

    print(f"\n{changes} span page(s) would change; {len(unresolved)} unresolved.")
    for u in unresolved:
        print(f"  [UNRESOLVED] {u}")

    if args.write:
        if unresolved:
            print("\nRefusing to write: unresolved excerpts above must be fixed first.")
            sys.exit(1)
        args.golden.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.golden}")
    else:
        print("\n(dry run — pass --write to persist)")


if __name__ == "__main__":
    main()
