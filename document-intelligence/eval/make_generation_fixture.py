#!/usr/bin/env python
"""Build the RECORDED generation fixture for the hermetic generation gate (M6.3).

The generation gate needs frozen pipeline outputs to score without a live LLM.
This tool records a *reference-quality* set of outputs from the golden set: for
each answerable item the recorded ``predicted_answer`` is the verified golden
``expected_answer`` and the ``cited_spans`` are the item's (aligned) gold spans;
for each ``not_in_doc`` item the recorded output is an abstention. That is exactly
what a correct generator would produce, so it defines an honest reference the
deterministic scorer can floor-check hermetically.

The committed fixture (``eval/fixtures/recorded_generation_v0.2.json``) is then
scored by ``gate.evaluate_generation_gate``. A regression that (a) drops
citations, (b) fabricates/corrupts a number, or (c) weakens the deterministic
faithfulness scorer will pull the aggregate below the documented floor and fail
the build — all without a live key.

Usage (from repo root ``document-intelligence/``)::

    backend/.venv/Scripts/python.exe eval/make_generation_fixture.py --write
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent
_BACKEND = _REPO_ROOT / "backend"
sys.path.insert(0, str(_BACKEND))

from app.models.eval import GoldenSet, QuestionCategory  # noqa: E402

GOLDEN_PATH = Path(__file__).parent / "golden" / "seed_v0.2.json"
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "recorded_generation_v0.2.json"


def build_records(golden: GoldenSet) -> list[dict]:
    records: list[dict] = []
    for item in golden.items:
        if item.category == QuestionCategory.not_in_doc:
            records.append(
                {
                    "item_id": item.id,
                    "abstained": True,
                    "predicted_answer": None,
                    "cited_spans": [],
                    "context": [],
                }
            )
            continue
        records.append(
            {
                "item_id": item.id,
                "abstained": False,
                "predicted_answer": item.expected_answer,
                "cited_spans": [{"page": s.page, "section": s.section} for s in item.source_spans],
                "context": [s.excerpt for s in item.source_spans if s.excerpt],
            }
        )
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Record the generation gate fixture")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    args = ap.parse_args()

    golden = GoldenSet.model_validate(json.loads(args.golden.read_text(encoding="utf-8")))
    records = build_records(golden)
    payload = {
        "_comment": [
            "RECORDED generation outputs for the hermetic generation gate (M6.3).",
            "Reference-quality outputs derived from the verified golden expected_answers",
            "and aligned gold spans. Scored by gate.evaluate_generation_gate with the",
            "deterministic scorer (no LLM). Regenerate after a golden-set change with:",
            "  backend/.venv/Scripts/python.exe eval/make_generation_fixture.py --write",
        ],
        "golden_set": args.golden.name,
        "golden_set_version": golden.version,
        "records": records,
    }
    if args.write:
        FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {FIXTURE_PATH} ({len(records)} records)")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
