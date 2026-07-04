"""Eval regression gate — Milestone 6.3 (run via ``pytest -k regression``).

This is the pytest half of the CI regression gate. It runs the **hermetic**
retrieval eval (BM25-only degrade path, deterministic scorer, no LLM/keys/Qdrant)
over golden set v0.2 and asserts:

  1. Every gated per-slice + overall retrieval metric is within tolerance of the
     committed baseline (``eval/baselines/retrieval_baseline.json``) AND at/above
     the documented floor thresholds (``docs/eval_thresholds.md``). This is the
     same :func:`gate.evaluate_gate` the ``--gate`` CLI uses, so the two can never
     drift apart.

  2. **Seeded-regression proof**: a deliberately degraded retriever that returns
     PLAUSIBLE-BUT-WRONG chunks (nonempty results pointing at the wrong pages /
     content) drives per-slice recall/MRR below their floors, so the gate FAILS.
     The test PASSES by asserting the gate correctly bites — proving a *realistic*
     quality regression (not just empty output) is caught rather than silently
     accepted. An empty-output degrade is also checked as a second, coarser case.

The **hermetic generation gate** IS enforced here too (:class:`TestGenerationGate`):
it scores the committed recorded-reference fixture with the deterministic scorer and
asserts (a) a per-ITEM numeric-fidelity check — a SINGLE corrupted financial figure
in a SINGLE item fails the gate — and (b) the per-slice generation floors. What is
NOT enforced anywhere is a LIVE-LLM generation eval (the real agent answering
end-to-end); that requires a live key and is a pending manual/nightly step (see
docs/eval_thresholds.md, "Live-LLM generation eval").

A **session-scoped** fixture builds the BM25 index + chunk_map once and runs the
full report a single time; every assertion reuses that report so the gate is fast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the sibling eval/ package importable (it is a top-level dir, not under backend).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_DIR = _REPO_ROOT / "eval"
for _p in (str(_EVAL_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate as gate_mod  # noqa: E402
import run_eval  # noqa: E402
from app.models.eval import GoldenItem, ItemResult  # noqa: E402

_GOLDEN_PATH = _EVAL_DIR / "golden" / "seed_v0.2.json"


@pytest.fixture(scope="session")
def golden():  # type: ignore[no-untyped-def]
    return run_eval.load_golden_set(_GOLDEN_PATH)


@pytest.fixture(scope="session")
def baseline() -> dict:
    return gate_mod.load_baseline()


@pytest.fixture(scope="session")
def hermetic_report(golden):  # type: ignore[no-untyped-def]
    """Run the hermetic retrieval eval ONCE for the whole session (BM25 index +
    chunk_map built a single time inside the pipeline's lazy init cache)."""
    return run_eval.run_retrieval_report(golden, rerank=False)


# ── Gate passes on the current (baseline) state ──────────────────────────────


class TestRetrievalGatePasses:
    def test_harness_completes_without_errors(self, hermetic_report) -> None:  # type: ignore[no-untyped-def]
        assert hermetic_report.total_items == 36
        assert hermetic_report.errors == 0
        assert hermetic_report.results, "harness produced no per-item results"

    def test_gate_passes_on_baseline(self, hermetic_report, baseline) -> None:  # type: ignore[no-untyped-def]
        result = gate_mod.evaluate_gate(hermetic_report, baseline=baseline)
        assert (
            result.passed
        ), "Retrieval gate failed on the current baseline state:\n" + gate_mod.format_gate_table(
            result
        )

    def test_per_slice_metrics_meet_floors(self, hermetic_report) -> None:  # type: ignore[no-untyped-def]
        """Each gated slice's retrieval metrics are at/above the documented floor."""
        by_cat = {s.category.value: s.retrieval for s in hermetic_report.slices}
        for slice_name, floors in gate_mod.RETRIEVAL_FLOORS.items():
            metrics = by_cat.get(slice_name)
            assert metrics is not None, f"slice '{slice_name}' missing from report"
            for metric, floor in floors.items():
                actual = getattr(metrics, metric)
                assert actual is not None, f"{slice_name}.{metric} is None"
                assert (
                    actual >= floor
                ), f"{slice_name}.{metric}={actual:.3f} below floor {floor:.3f}"


# ── Seeded-regression proof: the gate must BITE on a degraded retriever ──────


def _wrong_content_pipeline(question: str, item: GoldenItem) -> ItemResult:
    """A deliberately regressed retriever that returns PLAUSIBLE-BUT-WRONG chunks.

    This is the realistic regression the gate must catch: the retriever still
    returns a full ranked list of nonempty spans with valid pages/sections — it
    just retrieves the WRONG pages (never the item's gold pages). A gate that only
    checked "did we return anything" or "is page 1 present" would wave this
    through; a real gate must see recall/MRR collapse because the retrieved pages
    miss the gold evidence.

    We build 5 wrong spans per item by taking pages far from every gold page (an
    offset that is guaranteed not to coincide with any gold page in the item),
    mimicking a retriever that confidently surfaces the wrong sections.
    """
    from app.models.eval import RetrievalMetrics, SourceSpan

    gold_pages = {s.page for s in item.source_spans}
    wrong_spans: list[SourceSpan] = []
    page = 1
    while len(wrong_spans) < 5:
        if page not in gold_pages:
            wrong_spans.append(SourceSpan(page=page, section="Wrong Section"))
        page += 1

    hit = len(gold_pages & {s.page for s in wrong_spans})  # == 0 by construction
    recall = hit / len(gold_pages) if gold_pages else None
    return ItemResult(
        item_id=item.id,
        category=item.category,
        retrieved_spans=wrong_spans,
        retrieval=RetrievalMetrics(
            precision_at_k=0.0,
            recall_at_k=recall,
            mrr_at_k=0.0,
        ),
    )


def _empty_pipeline(question: str, item: GoldenItem) -> ItemResult:
    """A coarser degrade: retrieves nothing at all (recall/precision/mrr = 0)."""
    from app.models.eval import RetrievalMetrics

    return ItemResult(
        item_id=item.id,
        category=item.category,
        retrieved_spans=[],
        retrieval=RetrievalMetrics(precision_at_k=0.0, recall_at_k=0.0, mrr_at_k=0.0),
    )


class TestSeededRegressionIsCaught:
    def test_wrong_content_retriever_fails_gate(self, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """Proof the gate bites on a REALISTIC regression: a retriever that returns
        nonempty-but-wrong chunks must FAIL the gate (recall/MRR collapse)."""
        report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_wrong_content_pipeline
        )
        # Sanity: the degraded retriever really did return nonempty results (this
        # is not the trivial empty-output case).
        assert all(r.retrieved_spans for r in report.results if r.category.value != "not_in_doc")
        result = gate_mod.evaluate_gate(report, baseline=baseline)
        assert (
            not result.passed
        ), "Gate did NOT catch a wrong-content retriever — it is green theater."
        failed_metrics = {c.metric for c in result.failures}
        assert "recall_at_k" in failed_metrics
        assert "mrr_at_k" in failed_metrics

    def test_wrong_content_metrics_below_floor(self, golden) -> None:  # type: ignore[no-untyped-def]
        """Each gated slice's recall under the wrong-content retriever is below its floor."""
        report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_wrong_content_pipeline
        )
        by_cat = {s.category.value: s.retrieval for s in report.slices}
        for slice_name, floors in gate_mod.RETRIEVAL_FLOORS.items():
            metrics = by_cat[slice_name]
            assert (metrics.recall_at_k or 0.0) < floors["recall_at_k"]

    def test_empty_retriever_also_fails_gate(self, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """The coarser empty-output degrade must also FAIL the gate."""
        report = run_eval.run_retrieval_report(golden, rerank=False, pipeline_fn=_empty_pipeline)
        result = gate_mod.evaluate_gate(report, baseline=baseline)
        assert not result.passed


# ── The CLI --gate exit code contract is exercised via gate.evaluate_gate ─────


class TestGateExitContract:
    def test_gate_result_maps_to_exit_code(self, hermetic_report, golden, baseline) -> None:  # type: ignore[no-untyped-def]
        """Pass -> would exit 0; degraded -> would exit non-zero. This mirrors the
        exit-code logic in run_eval._run_gate without invoking sys.exit."""
        good = gate_mod.evaluate_gate(hermetic_report, baseline=baseline)
        assert good.passed  # -> exit 0

        bad_report = run_eval.run_retrieval_report(
            golden, rerank=False, pipeline_fn=_wrong_content_pipeline
        )
        bad = gate_mod.evaluate_gate(bad_report, baseline=baseline)
        assert not bad.passed  # -> exit 1


# ── Hermetic generation gate (M6.3, option a): recorded outputs + real floors ──


import copy  # noqa: E402
import re  # noqa: E402


class TestGoldenSchemaSpansResolve:
    """Golden-schema validation (batch R finding 3): every answerable item's source-span
    excerpt must resolve on its stated page in the built eval corpus.

    fact-007 previously pointed at a footer/copyright excerpt ("d/b/a Tiger Data …")
    that eval.corpus.build_eval_chunks() drops entirely — a label pointing at absent
    evidence that capped factual recall. This test would have caught it and prevents
    recurrence: for EVERY non-not_in_doc golden item, each span excerpt substring must
    be locatable AND land on the span's stated page.
    """

    def test_every_answerable_span_excerpt_resolves_on_its_page(self, golden) -> None:  # type: ignore[no-untyped-def]
        import re

        import corpus as corpus_mod  # eval/corpus.py (eval dir on sys.path)

        chunks = corpus_mod.build_eval_chunks()

        def _norm(t: str) -> str:
            return re.sub(r"\s+", " ", t).strip().lower()

        # Chunk text grouped by page, whitespace-normalised, for STRICT substring
        # containment (not the fuzzy token-overlap fallback in locate_excerpt): a gold
        # excerpt must appear VERBATIM (modulo whitespace) in a chunk on its stated page.
        text_by_page: dict[int, str] = {}
        for c in chunks:
            p = c.metadata.page_start
            text_by_page[p] = text_by_page.get(p, "") + " " + _norm(c.text)

        problems: list[str] = []
        checked = 0
        for item in golden.items:
            if item.category.value == "not_in_doc":
                # not_in_doc items intentionally carry no gold spans.
                assert (
                    not item.source_spans
                ), f"{item.id}: not_in_doc item must have no source_spans"
                continue
            for span in item.source_spans:
                if not span.excerpt:
                    continue
                checked += 1
                needle = _norm(span.excerpt)
                page_text = text_by_page.get(span.page, "")
                if needle not in page_text:
                    # Report where it DOES land (if anywhere) to speed diagnosis.
                    landed = corpus_mod.locate_excerpt(span.excerpt, chunks)
                    problems.append(
                        f"{item.id}: excerpt not present verbatim on stated page "
                        f"{span.page} (nearest match page={landed}): {span.excerpt[:60]!r}"
                    )
        assert checked > 0, "no answerable span excerpts were checked"
        assert not problems, "golden spans point at absent/mislocated evidence:\n" + "\n".join(
            problems
        )


class TestGenerationGate:
    def test_generation_gate_passes_on_recorded_reference(self, golden) -> None:  # type: ignore[no-untyped-def]
        """The committed recorded-generation fixture clears every documented floor."""
        result = gate_mod.evaluate_generation_gate(golden)
        assert result.passed, gate_mod.format_gate_table(result)
        # And every gated slice is actually present (no silently-missing slice).
        gated = {c.slice_name for c in result.checks}
        assert {"factual", "table", "synthesis", "not_in_doc"}.issubset(gated)

    def test_generation_gate_bites_on_dropped_citations(self, golden) -> None:  # type: ignore[no-untyped-def]
        """A generation regression that stops citing must FAIL the gate."""
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        for rec in fixture["records"]:
            rec["cited_spans"] = []
        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed
        assert "citation_correctness" in {c.metric for c in result.failures}

    def test_generation_gate_bites_on_single_corrupted_number(self, golden) -> None:  # type: ignore[no-untyped-def]
        """PER-ITEM TEETH: corrupting ONE financial figure in ONE item must FAIL the
        gate, even though the slice-average faithfulness barely moves (the numeric
        error is diluted across the slice). This is the core of finding G-1: the gate
        must not let a single fabricated number through.

        We flip fact-003's "54%" to "55%" — a realistic single-figure corruption —
        and assert the gate fails with a per-item numeric_fidelity failure attributed
        to exactly that item, while the slice-average faithfulness floor alone would
        have PASSED it.
        """
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        target = next(r for r in fixture["records"] if r["item_id"] == "fact-003")
        assert "54" in (target["predicted_answer"] or "")
        target["predicted_answer"] = "55% overall accuracy."

        # The per-slice faithfulness AVERAGE would still clear its floor (proving the
        # average is NOT what catches this) — the per-item check is what bites.
        scored = gate_mod.score_recorded_generation(golden, fixture)
        factual_faith = scored["factual"]["faithfulness"]
        assert factual_faith is not None
        assert factual_faith >= gate_mod.GENERATION_FLOORS["factual"]["faithfulness"], (
            "slice-average faithfulness should still pass — a single wrong number is "
            "diluted; the per-item check must be what bites"
        )

        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed, gate_mod.format_gate_table(result)
        numeric_failures = [c for c in result.failures if c.metric == "numeric_fidelity"]
        assert numeric_failures, "expected a per-item numeric_fidelity failure"
        assert {c.slice_name for c in numeric_failures} == {"fact-003"}

    def test_generation_gate_passes_baseline_numeric_fidelity(self, golden) -> None:  # type: ignore[no-untyped-def]
        """Passing-baseline case: the committed reference fixture reproduces every gold
        figure exactly, so no per-item numeric_fidelity check fails."""
        checks = gate_mod.check_numeric_fidelity_per_item(
            golden, gate_mod.load_recorded_generation()
        )
        assert checks, "expected at least one numeric item to be checked"
        failed = [c for c in checks if not c.passed]
        assert not failed, f"baseline numeric fidelity should be clean, got: {failed}"

    def test_generation_gate_bites_on_fabricated_extra_number(self, golden) -> None:  # type: ignore[no-untyped-def]
        """FINDING 1: a FABRICATED extra figure must FAIL the gate even though every
        gold figure is still reproduced. Previously the check was one-directional
        (expected ⊆ candidate) so an invented number was invisible.

        We change fact-003 to "54% overall accuracy, which is 300% better than
        random." — the gold "54%" is intact, but "300%" is fabricated.
        """
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        target = next(r for r in fixture["records"] if r["item_id"] == "fact-003")
        target["predicted_answer"] = "54% overall accuracy, which is 300% better than random."

        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed, gate_mod.format_gate_table(result)
        numeric_failures = [c for c in result.failures if c.metric == "numeric_fidelity"]
        assert numeric_failures, "expected a per-item numeric_fidelity failure"
        assert {c.slice_name for c in numeric_failures} == {"fact-003"}
        assert "300%" in numeric_failures[0].reason

    def test_generation_gate_bites_on_fabricated_negative_number(self, golden) -> None:  # type: ignore[no-untyped-def]
        """BATCH O FINDING 3: a FABRICATED NEGATIVE extra figure must FAIL the gate.
        Previously the leading look-behind dropped any figure preceded by '-', so a
        fabricated '-12%' was invisible and the item PASSED on token overlap. The sign
        is now part of the figure, so the invented negative is caught.

        We change fact-003 to "54% overall accuracy (down -12% from expected)." — the
        gold "54%" is intact, but "-12%" is fabricated.
        """
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        target = next(r for r in fixture["records"] if r["item_id"] == "fact-003")
        target["predicted_answer"] = "54% overall accuracy (down -12% from expected)."

        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed, gate_mod.format_gate_table(result)
        numeric_failures = [c for c in result.failures if c.metric == "numeric_fidelity"]
        assert numeric_failures, "expected a per-item numeric_fidelity failure"
        assert {c.slice_name for c in numeric_failures} == {"fact-003"}
        assert "-12%" in numeric_failures[0].reason

    def test_generation_gate_bites_on_unit_suffixed_corruption(self, golden) -> None:  # type: ignore[no-untyped-def]
        """FINDING 2: corrupting a UNIT-SUFFIXED figure must FAIL the gate.
        synthesis-008's gold answer asserts "1024d ... 768d"; previously these
        figures escaped numeric extraction entirely so corrupting them to
        "9999d ... 111d" PASSED. It must now fail with a per-item numeric failure.
        """
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        target = next(r for r in fixture["records"] if r["item_id"] == "synthesis-008")
        assert "1024d" in (target["predicted_answer"] or "")
        assert "768d" in (target["predicted_answer"] or "")
        target["predicted_answer"] = (
            target["predicted_answer"].replace("1024d", "9999d").replace("768d", "111d")
        )

        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed, gate_mod.format_gate_table(result)
        numeric_failures = [c for c in result.failures if c.metric == "numeric_fidelity"]
        assert {c.slice_name for c in numeric_failures} == {"synthesis-008"}

    def test_generation_gate_bites_on_date_day_substitution(self, golden) -> None:  # type: ignore[no-untyped-def]
        """FINDING 2: substituting the ordinal DAY of a date must FAIL the gate.
        fact-006's gold answer asserts "December 20th, 2024"; previously the "20th"
        day was eaten by the extractor (only "2024" survived) so flipping it to
        "25th" PASSED. It must now fail with a per-item numeric failure on that item,
        and the clean fixture must still pass.
        """
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        target = next(r for r in fixture["records"] if r["item_id"] == "fact-006")
        assert "20th" in (target["predicted_answer"] or "")
        target["predicted_answer"] = target["predicted_answer"].replace("20th", "25th")

        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed, gate_mod.format_gate_table(result)
        numeric_failures = [c for c in result.failures if c.metric == "numeric_fidelity"]
        assert {c.slice_name for c in numeric_failures} == {"fact-006"}
        assert "20th" in numeric_failures[0].reason

    def test_generation_gate_bites_on_currency_swap(self, golden) -> None:  # type: ignore[no-untyped-def]
        """FINDING 2: swapping the currency SYMBOL for a word must FAIL the gate.
        table-009's gold answer asserts "$0.01"; previously the "$" was stripped so
        "$0.01" -> "EUR 0.01" PASSED. It must now fail with a per-item numeric
        failure on that item (the symbol-bearing gold figure is not reproduced)."""
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        target = next(r for r in fixture["records"] if r["item_id"] == "table-009")
        assert "$0.01" in (target["predicted_answer"] or "")
        target["predicted_answer"] = target["predicted_answer"].replace("$0.01", "EUR 0.01")

        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed, gate_mod.format_gate_table(result)
        numeric_failures = [c for c in result.failures if c.metric == "numeric_fidelity"]
        assert {c.slice_name for c in numeric_failures} == {"table-009"}

    def test_generation_gate_bites_on_all_digits_corrupted(self, golden) -> None:  # type: ignore[no-untyped-def]
        """Coarser case retained: corrupting EVERY digit must also fail (belt and
        braces alongside the single-number case above)."""
        fixture = copy.deepcopy(gate_mod.load_recorded_generation())
        for rec in fixture["records"]:
            if rec.get("predicted_answer"):
                rec["predicted_answer"] = re.sub(r"\d", "9", rec["predicted_answer"])
        result = gate_mod.evaluate_generation_gate(golden, fixture)
        assert not result.passed
        assert "numeric_fidelity" in {c.metric for c in result.failures}
