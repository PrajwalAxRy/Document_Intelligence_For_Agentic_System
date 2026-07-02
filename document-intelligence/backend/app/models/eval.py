"""Pydantic models for the golden evaluation set and eval reports."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class QuestionCategory(StrEnum):
    factual = "factual"  # single-hop fact lookup
    table = "table"  # numeric / table extraction
    synthesis = "synthesis"  # cross-section reasoning
    not_in_doc = "not_in_doc"  # expected abstention


class Difficulty(StrEnum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class SourceSpan(BaseModel):
    """A pointer to the exact location that supports an answer."""

    page: int = Field(..., ge=1, description="1-based page number in the source document")
    section: str | None = Field(None, description="Section heading, if known")
    excerpt: str | None = Field(None, description="Verbatim text snippet (≤300 chars)")
    bbox: list[float] | None = Field(
        None, description="[x0, y0, x1, y1] bounding box, if available"
    )

    @field_validator("bbox")
    @classmethod
    def _bbox_length(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and len(v) != 4:
            raise ValueError("bbox must have exactly 4 coordinates: [x0, y0, x1, y1]")
        return v


class GoldenItem(BaseModel):
    """One labeled example in the golden evaluation set."""

    id: str = Field(..., description="Unique identifier, e.g. 'fact-001'")
    question: str = Field(..., min_length=5)
    category: QuestionCategory
    difficulty: Difficulty = Difficulty.medium
    expected_answer: str = Field(..., min_length=1)
    source_spans: list[SourceSpan] = Field(
        default_factory=list,
        description="Pages/sections that contain the evidence. Empty only for not_in_doc items.",
    )
    notes: str | None = Field(None, description="Labeler notes or edge-case flags")

    @model_validator(mode="after")
    def _spans_required_unless_not_in_doc(self) -> GoldenItem:
        if self.category != QuestionCategory.not_in_doc and not self.source_spans:
            raise ValueError(
                f"source_spans must be non-empty for category '{self.category}'. "
                "Only not_in_doc items may have an empty span list."
            )
        return self


class GoldenSet(BaseModel):
    """The full collection of labeled eval items."""

    version: str = Field(..., description="Dataset version, e.g. '0.1.0'")
    source_document: str = Field(..., description="Filename or ID of the document being evaluated")
    items: list[GoldenItem]

    @field_validator("items")
    @classmethod
    def _no_duplicate_ids(cls, items: list[GoldenItem]) -> list[GoldenItem]:
        seen: set[str] = set()
        for item in items:
            if item.id in seen:
                raise ValueError(f"Duplicate golden item id: '{item.id}'")
            seen.add(item.id)
        return items


# ── Eval report models ────────────────────────────────────────────────────────


class RetrievalMetrics(BaseModel):
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    mrr_at_k: float | None = None
    k: int = 5


class GenerationMetrics(BaseModel):
    faithfulness: float | None = None  # 0–1: fraction of claims grounded
    citation_coverage: float | None = None  # 0–1: fraction of claims with valid citation
    answer_relevance: float | None = None  # 0–1: RAGAS-style relevance
    context_precision: float | None = None  # 0–1: retrieved context that is relevant
    context_recall: float | None = None  # 0–1: gold context that was retrieved
    citation_correctness: float | None = None  # 0–1: cited spans resolve to gold/retrieved


class FailureMode(StrEnum):
    """Where an item failed, so retrieval and generation quality stay separable.

    - ``none``: the item passed (answered/abstained correctly).
    - ``retrieval``: at least one gold span was NOT retrieved — the generator was
      never given the evidence, so this is a retrieval miss, not a generation bug.
    - ``generation``: the gold spans WERE retrieved but the answer was wrong,
      unfaithful, or uncited — the failure sits downstream of retrieval.
    - ``error``: the pipeline raised / could not produce a result.
    - ``abstention``: expected an answer but the pipeline abstained (or vice versa).
    """

    none = "none"
    retrieval = "retrieval"
    generation = "generation"
    error = "error"
    abstention = "abstention"


class ItemResult(BaseModel):
    item_id: str
    category: QuestionCategory
    predicted_answer: str | None = None
    retrieved_spans: list[SourceSpan] = Field(default_factory=list)
    cited_spans: list[SourceSpan] = Field(
        default_factory=list,
        description="Spans the answer actually cited (subset of retrieved, ideally).",
    )
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = Field(default_factory=GenerationMetrics)
    abstained: bool = False
    failure_mode: FailureMode = FailureMode.none
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SliceReport(BaseModel):
    """Per-category (per-slice) aggregate of retrieval + generation quality."""

    category: QuestionCategory
    count: int
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = Field(default_factory=GenerationMetrics)
    retrieval_failures: int = 0
    generation_failures: int = 0
    errors: int = 0
    abstentions: int = 0


# ── LLM-as-judge panel models (Milestone 6.2) ─────────────────────────────────


class JudgeVerdict(BaseModel):
    """One judge's structured verdict on a (question, answer, context) triple.

    Scores are in ``[0, 1]``. ``passed`` is the binary quality decision the judge
    made (an answer is acceptable iff it is both faithful and relevant enough).
    ``parse_ok`` is ``False`` when the judge's raw output could not be parsed into
    a valid verdict — such a verdict is treated as a FAIL with zero scores
    (fail-closed) and low ``confidence`` so it can never inflate the aggregate.
    """

    judge: str = Field(..., description="Judge identifier, e.g. 'claude-opus-4-8:strict'")
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    relevance: float = Field(..., ge=0.0, le=1.0)
    overall: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""
    parse_ok: bool = True


class PanelVerdict(BaseModel):
    """Aggregate verdict of a judge panel over its member :class:`JudgeVerdict`s.

    - ``passed`` is decided by **majority vote** over the members' ``passed``.
    - ``faithfulness`` / ``relevance`` / ``overall`` are the **mean** across
      members; ``overall_median`` is the median of members' ``overall`` (robust to
      a single outlier judge).
    - ``agreement`` is the fraction of members that agree with the majority
      ``passed`` decision (1.0 = unanimous, ~0.5 = split), surfacing disagreement.
    """

    passed: bool
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    relevance: float = Field(..., ge=0.0, le=1.0)
    overall: float = Field(..., ge=0.0, le=1.0)
    overall_median: float = Field(..., ge=0.0, le=1.0)
    agreement: float = Field(..., ge=0.0, le=1.0)
    n_pass: int = Field(..., ge=0)
    n_fail: int = Field(..., ge=0)
    verdicts: list[JudgeVerdict] = Field(default_factory=list)


class HeldOutItem(BaseModel):
    """One human-labeled row in the judge calibration held-out set.

    ``human_label`` is the ground-truth pass/fail a human assigned to the
    (question, answer, context) triple: ``True`` for a good, faithful, relevant
    answer; ``False`` for a hallucinated / unfaithful / irrelevant one.
    """

    id: str
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    context: str = Field(..., min_length=1)
    human_label: bool
    notes: str | None = None


class HeldOutSet(BaseModel):
    """The human-labeled held-out set used to calibrate the judge panel."""

    version: str
    items: list[HeldOutItem]

    @field_validator("items")
    @classmethod
    def _no_duplicate_ids(cls, items: list[HeldOutItem]) -> list[HeldOutItem]:
        seen: set[str] = set()
        for item in items:
            if item.id in seen:
                raise ValueError(f"Duplicate held-out item id: '{item.id}'")
            seen.add(item.id)
        return items


class CalibrationReport(BaseModel):
    """Alignment of the judge panel's decisions against human labels.

    All rates are in ``[0, 1]``. ``cohen_kappa`` corrects agreement for chance
    (``1.0`` perfect, ``0.0`` chance-level, negative = worse than chance).
    ``meets_threshold`` records whether ``agreement`` cleared the documented
    calibration threshold passed to :func:`calibrate_panel`.
    """

    n: int = Field(..., ge=0)
    agreement: float = Field(..., ge=0.0, le=1.0)  # accuracy vs human labels
    cohen_kappa: float
    true_positive: int = 0
    true_negative: int = 0
    false_positive: int = 0
    false_negative: int = 0
    threshold: float = Field(..., ge=0.0, le=1.0)
    meets_threshold: bool


class EvalReport(BaseModel):
    """Output of a single eval run."""

    pipeline: str = Field(..., description="Pipeline name, e.g. 'dummy', 'retrieval', 'agent'")
    golden_set_version: str
    total_items: int
    by_category: dict[str, int] = Field(default_factory=dict)
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = Field(default_factory=GenerationMetrics)
    slices: list[SliceReport] = Field(
        default_factory=list, description="Per-category retrieval + generation breakdown"
    )
    retrieval_failures: int = 0
    generation_failures: int = 0
    errors: int = 0
    abstentions: int = 0
    results: list[ItemResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
