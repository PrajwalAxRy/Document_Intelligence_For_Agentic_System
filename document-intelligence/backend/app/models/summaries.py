"""Pydantic models for hierarchical document summaries."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SummaryLevel(StrEnum):
    section = "section"
    chapter = "chapter"
    document = "document"


class CitedClaim(BaseModel):
    """A single claim in a summary with its source citation."""

    text: str
    page: int | None = None
    section: str | None = None
    excerpt: str | None = None


class Summary(BaseModel):
    """A faithful, cited summary of a section, chapter, or full document."""

    summary_id: str
    doc_version: str
    level: SummaryLevel
    node_id: str
    title: str | None = None
    text: str
    cited_claims: list[CitedClaim] = Field(default_factory=list)
    source_node_ids: list[str] = Field(default_factory=list)
    child_summary_ids: list[str] = Field(default_factory=list)
    char_count: int = 0

    def model_post_init(self, __context: object) -> None:
        if self.char_count == 0:
            object.__setattr__(self, "char_count", len(self.text))


class HierarchicalSummaryStore(BaseModel):
    """All summaries for a document version, keyed by node_id."""

    doc_version: str
    summaries: dict[str, Summary] = Field(default_factory=dict)

    def get_section_summaries(self) -> list[Summary]:
        return [s for s in self.summaries.values() if s.level == SummaryLevel.section]

    def get_chapter_summaries(self) -> list[Summary]:
        return [s for s in self.summaries.values() if s.level == SummaryLevel.chapter]

    def get_document_summary(self) -> Summary | None:
        docs = [s for s in self.summaries.values() if s.level == SummaryLevel.document]
        return docs[0] if docs else None


class ExecutiveSummarySection(BaseModel):
    """One ordered block of the executive summary, backed by a chapter summary.

    ``source_node_ids`` links straight back into the document tree so a reviewer
    can drill from the exec-summary section to the exact source nodes.
    """

    title: str
    text: str
    cited_claims: list[CitedClaim] = Field(default_factory=list)
    source_summary_id: str | None = None
    source_node_ids: list[str] = Field(default_factory=list)


class ExecutiveSummary(BaseModel):
    """The assembled Part A executive summary for a document version.

    Faithfulness contract: every substantive claim carries a citation
    (``page``/``section`` via :class:`CitedClaim`) that traces back to an
    underlying section/chapter summary. Claims that cannot be traced are dropped
    (see :mod:`app.reasoning.summarizer`); ``citation_coverage`` is the fraction
    of substantive claims that survived with a resolvable citation and is the
    eval-slice metric for this milestone.
    """

    doc_version: str
    text: str
    sections: list[ExecutiveSummarySection] = Field(default_factory=list)
    cited_claims: list[CitedClaim] = Field(default_factory=list)
    citation_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    dropped_claims: list[CitedClaim] = Field(default_factory=list)
    source_node_ids: list[str] = Field(default_factory=list)
