"""End-to-end smoke test — the full analyst journey (Milestone 5.4).

Run with ``pytest -k e2e_smoke``.

This is the CI-runnable proof that the whole stack wires together. It is fully
**hermetic**: no Docker, no Qdrant, no Postgres, no live LLM, no API keys. The
application is driven in-process through :class:`fastapi.testclient.TestClient`
built from the real :func:`~app.api.app.create_app`; only the LLM/agent boundary
is mocked. Everything else is exercised for real:

- **Ingest** — the actual in-repo sample RHP is uploaded and parsed by the real
  offline HTML parser (NOT mocked): a real ``ParsedDocument`` with real pages.
- **Summary** — a prepared :class:`ExecutiveSummary` is injected via the DI
  summary-builder override (summarization is an upstream LLM stage; this test
  asserts the endpoint contract, not summary generation).
- **Chat** — the agent is mocked (patched at the ``run_agent`` boundary) to
  return a grounded answer whose citation points at a REAL chunk from the
  ingested document, so the citation is genuinely resolvable.
- **Citation resolution** — the citation returned by chat is resolved through the
  real (default) ``GET /sources/{ref}`` resolver and must yield document
  provenance. This closes the loop: every chat citation resolves.

A second flow asserts abstention ("I don't know") is representable end-to-end.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import (
    chunks_for,
    get_agent_runner,
    get_document_store,
    get_summary_builder,
)
from app.ingestion.service import ingest_document
from app.ingestion.store import InMemoryDocumentStore, StoredDocument
from app.models.agent import AgentAnswer
from app.models.grounding import (
    Citation,
    GroundedAnswer,
    GroundedClaim,
    SourceClass,
)
from app.models.summaries import (
    CitedClaim,
    ExecutiveSummary,
    ExecutiveSummarySection,
)
from fastapi.testclient import TestClient

from tests.conftest import override_auth_admin

_SAMPLE_HTML = Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"


def _sample_bytes() -> bytes:
    return _SAMPLE_HTML.read_bytes()


@pytest.fixture
def store() -> InMemoryDocumentStore:
    return InMemoryDocumentStore()


def _real_chunk_citation(stored: StoredDocument) -> Citation:
    """Build a citation pointing at a REAL chunk of the ingested document.

    Using the shared per-version chunk cache (``chunks_for``) guarantees the
    chunk id matches what the default source resolver will reconstruct, so the
    citation the agent returns actually resolves through ``GET /sources/{ref}``.
    """
    chunks = chunks_for(stored)
    assert chunks, "sample document must produce at least one chunk"
    chunk = chunks[0]
    md = chunk.metadata
    return Citation(
        chunk_id=chunk.chunk_id,
        source_class=SourceClass.document,
        page_start=md.page_start,
        page_end=md.page_end,
        section=md.section,
        section_path=md.section_path,
        bbox=md.bbox,
        excerpt=chunk.text[:200],
    )


def _grounded_answer(citation: Citation) -> AgentAnswer:
    grounded = GroundedAnswer(
        claims=[
            GroundedClaim(text="A grounded statement about the document.", citations=[citation])
        ],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text="A grounded statement about the document.",
        grounded=grounded,
        citations=[citation],
        abstained=False,
        tool_calls_used=1,
    )


def _abstained_answer() -> AgentAnswer:
    grounded = GroundedAnswer(abstained=True, abstention_reason="no supporting evidence")
    return AgentAnswer(
        question="q",
        answer_text=grounded.answer_text,
        grounded=grounded,
        citations=[],
        abstained=True,
    )


def _exec_summary(doc_version: str) -> ExecutiveSummary:
    claim = CitedClaim(text="Revenue grew in the reported period.", page=1, section="Overview")
    return ExecutiveSummary(
        doc_version=doc_version,
        text="Executive overview of the prospectus.",
        sections=[ExecutiveSummarySection(title="Overview", text="Body.", cited_claims=[claim])],
        cited_claims=[claim],
        citation_coverage=1.0,
    )


def test_e2e_smoke_full_journey(store: InMemoryDocumentStore) -> None:
    """Ingest → summary → chat → resolve citation, all in-process and hermetic."""
    app = create_app()
    override_auth_admin(app)
    app.dependency_overrides[get_document_store] = lambda: store

    client = TestClient(app)

    # ── Step 0: health probe ───────────────────────────────────────────────────
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # ── Step 1: ingest the REAL sample doc (real parse, no mock) ────────────────
    ingest = client.post(
        "/documents",
        files={"file": ("tiger.html", _sample_bytes(), "text/html")},
    )
    assert ingest.status_code == 200, ingest.text
    ingest_body = ingest.json()
    doc_id = ingest_body["doc_id"]
    doc_version = ingest_body["doc_version"]
    assert ingest_body["total_pages"] >= 1
    assert ingest_body["parser"] == "html"

    stored = store.get_by_version(doc_version)
    assert stored is not None, "ingested version must be retrievable from the store"

    # ── Step 2: summary (prepared summary injected via DI override) ─────────────
    app.dependency_overrides[get_summary_builder] = lambda: (lambda s: _exec_summary(s.doc_version))
    summary = client.get(f"/documents/{doc_id}/summary")
    assert summary.status_code == 200, summary.text
    summary_body = summary.json()
    assert summary_body["citation_coverage"] == 1.0
    assert summary_body["sections"][0]["cited_claims"][0]["page"] == 1

    # ── Step 3: chat (agent mocked; cites a REAL chunk of the ingested doc) ──────
    citation = _real_chunk_citation(stored)
    app.dependency_overrides[get_agent_runner] = lambda: (lambda q, s: _grounded_answer(citation))
    chat = client.post(
        "/chat",
        json={"question": "What does the document report?", "doc_version": doc_version},
    )
    assert chat.status_code == 200, chat.text
    chat_body = chat.json()
    assert chat_body["abstained"] is False
    assert (
        isinstance(chat_body["citations"], list) and chat_body["citations"]
    ), "grounded chat answer must carry at least one citation"
    chat_citation = chat_body["citations"][0]
    assert chat_citation["source_class"] == "document"
    ref = chat_citation["chunk_id"]
    assert ref

    # ── Step 4: resolve the chat citation via the REAL default resolver ─────────
    # No citation-resolver override: the actual source-resolution code runs and
    # must resolve the chunk the chat answer cited — closing the provenance loop.
    source = client.get(f"/sources/{ref}")
    assert source.status_code == 200, source.text
    source_body = source.json()
    assert source_body["source_class"] == "document"
    assert source_body["ref"] == ref
    assert source_body["page_start"] is not None, "resolved citation must carry page provenance"


def test_e2e_smoke_abstention_is_representable(store: InMemoryDocumentStore) -> None:
    """The full journey also supports a first-class 'I don't know' chat answer."""
    app = create_app()
    override_auth_admin(app)
    app.dependency_overrides[get_document_store] = lambda: store
    client = TestClient(app)

    # Ingest the real sample so the version exists.
    _, stored = ingest_document(_sample_bytes(), "tiger.html", store)

    app.dependency_overrides[get_agent_runner] = lambda: (lambda q, s: _abstained_answer())
    resp = client.post(
        "/chat",
        json={
            "question": "A question the document cannot answer?",
            "doc_version": stored.doc_version,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["abstained"] is True
    assert body["citations"] == []
