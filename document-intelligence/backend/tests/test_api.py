"""Tests for Milestone 5.1 — FastAPI service.

Run with ``pytest -k api``. Fully hermetic: the app is driven through
:class:`fastapi.testclient.TestClient`; the document store, agent runner, summary
builder, and citation resolver are all injected via ``app.dependency_overrides``
so there is no live DB, Qdrant, LLM, or API key in the loop.

Coverage (maps to the milestone DoD):
- ``GET /health`` returns 200; the OpenAPI schema route responds;
- ``POST /documents`` on the in-repo sample doc → 200 with a page count;
- re-ingesting identical bytes → the SAME content-addressed version (idempotent);
- ``POST /chat`` → 200 with a citations array, a source_class per citation, and a
  first-class abstention flag;
- ``GET /documents/{id}/summary`` → happy path + a clean not-summarized error;
- ``GET /sources/{ref}`` resolves document provenance and web class;
- an error path returns a structured ErrorResponse with a non-200 code.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import (
    get_agent_runner,
    get_citation_resolver,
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

# ── Fixtures ──────────────────────────────────────────────────────────────────

_SAMPLE_HTML = Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"


def _sample_bytes() -> bytes:
    return _SAMPLE_HTML.read_bytes()


def _doc_citation() -> Citation:
    return Citation(
        chunk_id="chunk-abc",
        source_class=SourceClass.document,
        page_start=1,
        page_end=1,
        section="Overview",
        section_path="Doc > Overview",
        bbox=[1.0, 2.0, 3.0, 4.0],
        excerpt="Revenue grew 24% in FY23.",
    )


def _grounded_answer() -> AgentAnswer:
    doc = _doc_citation()
    web = Citation(
        chunk_id="web-0",
        source_class=SourceClass.web,
        url="https://example.com/context",
        excerpt="External context.",
    )
    grounded = GroundedAnswer(
        claims=[GroundedClaim(text="Revenue grew 24% in FY23.", citations=[doc])],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text="Revenue grew 24% in FY23.",
        grounded=grounded,
        citations=[doc, web],
        abstained=False,
        tool_calls_used=2,
    )


def _abstained_answer() -> AgentAnswer:
    grounded = GroundedAnswer(abstained=True, abstention_reason="no evidence")
    return AgentAnswer(
        question="q",
        answer_text=grounded.answer_text,
        grounded=grounded,
        citations=[],
        abstained=True,
    )


@pytest.fixture
def store() -> InMemoryDocumentStore:
    return InMemoryDocumentStore()


@pytest.fixture
def stored_sample(store: InMemoryDocumentStore) -> StoredDocument:
    _, stored = ingest_document(_sample_bytes(), "tiger.html", store)
    return stored


def _client(
    store: InMemoryDocumentStore,
    *,
    agent: AgentAnswer | None = None,
    summary: ExecutiveSummary | None = None,
    citation: Citation | None = None,
) -> TestClient:
    app = create_app()
    override_auth_admin(app)
    app.dependency_overrides[get_document_store] = lambda: store
    if agent is not None:
        app.dependency_overrides[get_agent_runner] = lambda: (lambda q, s: agent)
    if summary is not None:
        app.dependency_overrides[get_summary_builder] = lambda: (lambda s: summary)
    else:
        app.dependency_overrides[get_summary_builder] = lambda: (lambda s: None)
    if citation is not None:
        app.dependency_overrides[get_citation_resolver] = lambda: (lambda ref, s: citation)
    return TestClient(app)


# ── Health + OpenAPI ──────────────────────────────────────────────────────────


def test_api_health_returns_200(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_api_openapi_schema_route_responds(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    assert "/chat" in schema["paths"]
    assert "/documents" in schema["paths"]


# ── Ingest ────────────────────────────────────────────────────────────────────


def test_api_ingest_sample_returns_page_count(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.post(
        "/documents",
        files={"file": ("tiger.html", _sample_bytes(), "text/html")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_pages"] >= 1
    assert body["doc_version"].startswith("v-")
    assert body["parser"] == "html"


def test_api_ingest_is_idempotent(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    raw = _sample_bytes()
    first = client.post("/documents", files={"file": ("tiger.html", raw, "text/html")})
    second = client.post("/documents", files={"file": ("tiger.html", raw, "text/html")})
    assert first.status_code == second.status_code == 200
    assert first.json()["doc_version"] == second.json()["doc_version"]
    assert second.json()["idempotent_hit"] is True


def test_api_ingest_via_path_reference(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.post("/documents", json={"path": str(_SAMPLE_HTML)})
    assert resp.status_code == 200
    assert resp.json()["total_pages"] >= 1


def test_api_ingest_no_input_is_structured_error(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.post("/documents")
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"] == "no_input"
    assert body["status_code"] == 400
    assert "detail" in body


# ── Chat ──────────────────────────────────────────────────────────────────────


def test_api_chat_returns_citations_array(
    store: InMemoryDocumentStore, stored_sample: StoredDocument
) -> None:
    client = _client(store, agent=_grounded_answer())
    resp = client.post(
        "/chat",
        json={"question": "What was revenue?", "doc_version": stored_sample.doc_version},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["citations"], list)
    assert len(body["citations"]) == 2
    first = body["citations"][0]
    assert first["chunk_id"] == "chunk-abc"
    assert first["source_class"] == "document"
    assert first["page_start"] == 1
    assert body["abstained"] is False
    # Web fact stays a distinct class, never masquerading as a document fact.
    assert "web" in body["source_classes"]
    assert "document" in body["source_classes"]


def test_api_chat_abstention_is_first_class(
    store: InMemoryDocumentStore, stored_sample: StoredDocument
) -> None:
    client = _client(store, agent=_abstained_answer())
    resp = client.post(
        "/chat",
        json={"question": "Unanswerable?", "doc_version": stored_sample.doc_version},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["abstained"] is True
    assert body["citations"] == []


def test_api_chat_unknown_version_is_structured_404(store: InMemoryDocumentStore) -> None:
    client = _client(store, agent=_grounded_answer())
    resp = client.post("/chat", json={"question": "q", "doc_version": "v-missing"})
    assert resp.status_code == 404
    assert resp.json()["error"] == "version_not_found"


# ── Summary ───────────────────────────────────────────────────────────────────


def _exec_summary(doc_version: str) -> ExecutiveSummary:
    claim = CitedClaim(text="Revenue grew 24% in FY23.", page=1, section="Overview")
    return ExecutiveSummary(
        doc_version=doc_version,
        text="Executive overview.",
        sections=[ExecutiveSummarySection(title="Overview", text="Body.", cited_claims=[claim])],
        cited_claims=[claim],
        citation_coverage=1.0,
    )


def test_api_summary_happy_path(
    store: InMemoryDocumentStore, stored_sample: StoredDocument
) -> None:
    client = _client(store, summary=_exec_summary(stored_sample.doc_version))
    resp = client.get(f"/documents/{stored_sample.doc_id}/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["citation_coverage"] == 1.0
    assert len(body["sections"]) == 1
    assert body["sections"][0]["cited_claims"][0]["page"] == 1


def test_api_summary_not_summarized_is_409(
    store: InMemoryDocumentStore, stored_sample: StoredDocument
) -> None:
    # No summary override → builder returns None → 409.
    client = _client(store)
    resp = client.get(f"/documents/{stored_sample.doc_id}/summary")
    assert resp.status_code == 409
    assert resp.json()["error"] == "not_summarized"


def test_api_summary_unknown_doc_is_404(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.get("/documents/doc-nope/summary")
    assert resp.status_code == 404
    assert resp.json()["error"] == "document_not_found"


# ── Sources ───────────────────────────────────────────────────────────────────


def test_api_sources_resolves_document_provenance(store: InMemoryDocumentStore) -> None:
    client = _client(store, citation=_doc_citation())
    resp = client.get("/sources/chunk-abc")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_class"] == "document"
    assert body["page_start"] == 1
    assert body["bbox"] == [1.0, 2.0, 3.0, 4.0]
    assert body["excerpt"]


def test_api_sources_web_ref_is_web_class(store: InMemoryDocumentStore) -> None:
    client = _client(store)
    resp = client.get("/sources/web-0")
    assert resp.status_code == 200
    assert resp.json()["source_class"] == "web"


def test_api_sources_unknown_ref_is_404(store: InMemoryDocumentStore) -> None:
    # Default resolver over an empty store resolves nothing.
    client = _client(store)
    resp = client.get("/sources/chunk-does-not-exist")
    assert resp.status_code == 404
    assert resp.json()["error"] == "source_not_found"


# ── End-to-end source resolution against a real ingested doc ──────────────────


def test_api_sources_resolves_real_chunk_end_to_end(
    store: InMemoryDocumentStore, stored_sample: StoredDocument
) -> None:
    """The default (real) citation resolver resolves a chunk from the ingested doc."""
    from app.api.dependencies import chunks_for

    chunks = chunks_for(stored_sample)
    assert chunks, "sample document must produce at least one chunk"
    ref = chunks[0].chunk_id

    client = _client(store)  # no citation override → default resolver runs
    resp = client.get(f"/sources/{ref}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_class"] == "document"
    assert body["page_start"] is not None
