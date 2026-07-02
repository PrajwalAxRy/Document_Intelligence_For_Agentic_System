"""Tests for Milestone 7.5 — version pinning & reproducibility manifest.

Run with ``pytest -k version``. Fully hermetic: no API keys, no Qdrant, no
network, no live LLM. The agent loop is driven with a scripted ``tool_call`` /
``complete`` and the API is exercised in-process via ``TestClient`` with the auth
override, mirroring the existing agent/API tests.

Coverage (maps to the milestone DoD):
- ``build_version_manifest`` returns the pinned models/parser/prompt/app version
  from settings, deterministically;
- the manifest is stable (same settings -> equal manifest), and follows config
  swaps (embedding provider, model ids, parser selection);
- a produced ``AgentAnswer`` (via ``run_agent``, mocked LLM) carries the manifest;
- a ``ChatResponse`` (via ``TestClient``, mocked agent + auth override) surfaces it;
- the request trace records the manifest.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import get_agent_runner, get_document_store
from app.core import llm
from app.core.config import EmbeddingProvider, Settings, get_settings
from app.core.tracing import request_trace, trace_from_agent_answer
from app.core.versioning import (
    PROMPT_VERSION,
    VersionManifest,
    build_version_manifest,
)
from app.ingestion.service import ingest_document
from app.ingestion.store import InMemoryDocumentStore
from app.models.agent import AgentAnswer
from app.models.chunks import Chunk, ChunkMetadata, ChunkType
from app.models.grounding import Citation, GroundedAnswer, GroundedClaim, SourceClass
from app.reasoning import agent, grounding
from app.reasoning.tools import NullWebSearchProvider, ToolContext
from app.retrieval.sparse import build_bm25_index
from fastapi.testclient import TestClient

from tests.conftest import override_auth_admin


def _settings(**overrides: object) -> Settings:
    """A hermetic Settings with dummy keys (from conftest) plus overrides."""
    base = dict(
        anthropic_api_key="test-anthropic-key",
        openai_api_key="test-openai-key",
        cohere_api_key="test-cohere-key",
        mistral_api_key="test-mistral-key",
        voyageai_api_key="test-voyageai-key",
    )
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


# ── build_version_manifest: pinned + deterministic ──────────────────────────────


def test_version_manifest_pins_from_settings() -> None:
    """The manifest reads every pinned surface from settings + module constants."""
    cfg = _settings()
    manifest = build_version_manifest(cfg)

    assert manifest.llm_model_strong == cfg.anthropic_model_strong
    assert manifest.llm_model_routine == cfg.anthropic_model_routine
    assert manifest.embedding_model == cfg.openai_embedding_model
    assert manifest.rerank_model == cfg.cohere_rerank_model
    assert manifest.ocr_model == cfg.mistral_ocr_model
    assert manifest.primary_parser == cfg.primary_parser
    assert manifest.fallback_parser == cfg.fallback_parser
    assert manifest.prompt_version == PROMPT_VERSION
    assert manifest.app_version  # non-empty


def test_version_manifest_is_deterministic() -> None:
    """Same settings -> equal manifest (a stable audit key)."""
    cfg = _settings()
    assert build_version_manifest(cfg) == build_version_manifest(cfg)


def test_version_manifest_equality_ignores_git_revision() -> None:
    """git_revision is metadata, not part of the reproducibility identity."""
    cfg = _settings()
    a = build_version_manifest(cfg)
    b = a.model_copy(update={"git_revision": "deadbeef"})
    c = a.model_copy(update={"git_revision": None})
    assert a == b == c
    assert hash(a) == hash(b) == hash(c)


def test_version_manifest_follows_embedding_provider_swap() -> None:
    """Swapping the embedding provider pins the model actually in use."""
    openai_cfg = _settings(embedding_provider=EmbeddingProvider.openai)
    voyage_cfg = _settings(embedding_provider=EmbeddingProvider.voyageai)

    assert build_version_manifest(openai_cfg).embedding_model == openai_cfg.openai_embedding_model
    voyage_manifest = build_version_manifest(voyage_cfg)
    assert voyage_manifest.embedding_model == voyage_cfg.voyageai_embedding_model
    # And distinct configs yield distinct manifests.
    assert build_version_manifest(openai_cfg) != voyage_manifest


def test_version_manifest_follows_model_and_parser_overrides() -> None:
    """Config-driven model/parser swaps are reflected without code changes."""
    cfg = _settings(
        anthropic_model_strong="claude-opus-9-9",
        primary_parser="docling",
        cohere_rerank_model="rerank-multilingual-v9.9",
    )
    manifest = build_version_manifest(cfg)
    assert manifest.llm_model_strong == "claude-opus-9-9"
    assert manifest.primary_parser == "docling"
    assert manifest.rerank_model == "rerank-multilingual-v9.9"


# ── AgentAnswer carries the manifest ────────────────────────────────────────────


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            doc_id="rhp-1",
            doc_version="v1",
            parser="mistral",
            page_start=5,
            page_end=5,
            section="Financials",
            section_path="Chapter 3 > Financials",
            node_id=chunk_id,
            content_type=ChunkType.text,
            bbox=[10.0, 20.0, 30.0, 40.0],
        ),
    )


@pytest.fixture
def ctx() -> ToolContext:
    chunks = [_chunk("chunk-1", "The company operates three plants in India.")]
    return ToolContext(
        doc_version="v1",
        settings=get_settings(),
        chunk_map={c.chunk_id: c for c in chunks},
        bm25_index=build_bm25_index(chunks),
        web_provider=NullWebSearchProvider(),
    )


def test_run_agent_stamps_version_manifest(
    monkeypatch: pytest.MonkeyPatch, ctx: ToolContext
) -> None:
    """A produced AgentAnswer carries the manifest for the settings it ran under."""

    # The model composes a final answer immediately (a plain string) — no tools.
    def fake_tool_call(messages, tools, **_kwargs):  # type: ignore[no-untyped-def]
        return "The company operates three plants in India. [chunk-1]"

    monkeypatch.setattr(llm, "tool_call", fake_tool_call)
    monkeypatch.setattr(grounding, "support_check", lambda _c, _e: (True, 0.9))

    cfg = _settings(anthropic_model_strong="claude-opus-pinned-1")
    answer = agent.run_agent("What does the document report?", ctx, settings=cfg)

    assert isinstance(answer.version_manifest, VersionManifest)
    assert answer.version_manifest == build_version_manifest(cfg)
    assert answer.version_manifest.llm_model_strong == "claude-opus-pinned-1"
    assert answer.version_manifest.prompt_version == PROMPT_VERSION


def test_agent_answer_has_default_manifest() -> None:
    """Any AgentAnswer construction carries a manifest without extra wiring."""
    answer = AgentAnswer(
        question="q",
        answer_text="",
        grounded=GroundedAnswer(abstained=True, abstention_reason="none"),
        abstained=True,
    )
    assert isinstance(answer.version_manifest, VersionManifest)
    assert answer.version_manifest.prompt_version == PROMPT_VERSION


# ── ChatResponse surfaces the manifest ──────────────────────────────────────────


def _grounded_answer() -> AgentAnswer:
    citation = Citation(
        chunk_id="chunk-1",
        source_class=SourceClass.document,
        page_start=5,
        section="Financials",
        excerpt="The company operates three plants.",
    )
    grounded = GroundedAnswer(
        claims=[GroundedClaim(text="A grounded statement.", citations=[citation])],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text="A grounded statement.",
        grounded=grounded,
        citations=[citation],
        abstained=False,
        tool_calls_used=1,
        version_manifest=build_version_manifest(_settings()),
    )


def test_chat_response_carries_version_manifest() -> None:
    """POST /chat surfaces the answer's version manifest on the response body."""
    sample = (
        Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"
    ).read_bytes()

    store = InMemoryDocumentStore()
    _, stored = ingest_document(sample, "tiger.html", store)

    app = create_app()
    override_auth_admin(app)
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_agent_runner] = lambda: (lambda q, s: _grounded_answer())

    client = TestClient(app)
    resp = client.post(
        "/chat",
        json={"question": "What does the document report?", "doc_version": stored.doc_version},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "versions" in body, "ChatResponse must surface the reproducibility manifest"
    versions = body["versions"]
    expected = build_version_manifest(_settings())
    assert versions["llm_model_strong"] == expected.llm_model_strong
    assert versions["embedding_model"] == expected.embedding_model
    assert versions["primary_parser"] == expected.primary_parser
    assert versions["prompt_version"] == PROMPT_VERSION
    assert versions["app_version"] == expected.app_version


# ── Trace records the manifest ──────────────────────────────────────────────────


def test_request_trace_records_manifest() -> None:
    """The M7.1 request trace folds in the answer's prompt/app version."""
    answer = _grounded_answer()
    with request_trace("chat") as trace:
        trace_from_agent_answer(trace, answer)
    assert trace.version_manifest == answer.version_manifest
    fields = trace.log_fields()
    assert fields["prompt_version"] == PROMPT_VERSION
    assert fields["app_version"] == answer.version_manifest.app_version
