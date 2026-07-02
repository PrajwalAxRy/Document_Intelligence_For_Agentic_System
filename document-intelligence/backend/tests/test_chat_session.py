"""Tests for Milestone 5.2 — Conversation state & streaming.

Run with ``pytest -k chat_session``. Fully hermetic: the app is driven through
:class:`fastapi.testclient.TestClient`; the document store, conversation store,
and (history-aware) session agent runner are injected via
``app.dependency_overrides`` so there is no live DB, Qdrant, LLM, or API key.
``run_agent`` itself is never invoked — the runner is mocked.

Coverage (maps to the milestone DoD):
- create session → turn 1 → turn 2: history persisted, and the agent receives
  turn-1 context on turn 2 (multi-turn retains context);
- per-session document scoping: a session bound to version A never leaks into a
  session bound to version B;
- SSE streaming: consuming the stream reassembles the full answer text and a
  terminal ``final`` event carries citations (with source_class) + abstention;
- abstention over the stream: an abstaining agent streams cleanly with an
  abstention indicator and no fabricated citation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import (
    get_conversation_store,
    get_document_store,
    get_session_agent_runner,
)
from app.conversation.store import InMemoryConversationStore
from app.ingestion.service import ingest_document
from app.ingestion.store import InMemoryDocumentStore, StoredDocument
from app.models.agent import AgentAnswer
from app.models.conversation import Message
from app.models.grounding import (
    Citation,
    GroundedAnswer,
    GroundedClaim,
    SourceClass,
)
from fastapi.testclient import TestClient

from tests.conftest import override_auth_admin

_SAMPLE_HTML = Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"


def _sample_bytes() -> bytes:
    return _SAMPLE_HTML.read_bytes()


def _doc_citation(chunk_id: str = "chunk-abc") -> Citation:
    return Citation(
        chunk_id=chunk_id,
        source_class=SourceClass.document,
        page_start=1,
        page_end=1,
        section="Overview",
        section_path="Doc > Overview",
        bbox=[1.0, 2.0, 3.0, 4.0],
        excerpt="Revenue grew 24% in FY23.",
    )


def _grounded_answer(text: str = "Revenue grew 24% in FY23.") -> AgentAnswer:
    doc = _doc_citation()
    web = Citation(
        chunk_id="web-0",
        source_class=SourceClass.web,
        url="https://example.com/context",
        excerpt="External context.",
    )
    grounded = GroundedAnswer(
        claims=[GroundedClaim(text=text, citations=[doc])],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text=text,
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
def conversations() -> InMemoryConversationStore:
    return InMemoryConversationStore()


@pytest.fixture
def stored_sample(store: InMemoryDocumentStore) -> StoredDocument:
    _, stored = ingest_document(_sample_bytes(), "tiger.html", store)
    return stored


class _RecordingRunner:
    """A mocked session agent runner that records the history it was handed.

    Stands in for :func:`app.reasoning.agent.run_agent` so tests can assert what
    prior-turn context the agent received, without any LLM.
    """

    def __init__(self, answer: AgentAnswer) -> None:
        self.answer = answer
        self.calls: list[tuple[str, str, list[Message]]] = []

    def __call__(
        self, question: str, stored: StoredDocument, history: list[Message]
    ) -> AgentAnswer:
        self.calls.append((question, stored.doc_version, list(history)))
        return self.answer


def _client(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    runner: _RecordingRunner,
) -> TestClient:
    app = create_app()
    override_auth_admin(app)
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_conversation_store] = lambda: conversations
    app.dependency_overrides[get_session_agent_runner] = lambda: runner
    return TestClient(app)


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    """Parse a raw SSE body into ``(event, data)`` pairs."""
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = line[len("data: ") :]
        events.append((event, json.loads(data) if data else {}))
    return events


# ── Multi-turn context retention ────────────────────────────────────────────────


def test_chat_session_multi_turn_retains_context(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    stored_sample: StoredDocument,
) -> None:
    runner = _RecordingRunner(_grounded_answer())
    client = _client(store, conversations, runner)

    created = client.post("/sessions", json={"doc_version": stored_sample.doc_version})
    assert created.status_code == 200
    sid = created.json()["conversation_id"]

    t1 = client.post(f"/sessions/{sid}/chat", json={"question": "What was FY23 revenue?"})
    assert t1.status_code == 200

    t2 = client.post(f"/sessions/{sid}/chat", json={"question": "And how did it grow?"})
    assert t2.status_code == 200

    # Turn 1 saw no prior history; turn 2 must have received turn-1 context.
    assert len(runner.calls) == 2
    _, _, hist1 = runner.calls[0]
    q2, _, hist2 = runner.calls[1]
    assert hist1 == []
    assert q2 == "And how did it grow?"
    # Prior history contains turn 1's user question AND the assistant answer.
    contents = [m.content for m in hist2]
    assert "What was FY23 revenue?" in contents
    assert any("Revenue grew 24%" in c for c in contents)

    # History persisted: 2 turns each (user + assistant) = 4 messages.
    hist = client.get(f"/sessions/{sid}/history")
    assert hist.status_code == 200
    messages = hist.json()["messages"]
    assert len(messages) == 4
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]


def test_chat_session_persists_citations_in_history(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    stored_sample: StoredDocument,
) -> None:
    runner = _RecordingRunner(_grounded_answer())
    client = _client(store, conversations, runner)
    sid = client.post("/sessions", json={"doc_version": stored_sample.doc_version}).json()[
        "conversation_id"
    ]
    client.post(f"/sessions/{sid}/chat", json={"question": "revenue?"})

    messages = client.get(f"/sessions/{sid}/history").json()["messages"]
    assistant = messages[1]
    assert assistant["abstained"] is False
    classes = assistant["source_classes"]
    assert "document" in classes
    assert "web" in classes  # web fact stays a distinct class in history


# ── Per-session document scoping ────────────────────────────────────────────────


def test_chat_session_doc_scoping_no_leak(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
) -> None:
    # Two distinct versions in the store.
    _, stored_a = ingest_document(_sample_bytes(), "tiger.html", store)
    _, stored_b = ingest_document(b"<html><body><p>Other doc B.</p></body></html>", "b.html", store)
    assert stored_a.doc_version != stored_b.doc_version

    runner = _RecordingRunner(_grounded_answer())
    client = _client(store, conversations, runner)

    sid_a = client.post("/sessions", json={"doc_version": stored_a.doc_version}).json()[
        "conversation_id"
    ]
    sid_b = client.post("/sessions", json={"doc_version": stored_b.doc_version}).json()[
        "conversation_id"
    ]

    client.post(f"/sessions/{sid_a}/chat", json={"question": "A question"})
    client.post(f"/sessions/{sid_b}/chat", json={"question": "B question"})

    # Each turn ran against its own bound version — no cross-version leakage.
    q_a, ver_a, _ = runner.calls[0]
    q_b, ver_b, _ = runner.calls[1]
    assert ver_a == stored_a.doc_version
    assert ver_b == stored_b.doc_version

    # Session B's history never contains session A's turns.
    hist_b = client.get(f"/sessions/{sid_b}/history").json()["messages"]
    assert all("A question" not in m["content"] for m in hist_b)
    assert any(m["content"] == "B question" for m in hist_b)


def test_chat_session_create_unknown_version_is_404(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
) -> None:
    runner = _RecordingRunner(_grounded_answer())
    client = _client(store, conversations, runner)
    resp = client.post("/sessions", json={"doc_version": "v-missing"})
    assert resp.status_code == 404
    assert resp.json()["error"] == "version_not_found"


def test_chat_session_unknown_session_is_404(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
) -> None:
    runner = _RecordingRunner(_grounded_answer())
    client = _client(store, conversations, runner)
    resp = client.post("/sessions/conv-nope/chat", json={"question": "q"})
    assert resp.status_code == 404
    assert resp.json()["error"] == "session_not_found"


# ── SSE streaming ───────────────────────────────────────────────────────────────


def test_chat_session_stream_assembles_full_answer_and_citations(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    stored_sample: StoredDocument,
) -> None:
    answer_text = "Revenue grew 24% in FY23 across all segments."
    runner = _RecordingRunner(_grounded_answer(answer_text))
    client = _client(store, conversations, runner)
    sid = client.post("/sessions", json={"doc_version": stored_sample.doc_version}).json()[
        "conversation_id"
    ]

    with client.stream(
        "POST", f"/sessions/{sid}/chat/stream", json={"question": "revenue?"}
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    events = _parse_sse(body)
    token_events = [d for e, d in events if e == "token"]
    final_events = [d for e, d in events if e == "final"]
    done_events = [e for e, _ in events if e == "done"]

    # Incremental tokens reassemble to the full answer text.
    assembled = "".join(d["text"] for d in token_events)
    assert assembled == answer_text
    assert len(token_events) > 1  # genuinely incremental

    # Exactly one terminal final event carrying the citations payload.
    assert len(final_events) == 1
    final = final_events[0]
    assert final["abstained"] is False
    assert len(final["citations"]) == 2
    assert final["citations"][0]["source_class"] == "document"
    assert final["citations"][0]["page_start"] == 1
    assert "web" in final["source_classes"]
    assert "document" in final["source_classes"]
    assert done_events == ["done"]


def test_chat_session_stream_persists_turn(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    stored_sample: StoredDocument,
) -> None:
    runner = _RecordingRunner(_grounded_answer("Streamed answer."))
    client = _client(store, conversations, runner)
    sid = client.post("/sessions", json={"doc_version": stored_sample.doc_version}).json()[
        "conversation_id"
    ]

    with client.stream(
        "POST", f"/sessions/{sid}/chat/stream", json={"question": "revenue?"}
    ) as resp:
        _ = "".join(resp.iter_text())

    messages = client.get(f"/sessions/{sid}/history").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "Streamed answer."


def test_chat_session_stream_abstention_no_fabricated_citation(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    stored_sample: StoredDocument,
) -> None:
    runner = _RecordingRunner(_abstained_answer())
    client = _client(store, conversations, runner)
    sid = client.post("/sessions", json={"doc_version": stored_sample.doc_version}).json()[
        "conversation_id"
    ]

    with client.stream(
        "POST", f"/sessions/{sid}/chat/stream", json={"question": "unknowable?"}
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    events = _parse_sse(body)
    final_events = [d for e, d in events if e == "final"]
    done_events = [e for e, _ in events if e == "done"]

    # Stream terminates cleanly with a first-class abstention and NO citations.
    assert len(final_events) == 1
    assert final_events[0]["abstained"] is True
    assert final_events[0]["citations"] == []
    assert final_events[0]["source_classes"] == []
    assert done_events == ["done"]

    # The abstention message still streamed as tokens (a real answer body).
    token_text = "".join(d["text"] for e, d in events if e == "token")
    assert token_text.strip()  # non-empty abstention message


def test_chat_session_stream_context_retained_across_turns(
    store: InMemoryDocumentStore,
    conversations: InMemoryConversationStore,
    stored_sample: StoredDocument,
) -> None:
    runner = _RecordingRunner(_grounded_answer("First answer."))
    client = _client(store, conversations, runner)
    sid = client.post("/sessions", json={"doc_version": stored_sample.doc_version}).json()[
        "conversation_id"
    ]

    with client.stream(
        "POST", f"/sessions/{sid}/chat/stream", json={"question": "turn one?"}
    ) as resp:
        _ = "".join(resp.iter_text())
    with client.stream(
        "POST", f"/sessions/{sid}/chat/stream", json={"question": "turn two?"}
    ) as resp:
        _ = "".join(resp.iter_text())

    # Turn 2 (streamed) received turn-1 history.
    _, _, hist2 = runner.calls[1]
    assert any(m.content == "turn one?" for m in hist2)
