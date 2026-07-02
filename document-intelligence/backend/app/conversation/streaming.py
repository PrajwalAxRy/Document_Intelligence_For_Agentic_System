"""Server-Sent-Events streaming for chat answers (Milestone 5.2).

The agent (:func:`app.reasoning.agent.run_agent`) produces a complete, grounded
:class:`~app.models.agent.AgentAnswer` in one shot — it is not natively a token
stream. This module wraps that answer into an SSE event stream so the UI can
render incrementally and still receive an auditable, citation-carrying terminal
event:

- one or more ``token`` events, each an incremental segment of the answer text;
- exactly one terminal ``final`` event carrying the citations payload (every
  citation with its ``source_class`` so web facts stay a distinct class), the
  first-class ``abstained`` flag, the distinct ``source_classes`` that
  contributed, and the loop-guard bookkeeping;
- a ``done`` sentinel event so a consumer knows the stream closed cleanly.

The event *shape* is a small, stable contract. :func:`sse_events` yields already
-serialized ``text/event-stream`` frames; :func:`answer_events` yields the
structured events (used by :func:`sse_events` and directly by tests for
deterministic assembly). Segmentation is deterministic — a mocked agent in tests
yields exactly the same frames every run.

Abstention over the stream: an abstaining answer still streams its "I don't know"
message as ``token`` events and terminates with a ``final`` event whose
``abstained=True`` and whose ``citations`` list is empty — never a fabricated
citation.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from app.models.agent import AgentAnswer
from app.models.api import ChatCitation
from app.models.grounding import Citation

# SSE event names — the stream contract.
EVENT_TOKEN = "token"
EVENT_FINAL = "final"
EVENT_DONE = "done"


def _segments(text: str) -> list[str]:
    """Split answer text into deterministic incremental segments.

    Whitespace-preserving word chunks: each yielded segment reassembles to the
    exact original text when concatenated. A single-token stream (empty text)
    yields nothing, so an abstention with a message still streams while a truly
    empty answer produces no token events.
    """
    if not text:
        return []
    # Split keeping trailing whitespace on each word so concatenation is lossless.
    segments: list[str] = []
    current = ""
    for ch in text:
        current += ch
        if ch == " ":
            segments.append(current)
            current = ""
    if current:
        segments.append(current)
    return segments


def _chat_citation(c: Citation) -> ChatCitation:
    """Project an internal citation to the wire ChatCitation (shared with /chat)."""
    return ChatCitation(
        chunk_id=c.chunk_id,
        source_class=c.source_class,
        page_start=c.page_start,
        page_end=c.page_end,
        section=c.section,
        section_path=c.section_path,
        bbox=c.bbox,
        excerpt=c.excerpt,
        url=c.url,
    )


def _final_payload(answer: AgentAnswer) -> dict[str, object]:
    """Assemble the terminal event payload from a grounded agent answer."""
    citations = [_chat_citation(c).model_dump() for c in answer.citations]
    # SourceClass is a StrEnum, so sorting by value keeps a stable, string order.
    source_classes: list[str] = sorted({c.source_class.value for c in answer.citations})
    # An abstention never carries citations — enforce structurally here too.
    if answer.abstained:
        citations = []
        source_classes = []
    return {
        "abstained": answer.abstained,
        "citations": citations,
        "source_classes": source_classes,
        "tool_calls_used": answer.tool_calls_used,
        "budget_exceeded": answer.budget_exceeded,
    }


def answer_events(answer: AgentAnswer) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield structured ``(event_name, data)`` pairs for an agent answer.

    The stream is: N ``token`` events → one ``final`` event → one ``done``
    sentinel. Deterministic given the answer, so tests reassemble it exactly.
    """
    for segment in _segments(answer.answer_text):
        yield EVENT_TOKEN, {"text": segment}
    yield EVENT_FINAL, _final_payload(answer)
    yield EVENT_DONE, {}


def _frame(event: str, data: dict[str, object]) -> str:
    """Render one SSE frame (``event:`` + ``data:`` lines, blank-line terminated)."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def sse_events(answer: AgentAnswer) -> Iterator[str]:
    """Yield serialized ``text/event-stream`` frames for an agent answer."""
    for event, data in answer_events(answer):
        yield _frame(event, data)


__all__ = [
    "EVENT_TOKEN",
    "EVENT_FINAL",
    "EVENT_DONE",
    "answer_events",
    "sse_events",
]
