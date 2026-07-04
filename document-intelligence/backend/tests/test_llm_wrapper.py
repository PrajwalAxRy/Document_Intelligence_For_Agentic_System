"""Tests for app/core/llm.py

Unit tests run without API keys. Live integration test is gated on RUN_LIVE=1.
"""

import os

import pytest
from app.core.config import Settings


def _live_settings() -> Settings:
    return Settings()  # reads from .env


# ── Unit tests (no API key needed) ────────────────────────────────────────────


def test_complete_import() -> None:
    from app.core import llm  # noqa: F401 — verify module loads cleanly

    assert callable(llm.complete)
    assert callable(llm.tool_call)
    assert callable(llm.embed)


class _Block:
    """A fake Anthropic content block (thinking/tool_use/text)."""

    def __init__(self, type_: str, text: str | None = None) -> None:
        self.type = type_
        if text is not None:
            self.text = text


def test_first_text_block_scans_past_non_text() -> None:
    """A non-text first block (thinking/tool_use) must not raise; the scanner finds
    the first actual text block (finding 5)."""
    from app.core.llm import _first_text_block

    content = [_Block("thinking"), _Block("text", "the answer")]
    assert _first_text_block(content) == "the answer"


def test_first_text_block_no_text_returns_empty() -> None:
    """No text block at all → empty string, not AttributeError."""
    from app.core.llm import _first_text_block

    assert _first_text_block([_Block("tool_use")]) == ""
    assert _first_text_block([]) == ""
    assert _first_text_block(None) == ""


class _FakeSettings:
    """A minimal settings stand-in with a bogus provider value.

    Used to prove dispatch fails loudly on an unsupported provider rather than
    silently routing to OpenAI (no API call is ever made).
    """

    def __init__(self) -> None:
        self.llm_provider = "not-a-provider"
        self.embedding_provider = "not-a-provider"


def test_complete_unsupported_provider_raises() -> None:
    from app.core.llm import complete

    with pytest.raises(ValueError, match="unsupported llm_provider"):
        complete(
            messages=[{"role": "user", "content": "hi"}],
            settings=_FakeSettings(),  # type: ignore[arg-type]
        )


def test_tool_call_unsupported_provider_raises() -> None:
    from app.core.llm import tool_call

    with pytest.raises(ValueError, match="unsupported llm_provider"):
        tool_call(
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            settings=_FakeSettings(),  # type: ignore[arg-type]
        )


def test_embed_unsupported_provider_raises() -> None:
    from app.core.llm import embed

    with pytest.raises(ValueError, match="unsupported embedding_provider"):
        embed(["hi"], settings=_FakeSettings())  # type: ignore[arg-type]


# ── Integration test (opt-in, requires ANTHROPIC_API_KEY in .env) ─────────────


@pytest.mark.skipif(
    os.getenv("RUN_LIVE") != "1",
    reason="Set RUN_LIVE=1 to run live LLM integration tests",
)
def test_llm_wrapper_live_complete() -> None:
    from app.core.llm import complete

    result = complete(
        messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        max_tokens=10,
        settings=_live_settings(),
    )
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.skipif(
    os.getenv("RUN_LIVE") != "1",
    reason="Set RUN_LIVE=1 to run live LLM integration tests",
)
def test_llm_wrapper_live_embed() -> None:
    from app.core.llm import embed

    vecs = embed(["Hello world"], settings=_live_settings())
    assert len(vecs) == 1
    assert len(vecs[0]) > 0
    assert all(isinstance(v, float) for v in vecs[0])
