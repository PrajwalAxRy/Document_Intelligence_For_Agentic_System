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
