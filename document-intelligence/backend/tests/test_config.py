"""Tests for app/core/config.py"""

import pytest
from app.core.config import LLMProvider, Settings
from pydantic import ValidationError


def _settings(monkeypatch: pytest.MonkeyPatch, **env_vars: str) -> Settings:
    """Build Settings from explicit env vars; clears any real .env influence."""
    base = {"ANTHROPIC_API_KEY": "sk-ant-test", "LLM_PROVIDER": "anthropic"}
    base.update(env_vars)
    for k, v in base.items():
        monkeypatch.setenv(k, v)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_defaults_load(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert s.llm_provider == LLMProvider.anthropic
    assert s.anthropic_model_routine == "claude-sonnet-4-6"
    assert s.anthropic_model_strong == "claude-opus-4-8"
    assert s.reranker_enabled is True
    assert s.hyde_enabled is False  # must be off by default


def test_missing_anthropic_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="ANTHROPIC_API_KEY"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_missing_openai_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_openai_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, LLM_PROVIDER="openai", OPENAI_API_KEY="sk-test")
    assert s.llm_provider == LLMProvider.openai


def test_hyde_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert s.hyde_enabled is False


def test_reranker_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, RERANKER_ENABLED="false")
    assert s.reranker_enabled is False


def test_reranker_provider_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reranker is selected by name; default is the Cohere adapter."""
    s = _settings(monkeypatch)
    assert s.reranker_provider == "cohere"


def test_parse_qa_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    # Sane, conservative Parse QA gate defaults (Milestone 1.4).
    assert 0.0 < s.parse_qa_confidence_floor < 1.0
    assert s.parse_qa_block_on_fail is True
    # HyDE invariant must remain intact alongside the new parse-QA config.
    assert s.hyde_enabled is False


def test_judge_panel_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    # >=3-member panel, config-driven and swappable (M6.2).
    assert len(s.judge_panel_models) >= 3
    assert s.judge_inline_model  # single inline judge model set
    assert s.judge_panel_enabled is True
    # HyDE invariant must remain intact alongside the new judge config.
    assert s.hyde_enabled is False


# ── Safety-critical defaults / invariants (docstring claims made true) ──────────


def test_auth_enabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # RHPs are confidential: auth is ON unless explicitly, insecurely disabled.
    s = _settings(monkeypatch)
    assert s.auth_enabled is True


def test_web_search_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # Web facts are a distinct source class and must never silently override docs.
    s = _settings(monkeypatch)
    assert s.web_search_enabled is False


def test_dev_bypass_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert s.auth_dev_bypass is False


def test_dev_bypass_refused_outside_development(monkeypatch: pytest.MonkeyPatch) -> None:
    # The local-only escape hatch must be refused outside development. Neutering
    # this guard turns THIS test red (it no longer silently all-greens).
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with pytest.raises(ValidationError, match="auth_dev_bypass"):
        Settings(auth_dev_bypass=True, environment="production", _env_file=None)  # type: ignore[call-arg]


def test_dev_bypass_allowed_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    # It IS permitted in development (the one place it exists for).
    s = _settings(monkeypatch, AUTH_DEV_BYPASS="true", ENVIRONMENT="development")
    assert s.auth_dev_bypass is True
    assert s.environment == "development"


def test_auth_disabled_refused_outside_development(monkeypatch: pytest.MonkeyPatch) -> None:
    # Disabling auth fully opens the confidential corpus; it must be refused in a
    # non-development environment. Neutering this guard turns THIS test red.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with pytest.raises(ValidationError, match="auth_enabled"):
        Settings(auth_enabled=False, environment="production", _env_file=None)  # type: ignore[call-arg]


def test_auth_disabled_allowed_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fully-open local run is permitted only in development (the one place for it).
    s = _settings(monkeypatch, AUTH_ENABLED="false", ENVIRONMENT="development")
    assert s.auth_enabled is False
    assert s.environment == "development"


def test_primary_parser_default_is_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default flips to an implemented, offline value ("auto" = content detection).
    # It flips to "mistral" only once the live OCR adapter lands.
    s = _settings(monkeypatch)
    assert s.primary_parser == "auto"
