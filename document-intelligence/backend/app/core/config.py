"""Application settings — the single, validated source of runtime configuration.

All tunables (LLM/embedding/parser providers and keys, retrieval + judge + agent
knobs, caching, security/auth, and feature flags) live on one Pydantic-settings
:class:`Settings` model, loaded from the environment / ``.env`` and cached via
:func:`get_settings`. A ``model_validator`` enforces cross-field invariants
(required provider key present; auth refused-off and the dev auth bypass both
refused outside development).

Feature-flag defaults are safety-critical and asserted by the config tests
(``backend/tests/test_config.py``): ``hyde_enabled`` is OFF by default (HyDE
fabricates numbers on financial docs), ``web_search_enabled`` is OFF (web facts
are a distinct source class, never a silent override), ``auth_enabled`` is ON
(RHPs are confidential) and cannot be turned off outside development, and the dev
auth bypass (``auth_dev_bypass``) is refused by the ``model_validator`` outside a
development environment — each of these is
covered by an explicit test so neutering a guard turns the suite red, not green.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(StrEnum):
    anthropic = "anthropic"
    openai = "openai"


class EmbeddingProvider(StrEnum):
    openai = "openai"
    voyageai = "voyageai"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM ---
    llm_provider: LLMProvider = LLMProvider.anthropic
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model_strong: str = "claude-opus-4-8"
    anthropic_model_routine: str = "claude-sonnet-4-6"
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = "gpt-4o"

    # --- OCR / Parsing ---
    mistral_api_key: str = Field(default="", alias="MISTRAL_API_KEY")
    mistral_ocr_model: str = "mistral-ocr-4-0"
    # Selects the parser honored by app.ingestion.parser.get_parser in the REAL
    # ingest path. Default "auto" = content-based detection (HTML vs text), which
    # is the parser that actually ships today; explicit "html"/"text" force a
    # parser. The live-OCR keys ("mistral"/"docling") are recognized but raise
    # ParserNotImplementedError until their adapters land — a loud error, never a
    # silent wrong parser. This default FLIPS to "mistral" once the live OCR
    # adapter is implemented (Milestones 1.2/1.3).
    primary_parser: str = "auto"
    fallback_parser: str = "docling"

    # --- Parse QA gate (Milestone 1.4) ---
    # MANDATORY post-parse validation before indexing. Blocks/pages whose parse
    # confidence falls below this floor are flagged for human review (not, by
    # itself, a gate failure). A conservative floor: only genuinely low-confidence
    # content trips it, so clean parses (confidence 1.0) never spuriously flag.
    parse_qa_confidence_floor: float = 0.5
    # Enforcement policy for a HARD gate failure (arithmetic contradiction / zero
    # coverage). Default conservative: True => a failing version is marked
    # needs-review and its parse is NOT indexed silently. Flip off only to observe
    # the gate without blocking (e.g. during a parser bake-off).
    parse_qa_block_on_fail: bool = True

    # --- Embeddings ---
    embedding_provider: EmbeddingProvider = EmbeddingProvider.openai
    openai_embedding_model: str = "text-embedding-3-large"
    voyageai_api_key: str = Field(default="", alias="VOYAGEAI_API_KEY")
    voyageai_embedding_model: str = "voyage-finance-2"

    # --- Reranker ---
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")
    cohere_rerank_model: str = "rerank-english-v3.0"
    reranker_enabled: bool = True
    # Selects the reranker implementation by name (swappable seam, parity with
    # primary_parser / web_search_provider). Default "cohere" = Cohere Rerank
    # (model id ``rerank-english-v3.0``, set via ``cohere_rerank_model`` above).
    # An unknown/unimplemented name is refused loudly by resolve_reranker_by_name
    # rather than silently falling back, so a misconfiguration is caught.
    reranker_provider: str = "cohere"

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    qdrant_collection: str = "rhp_chunks"

    # --- Postgres ---
    postgres_dsn: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/document_intelligence",
        alias="POSTGRES_DSN",
    )

    # --- Web search (agent tool) ---
    # Off by default: the system must run with no web key. Web-sourced facts are a
    # DISTINCT cited source class and must never silently override document facts.
    web_search_enabled: bool = False
    web_search_provider: str = "null"  # swappable; "null" returns no results

    # --- LLM-as-judge panel (Milestone 6.2) ---
    # A judge PANEL of >=3 members reduces single-judge self-preference bias
    # (FACTS Grounding, arXiv:2501.03200). Since only Anthropic keys exist, panel
    # diversity comes from distinct model / temperature / prompt-variant configs
    # rather than distinct vendors. Each entry is "model[:variant]" where variant
    # is one of the prompt variants in app.reasoning.judge.PROMPT_VARIANTS; an
    # optional trailing "@<temp>" overrides the judge temperature for that member,
    # e.g. "claude-opus-4-8:strict@0.0". The list is config-driven and swappable.
    judge_panel_models: list[str] = Field(
        default_factory=lambda: [
            "claude-opus-4-8:strict",
            "claude-opus-4-8:balanced@0.3",
            "claude-sonnet-4-6:strict",
        ]
    )
    # Cheap inline single-judge check uses the routine (Sonnet) model by default.
    judge_inline_model: str = "claude-sonnet-4-6:balanced"
    # Master toggle for panel judging. Off => callers must fall back to the
    # deterministic scorer / single inline judge. Default on: the panel is the
    # calibrated, high-stakes path.
    judge_panel_enabled: bool = True

    # --- Agent orchestrator ---
    # Hard cap on total tool calls per question — the loop guard against runaway
    # tool use. On exceeding the budget the agent stops gracefully (answers from
    # gathered evidence or abstains) rather than looping forever.
    agent_max_tool_calls: int = 12

    # --- Caching (Milestone 7.2) ---
    # Content-addressed caches for expensive artifacts: parses, embeddings,
    # summaries, and repeated retrievals. Keys are deterministic hashes of the
    # semantically-relevant inputs so identical inputs always resolve to the same
    # entry. Off => every call recomputes (no cache side effects), which is the
    # reference path for correctness comparisons.
    cache_enabled: bool = True
    # Backend for the process-wide cache: "memory" (in-process dict, cleared on
    # restart) or "disk" (content-addressed files under ``cache_dir``, survive
    # restarts and share across processes). Redis is a documented future backend
    # (add a RedisCache satisfying the Cache protocol) — not built here.
    cache_backend: str = "memory"  # memory | disk
    # Directory for the disk backend. Ignored when cache_backend="memory".
    cache_dir: str = ".cache/rhp"

    # --- Security / access control (Milestone 7.3) ---
    # RHPs are CONFIDENTIAL pre-listing documents; access control + audit are the
    # point, so auth is ON by default and cannot be disabled in a non-development
    # environment: the model_validator below REFUSES auth_enabled=False unless
    # environment=="development", so AUTH_ENABLED=false ENVIRONMENT=production fails
    # at startup rather than silently opening the corpus. AuthN is bearer-token
    # based (opaque tokens hashed at rest); AuthZ scopes each principal to a set of
    # document ids (deny-by-default).
    auth_enabled: bool = True
    # Local-only escape hatch: when BOTH auth is enabled AND this is set, requests
    # with no credential resolve to a dev "admin" principal. It exists purely so a
    # developer can poke the API by hand without minting a token; it must never be
    # set in a shared/prod environment. Defaults to secure (off), and is refused
    # unless environment=="development" (see the validator below).
    auth_dev_bypass: bool = False
    # Whether ``/metrics`` requires authentication. Metrics carry only aggregate
    # rates/counts (never document content or PII — see app.core.tracing), so the
    # default is to leave the scrape endpoint open for an in-cluster Prometheus and
    # instead firewall it at the network layer. Flip on to require a bearer token.
    metrics_require_auth: bool = False

    # --- Human-in-the-loop review (Milestone 7.4) ---
    # Role a principal must hold to act on the review queue (list/approve/edit/
    # reject). Deny-by-default: a principal lacking this role gets 403 on every
    # review route. Admins are always authorized.
    reviewer_role: str = "reviewer"
    # Target file for reviewer-approved/edited GOLDEN labels. Kept DISTINCT from
    # the signed-off seed set (``eval/golden/seed_v0.2.json``) so the review loop
    # never mutates the seed; appends land in their own reviewed golden file. A
    # Postgres-backed golden target is the infra swap (GoldenAppendTarget protocol).
    reviewed_golden_path: str = "eval/golden/reviewed_appends.json"

    # --- Feature flags ---
    hyde_enabled: bool = False  # off by default — fabricates numbers on financial docs

    # --- App ---
    log_level: str = "INFO"
    environment: str = "development"

    @model_validator(mode="after")
    def _check_required_keys(self) -> Settings:
        provider = self.llm_provider
        if provider == LLMProvider.anthropic and not self.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required when llm_provider=anthropic. "
                "Set it in your .env file."
            )
        if provider == LLMProvider.openai and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when llm_provider=openai. " "Set it in your .env file."
            )
        if not self.auth_enabled and self.environment != "development":
            raise ValueError(
                "auth_enabled=False fully opens the confidential RHP corpus to "
                "unauthenticated callers and refuses to run outside a development "
                f"environment (environment={self.environment!r}). Set AUTH_ENABLED=true "
                "(or run with ENVIRONMENT=development for a local open run)."
            )
        if self.auth_dev_bypass and self.environment != "development":
            raise ValueError(
                "auth_dev_bypass is a local-only escape hatch and refuses to run "
                f"outside a development environment (environment={self.environment!r}). "
                "Unset AUTH_DEV_BYPASS or mint a real token."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
