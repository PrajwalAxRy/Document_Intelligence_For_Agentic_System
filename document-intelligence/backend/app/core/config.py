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
    primary_parser: str = "mistral"
    fallback_parser: str = "docling"

    # --- Embeddings ---
    embedding_provider: EmbeddingProvider = EmbeddingProvider.openai
    openai_embedding_model: str = "text-embedding-3-large"
    voyageai_api_key: str = Field(default="", alias="VOYAGEAI_API_KEY")
    voyageai_embedding_model: str = "voyage-finance-2"

    # --- Reranker ---
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")
    cohere_rerank_model: str = "rerank-english-v3.0"
    reranker_enabled: bool = True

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

    # --- Feature flags ---
    hyde_enabled: bool = False  # off by default — fabricates numbers on financial docs

    # --- App ---
    log_level: str = "INFO"
    environment: str = "development"

    @model_validator(mode="after")
    def _check_required_keys(self) -> "Settings":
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
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
