"""Release version pinning & reproducibility manifest (Milestone 7.5).

Every answer this system emits must be *reproducible* and *auditable*: a reviewer
looking at an answer months later needs to know exactly which models, parser, and
prompts produced it. This module is the single source of truth for those pinned
versions and assembles them into a lightweight, deterministic
:class:`VersionManifest` that is stamped onto every :class:`~app.models.agent.AgentAnswer`
(and surfaced on :class:`~app.models.api.ChatResponse` and the M7.1 request trace).

What is pinned
--------------
- **Model ids** — the Anthropic strong/routine models, the embedding model, the
  rerank model, and the OCR model. All are read from :class:`~app.core.config.Settings`
  so a config-driven swap is reflected in the manifest without code changes.
- **Parser selection** — the primary + fallback parser ids from settings.
- **Prompt version** — :data:`PROMPT_VERSION`, the single constant every prompt
  surface in :mod:`app.reasoning` is versioned against. Bump it whenever a prompt
  that materially changes outputs is edited, so answers produced before/after are
  distinguishable in the audit trail.
- **App version + git revision** — the packaged app version (from the installed
  distribution metadata, falling back to the pinned constant) and the current git
  commit, resolved best-effort. The git revision is optional: it is *not* required
  for reproducibility of the model/prompt surface and is deliberately excluded
  from equality so the manifest stays stable in tests and across environments
  where git metadata is absent.

Determinism
-----------
:func:`build_version_manifest` is a pure projection of ``Settings`` plus module
constants — same settings in, identical manifest out (git revision aside, which is
resolved once and cached). No I/O beyond the one cached git lookup, no clocks, no
randomness. This is what makes an answer's stamped manifest a stable audit key.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from importlib import metadata

from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings

# ── Pinned constants ─────────────────────────────────────────────────────────────

# The prompt-suite version. This is the ONE constant every prompt surface in
# app.reasoning (agent system prompt, grounding, summarizer, judge, numeric) is
# versioned against. Bump it (e.g. "2025.07-1" -> "2025.07-2") whenever a prompt
# that materially changes model outputs is edited, so answers produced before and
# after the edit are distinguishable in the reproducibility manifest. Keep it a
# plain string so it flows verbatim into the manifest and the trace.
PROMPT_VERSION = "2026.07-2"

# Fallback app version, used only when the installed distribution metadata cannot
# be read (e.g. running from a source tree that was never `pip install`-ed). Keep
# in sync with backend/pyproject.toml [project].version.
_FALLBACK_APP_VERSION = "0.1.0"

# Distribution name as declared in pyproject.toml [project].name.
_DIST_NAME = "document-intelligence"


class VersionManifest(BaseModel):
    """The pinned versions that produced an answer — an auditable reproducibility key.

    Recorded on every answer so that, given the manifest, the exact model/parser/
    prompt configuration behind an answer is unambiguous. Two answers produced by
    the same release carry equal manifests (``git_revision`` excluded — see below),
    which is what makes the manifest a stable audit key rather than a per-request
    fingerprint.

    The model is frozen: an answer's provenance stamp must not be mutated after the
    fact.
    """

    model_config = {"frozen": True}

    # Model ids (config-driven, swappable).
    llm_model_strong: str = Field(description="Anthropic 'strong' model (hard reasoning / judge).")
    llm_model_routine: str = Field(description="Anthropic 'routine' model (cheaper inline path).")
    embedding_model: str = Field(description="Embedding model id used for indexing/retrieval.")
    rerank_model: str = Field(description="Cross-encoder rerank model id.")
    ocr_model: str = Field(description="OCR/parse model id (primary parser's model).")

    # Parser selection.
    primary_parser: str = Field(description="Selected primary parser id.")
    fallback_parser: str = Field(description="Fallback parser id (confidence-routed).")

    # Prompt + app/git version.
    prompt_version: str = Field(
        description="Prompt-suite version (app.core.versioning.PROMPT_VERSION)."
    )
    app_version: str = Field(description="Packaged application version.")
    git_revision: str | None = Field(
        default=None,
        description=(
            "Git commit the process was built from, best-effort. Excluded from "
            "equality: it is not needed to reproduce the model/prompt surface and "
            "is often absent (packaged image, no .git)."
        ),
    )

    def __eq__(self, other: object) -> bool:
        """Equality ignores ``git_revision`` so the manifest is a stable audit key.

        Reproducibility is a function of the pinned models, parser, prompt, and app
        version — not the exact commit, which may be unavailable in a packaged
        environment. Two answers from the same release compare equal even if one
        was produced with git metadata present and the other without.
        """
        if not isinstance(other, VersionManifest):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())

    def _identity(self) -> tuple[str, ...]:
        return (
            self.llm_model_strong,
            self.llm_model_routine,
            self.embedding_model,
            self.rerank_model,
            self.ocr_model,
            self.primary_parser,
            self.fallback_parser,
            self.prompt_version,
            self.app_version,
        )


def _embedding_model(settings: Settings) -> str:
    """The active embedding model id for the configured provider.

    The manifest pins the model actually in use, so it follows the provider
    selection (OpenAI vs the finance-tuned VoyageAI challenger) rather than
    hard-coding one vendor.
    """
    from app.core.config import EmbeddingProvider

    if settings.embedding_provider == EmbeddingProvider.voyageai:
        return settings.voyageai_embedding_model
    return settings.openai_embedding_model


@lru_cache(maxsize=1)
def _app_version() -> str:
    """Resolve the packaged app version once (falls back to the pinned constant)."""
    try:
        return metadata.version(_DIST_NAME)
    except metadata.PackageNotFoundError:
        return _FALLBACK_APP_VERSION


@lru_cache(maxsize=1)
def _git_revision() -> str | None:
    """Resolve the current git commit best-effort; ``None`` when unavailable.

    Cached so the (single) subprocess call happens at most once per process and the
    manifest stays deterministic within a run. Any failure (no git, not a repo,
    binary missing) resolves to ``None`` — the revision is optional metadata, not a
    hard requirement for reproducibility.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rev = out.stdout.strip()
    return rev or None


def build_version_manifest(settings: Settings | None = None) -> VersionManifest:
    """Assemble the pinned :class:`VersionManifest` from settings + module constants.

    A pure, deterministic projection: the same ``settings`` always yields an equal
    manifest (``git_revision`` is resolved once and excluded from equality). This
    is called at answer-construction time so every answer carries the exact
    model/parser/prompt configuration that produced it.
    """
    cfg = settings or get_settings()
    return VersionManifest(
        llm_model_strong=cfg.anthropic_model_strong,
        llm_model_routine=cfg.anthropic_model_routine,
        embedding_model=_embedding_model(cfg),
        rerank_model=cfg.cohere_rerank_model,
        ocr_model=cfg.mistral_ocr_model,
        primary_parser=cfg.primary_parser,
        fallback_parser=cfg.fallback_parser,
        prompt_version=PROMPT_VERSION,
        app_version=_app_version(),
        git_revision=_git_revision(),
    )


__all__ = [
    "PROMPT_VERSION",
    "VersionManifest",
    "build_version_manifest",
]
