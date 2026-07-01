"""Shared pytest configuration.

Makes the test suite hermetic: unit tests must never depend on real API keys
being present in the environment (they are not, in CI). We inject harmless dummy
credentials at collection time — before any test module imports trigger a
``Settings`` instantiation — so ``get_settings()`` succeeds without secrets.

Tests that exercise live APIs are guarded separately by ``RUN_LIVE`` /
``skipif`` markers and supply real keys through the real environment.
"""

from __future__ import annotations

import os

# Set defaults at import time (conftest is imported before test modules). We use
# setdefault so a developer's real keys, if present, are left untouched.
_DUMMY_KEYS = {
    "ANTHROPIC_API_KEY": "test-anthropic-key",
    "OPENAI_API_KEY": "test-openai-key",
    "COHERE_API_KEY": "test-cohere-key",
    "MISTRAL_API_KEY": "test-mistral-key",
    "VOYAGEAI_API_KEY": "test-voyageai-key",
}
for _name, _value in _DUMMY_KEYS.items():
    os.environ.setdefault(_name, _value)

# The settings object is cached via lru_cache; clear it so any earlier import
# that may have populated the cache (with or without keys) is re-evaluated with
# the dummy credentials now in place.
try:  # pragma: no cover - defensive, import must succeed
    from app.core.config import get_settings

    get_settings.cache_clear()
except Exception:  # pragma: no cover
    pass
