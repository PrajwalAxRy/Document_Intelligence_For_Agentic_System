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

import pytest
from fastapi import FastAPI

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


def override_auth_admin(app: FastAPI) -> None:
    """Authenticate every request on ``app`` as an in-scope admin (Milestone 7.3).

    Auth is ON by default (secure), so the M5.x / M7.1 API tests — which predate
    auth and drive the endpoints without a credential — would otherwise all 401.
    Rather than disabling auth globally (which would defeat the point and hide
    regressions), each such test authenticates via this dependency override: it
    swaps the principal resolver for one returning a wildcard-scope admin, and
    uses a fresh in-memory audit store so audit assertions stay isolated per test.
    Real authn/authz enforcement is exercised directly in ``test_security.py``.
    """
    from app.api.security import (
        SCOPE_ALL,
        Principal,
        get_audit_store,
        get_current_principal,
    )
    from app.core.audit import InMemoryAuditStore

    admin = Principal(
        principal_id="test-admin",
        roles=frozenset({"admin"}),
        allowed_doc_ids=frozenset({SCOPE_ALL}),
    )
    app.dependency_overrides[get_current_principal] = lambda: admin
    app.dependency_overrides[get_audit_store] = lambda: InMemoryAuditStore()


@pytest.fixture(autouse=True)
def _reset_process_cache() -> None:
    """Reset the process-wide artifact cache before every test (Milestone 7.2).

    ``retrieve()`` / embedding / parse / summary paths route through a module
    singleton cache (:func:`app.core.cache.get_cache`). Without a reset, a cached
    result from one test (e.g. query ``q`` on ``doc_version=v1``) would be served
    to another test using the same key but a different fixture — a false hit. We
    drop the singleton so each test starts from a cold, hermetic cache.
    """
    from app.core.cache import set_cache

    set_cache(None)
