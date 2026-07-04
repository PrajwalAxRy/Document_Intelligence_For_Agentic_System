"""Tests for Milestone 7.3 — Security, PII & Access Control.

Run with ``pytest -k security``. Fully hermetic: no live IdP, no DB, no LLM, no
API keys. Auth is exercised for REAL (the ``get_current_principal`` dependency is
NOT overridden here) against an in-memory :class:`PrincipalProvider` seeded with
two analysts scoped to disjoint documents plus an admin — the authz matrix. Only
the document store, agent runner, and audit store are injected via
``app.dependency_overrides``.

Coverage (maps to the milestone DoD):
- **401** — a request with no credential, and with an invalid token;
- **403** — an authenticated principal reaching an out-of-scope document, across
  summary / chat / sessions;
- **authz matrix** — two principals with different scopes; allowed cells → 200,
  denied cells → 403;
- **audit** — both a successful access AND a denial are recorded in the queryable
  :class:`AuditStore` with principal + document + timestamp + outcome;
- **redaction** — bearer tokens, API-key-shaped secrets, and raw document text
  never appear in captured audit/trace log output.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import get_agent_runner, get_document_store
from app.api.security import (
    Principal,
    get_audit_store,
    get_principal_provider,
    hash_token,
)
from app.core.audit import AuditOutcome, InMemoryAuditStore
from app.core.redaction import redact_secret, scrub
from app.ingestion.service import ingest_document
from app.ingestion.store import InMemoryDocumentStore, StoredDocument
from app.models.agent import AgentAnswer
from app.models.grounding import (
    Citation,
    GroundedAnswer,
    GroundedClaim,
    SourceClass,
)
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

_SAMPLE_HTML = Path(__file__).resolve().parents[2] / "eval" / "sample_docs" / "tiger.html"


# ── Seeded principals (the authz matrix) ─────────────────────────────────────────

_ALICE = Principal(
    principal_id="analyst-alice",
    roles=frozenset({"analyst"}),
    allowed_doc_ids=frozenset({"doc-alpha"}),
)
_BOB = Principal(
    principal_id="analyst-bob",
    roles=frozenset({"analyst"}),
    allowed_doc_ids=frozenset({"doc-beta"}),
)

_TOKENS = {
    "tok-alice": _ALICE,
    "tok-bob": _BOB,
}


class _StubProvider:
    """In-memory token→principal provider seeded with the test matrix (no IdP)."""

    def __init__(self) -> None:
        self._by_hash = {hash_token(t): p for t, p in _TOKENS.items()}

    def resolve(self, token: str) -> Principal | None:
        return self._by_hash.get(hash_token(token))


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ── Builders ─────────────────────────────────────────────────────────────────────


def _grounded_answer() -> AgentAnswer:
    doc = Citation(
        chunk_id="chunk-abc",
        source_class=SourceClass.document,
        page_start=1,
        section="Overview",
        excerpt="Revenue grew 24% in FY23.",
    )
    grounded = GroundedAnswer(
        claims=[GroundedClaim(text="Revenue grew 24% in FY23.", citations=[doc])],
        abstained=False,
        confidence=0.9,
    )
    return AgentAnswer(
        question="q",
        answer_text="Revenue grew 24% in FY23.",
        grounded=grounded,
        citations=[doc],
        abstained=False,
        tool_calls_used=1,
    )


@pytest.fixture
def store() -> InMemoryDocumentStore:
    return InMemoryDocumentStore()


@pytest.fixture
def audit() -> InMemoryAuditStore:
    return InMemoryAuditStore()


def _client(store: InMemoryDocumentStore, audit: InMemoryAuditStore) -> TestClient:
    """Build a client with REAL auth (stub provider) + injected store/audit/agent."""
    app = create_app()
    app.dependency_overrides[get_principal_provider] = lambda: _StubProvider()
    app.dependency_overrides[get_audit_store] = lambda: audit
    app.dependency_overrides[get_document_store] = lambda: store
    app.dependency_overrides[get_agent_runner] = lambda: (lambda q, s: _grounded_answer())
    return TestClient(app)


def _ingest(store: InMemoryDocumentStore, doc_id: str) -> StoredDocument:
    """Ingest the sample doc into ``store`` under logical ``doc_id``."""
    _, stored = ingest_document(_SAMPLE_HTML.read_bytes(), "tiger.html", store)
    rekeyed = StoredDocument(
        doc_id=doc_id,
        doc_version=stored.doc_version,
        filename=stored.filename,
        parser=stored.parser,
        total_pages=stored.total_pages,
        raw=stored.raw,
        parsed=stored.parsed,
    )
    store.put(rekeyed)
    return rekeyed


# ── 401: missing / invalid credential ────────────────────────────────────────────


def test_security_missing_credential_is_401(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    resp = client.get(f"/documents/{stored.doc_id}/summary")  # no Authorization header
    assert resp.status_code == 401
    assert resp.json()["error"] == "unauthorized"


def test_security_invalid_credential_is_401(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    resp = client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer("not-a-real-token"))
    assert resp.status_code == 401
    assert resp.json()["error"] == "unauthorized"


def test_security_malformed_authorization_header_is_401(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    # Wrong scheme (Basic, not Bearer) → treated as missing → 401.
    resp = client.get(
        f"/documents/{stored.doc_id}/summary", headers={"Authorization": "Basic tok-alice"}
    )
    assert resp.status_code == 401


# ── 403: out-of-scope document ────────────────────────────────────────────────────


def test_security_out_of_scope_document_is_403_summary(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    # Bob is scoped to doc-beta only; alpha is out of scope.
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    resp = client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer("tok-bob"))
    assert resp.status_code == 403
    assert resp.json()["error"] == "forbidden"


def test_security_out_of_scope_document_is_403_chat(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    resp = client.post(
        "/chat",
        json={"question": "revenue?", "doc_version": stored.doc_version},
        headers=_bearer("tok-bob"),
    )
    assert resp.status_code == 403


def test_security_out_of_scope_session_create_is_403(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    resp = client.post(
        "/sessions",
        json={"doc_version": stored.doc_version},
        headers=_bearer("tok-bob"),
    )
    assert resp.status_code == 403


# ── Authz matrix: two principals × two documents ──────────────────────────────────


def test_security_authz_matrix(store: InMemoryDocumentStore, audit: InMemoryAuditStore) -> None:
    """Alice→alpha allowed / Alice→beta denied; Bob→beta allowed / Bob→alpha denied."""
    alpha = _ingest(store, "doc-alpha")
    beta = _ingest(store, "doc-beta")

    # A summary must exist for the allowed cells to reach 200 (not 409).
    alpha.executive_summary = _exec_summary(alpha.doc_version)
    beta.executive_summary = _exec_summary(beta.doc_version)
    store.put(alpha)
    store.put(beta)

    client = _client(store, audit)

    cases = [
        ("tok-alice", alpha.doc_id, 200),
        ("tok-alice", beta.doc_id, 403),
        ("tok-bob", beta.doc_id, 200),
        ("tok-bob", alpha.doc_id, 403),
    ]
    for token, doc_id, expected in cases:
        resp = client.get(f"/documents/{doc_id}/summary", headers=_bearer(token))
        assert resp.status_code == expected, (token, doc_id, resp.status_code, resp.text)


def _exec_summary(doc_version: str):
    from app.models.summaries import (
        CitedClaim,
        ExecutiveSummary,
        ExecutiveSummarySection,
    )

    claim = CitedClaim(text="Revenue grew 24% in FY23.", page=1, section="Overview")
    return ExecutiveSummary(
        doc_version=doc_version,
        text="Executive overview.",
        sections=[ExecutiveSummarySection(title="Overview", text="Body.", cited_claims=[claim])],
        cited_claims=[claim],
        citation_coverage=1.0,
    )


# ── Audit: success AND denial recorded with principal + doc + timestamp ────────────


def test_security_audit_records_allowed_access(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    stored.executive_summary = _exec_summary(stored.doc_version)
    store.put(stored)
    client = _client(store, audit)

    resp = client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer("tok-alice"))
    assert resp.status_code == 200

    allowed = audit.query(outcome=AuditOutcome.allowed)
    entry = next(e for e in allowed if e.doc_id == "doc-alpha")
    assert entry.principal_id == "analyst-alice"
    assert entry.doc_id == "doc-alpha"
    assert entry.doc_version == stored.doc_version
    assert entry.outcome == AuditOutcome.allowed
    assert entry.timestamp is not None


def test_security_audit_records_denial(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)

    resp = client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer("tok-bob"))
    assert resp.status_code == 403

    denials = audit.query(outcome=AuditOutcome.denied)
    entry = next(e for e in denials if e.doc_id == "doc-alpha")
    assert entry.principal_id == "analyst-bob"
    assert entry.doc_id == "doc-alpha"
    assert entry.outcome == AuditOutcome.denied
    assert entry.reason == "out_of_scope"
    assert entry.timestamp is not None


def test_security_audit_records_auth_failure(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    stored = _ingest(store, "doc-alpha")
    client = _client(store, audit)
    resp = client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer("bad-token"))
    assert resp.status_code == 401

    denials = audit.query(outcome=AuditOutcome.denied)
    assert any(e.reason == "invalid_credential" for e in denials)


# ── Redaction: secrets and raw document text never reach logs ─────────────────────


def test_security_redact_secret_is_non_reversible_and_stable() -> None:
    token = "super-secret-bearer-token-abc123"
    fp1 = redact_secret(token)
    fp2 = redact_secret(token)
    assert fp1 == fp2  # stable for correlation
    assert token not in fp1  # never reversible
    assert fp1.startswith("sha256:")


def test_security_scrub_masks_credential_shapes_and_truncates_text() -> None:
    assert "sk-ABCDEFGH12345678" not in scrub("key is sk-ABCDEFGH12345678")
    # The bearer token itself MUST be gone (this is the leak that matters); assert
    # it directly rather than behind an OR that could short-circuit past it.
    scrubbed_bearer = scrub("Authorization: Bearer tok-alice")
    assert "tok-alice" not in scrubbed_bearer
    assert "Bearer tok-alice" not in scrubbed_bearer
    assert "tok-alice" not in scrub("api_key=tok-alice")
    long_text = "CONFIDENTIAL raw prospectus paragraph. " * 20
    scrubbed = scrub(long_text)
    assert len(scrubbed) < len(long_text)
    assert "chars]" in scrubbed  # truncation marker


def test_security_scrub_masks_modern_key_and_jwt_shapes() -> None:
    """Finding 6: the sk- pattern must not stop at the first '-' (so 'sk-proj-...'
    is masked WHOLE), and the bearer/JWT char class must include base64 '+/=' and
    url-safe '-_' so a JWT is fully masked, not partially."""
    # sk-proj-... : the '-' after 'proj' must NOT terminate the mask.
    proj_key = "sk-proj-ABC123def456-XYZ789ghi012"
    scrubbed_proj = scrub(f"key is {proj_key}")
    assert proj_key not in scrubbed_proj
    assert "proj" not in scrubbed_proj  # the trailing segment is gone, not left bare

    # A JWT-shaped bearer (standard base64 with +/=, and dots between segments).
    jwt = "eyJhbGciOi.JIUzI1NiIsIn+R5cCI6/IkpXVCJ9.abc-DEF_123="
    scrubbed_jwt = scrub(f"Authorization: Bearer {jwt}")
    assert jwt not in scrubbed_jwt
    # No fragment of the token payload survives (e.g. the base64 chars that the old
    # class excluded must not be left dangling).
    assert "JIUzI1NiIsIn" not in scrubbed_jwt
    assert "abc-DEF_123=" not in scrubbed_jwt


def test_security_no_secret_or_raw_text_in_audit_or_trace_logs(
    store: InMemoryDocumentStore, audit: InMemoryAuditStore
) -> None:
    """Bearer token and raw document text must never appear in captured logs."""
    stored = _ingest(store, "doc-alpha")
    stored.executive_summary = _exec_summary(stored.doc_version)
    store.put(stored)
    client = _client(store, audit)

    secret = "tok-alice"
    with capture_logs() as logs:
        # One denied request (bad token) + one allowed request + one chat (trace).
        client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer("leaky-secret-xyz"))
        client.get(f"/documents/{stored.doc_id}/summary", headers=_bearer(secret))
        client.post(
            "/chat",
            json={"question": "revenue?", "doc_version": stored.doc_version},
            headers=_bearer(secret),
        )

    blob = "".join(str(entry) for entry in logs)
    # No bearer token (valid or invalid) ever appears verbatim in any log line.
    assert secret not in blob
    assert "leaky-secret-xyz" not in blob
    # No raw document paragraph leaks: the sample doc's body text is not logged.
    blocks = stored.parsed.all_blocks()
    raw_snippet = blocks[0].text[:40].strip() if blocks else ""
    if raw_snippet:
        assert raw_snippet not in blob


# ── Dev-bypass is DEVELOPMENT-ONLY (defense-in-depth at the auth boundary) ─────────


class _FakeSettings:
    """Minimal settings stand-in so we can force the (invalid) prod+bypass combo
    the config validator would normally refuse — proving the auth boundary itself
    fails closed, not merely the config validator."""

    def __init__(self, *, auth_enabled: bool, auth_dev_bypass: bool, environment: str) -> None:
        self.auth_enabled = auth_enabled
        self.auth_dev_bypass = auth_dev_bypass
        self.environment = environment


def _no_auth_request() -> object:
    from starlette.requests import Request

    scope = {
        "type": "http",
        "headers": [],  # no Authorization header
        "method": "GET",
        "path": "/documents/x/summary",
        "query_string": b"",
    }
    return Request(scope)  # type: ignore[arg-type]


def test_dev_bypass_grants_admin_only_in_development(
    audit: InMemoryAuditStore,
) -> None:
    from app.api.security import get_current_principal

    principal = get_current_principal(
        _no_auth_request(),  # type: ignore[arg-type]
        _StubProvider(),  # type: ignore[arg-type]
        audit,
        _FakeSettings(auth_enabled=True, auth_dev_bypass=True, environment="development"),  # type: ignore[arg-type]
    )
    assert principal.is_admin


def test_dev_bypass_refused_outside_development_at_auth_boundary(
    audit: InMemoryAuditStore,
) -> None:
    # Even with the bypass flag set, a non-development environment must NOT resolve
    # a missing credential to admin — it fails closed with 401.
    from app.api.errors import APIError
    from app.api.security import get_current_principal

    with pytest.raises(APIError) as exc:
        get_current_principal(
            _no_auth_request(),  # type: ignore[arg-type]
            _StubProvider(),  # type: ignore[arg-type]
            audit,
            _FakeSettings(auth_enabled=True, auth_dev_bypass=True, environment="production"),  # type: ignore[arg-type]
        )
    assert exc.value.status_code == 401


# ── Auth-disabled is DEVELOPMENT-ONLY (defense-in-depth at the auth boundary) ──────


def test_auth_disabled_grants_admin_only_in_development(
    audit: InMemoryAuditStore,
) -> None:
    # A fully-open local run (auth disabled) resolves to the dev admin — but only
    # in a development environment.
    from app.api.security import get_current_principal

    principal = get_current_principal(
        _no_auth_request(),  # type: ignore[arg-type]
        _StubProvider(),  # type: ignore[arg-type]
        audit,
        _FakeSettings(auth_enabled=False, auth_dev_bypass=False, environment="development"),  # type: ignore[arg-type]
    )
    assert principal.is_admin


def test_auth_disabled_refused_outside_development_at_auth_boundary(
    audit: InMemoryAuditStore,
) -> None:
    # Even if a Settings were somehow built with auth disabled outside development
    # (the config validator refuses this), the boundary must fail closed with 401
    # rather than returning the wildcard dev-admin over the confidential corpus.
    from app.api.errors import APIError
    from app.api.security import get_current_principal

    with pytest.raises(APIError) as exc:
        get_current_principal(
            _no_auth_request(),  # type: ignore[arg-type]
            _StubProvider(),  # type: ignore[arg-type]
            audit,
            _FakeSettings(auth_enabled=False, auth_dev_bypass=False, environment="production"),  # type: ignore[arg-type]
        )
    assert exc.value.status_code == 401


# ── ScopedDocumentStore works with ANY conforming store (not just in-memory) ──────


class _FakeAltStore:
    """A minimal alternate :class:`DocumentStore` (the swappable-store claim).

    Deliberately NOT an ``InMemoryDocumentStore`` and exposing no ``_by_version``:
    it implements only the protocol, so ``ScopedDocumentStore.iter_scoped`` must
    enumerate via ``iter_all`` (the contract method) and never by type-sniffing or
    reaching into private state. Backed by a differently-named attribute to make
    private-attr coupling impossible.
    """

    def __init__(self, docs: list[StoredDocument]) -> None:
        self._records = {d.doc_version: d for d in docs}

    def get_by_version(self, doc_version: str) -> StoredDocument | None:
        return self._records.get(doc_version)

    def get_latest(self, doc_id: str) -> StoredDocument | None:
        matches = [d for d in self._records.values() if d.doc_id == doc_id]
        return matches[-1] if matches else None

    def put(self, stored: StoredDocument) -> None:
        self._records[stored.doc_version] = stored

    def exists(self, doc_version: str) -> bool:
        return doc_version in self._records

    def iter_all(self) -> list[StoredDocument]:
        return list(self._records.values())


def _alt_stored(doc_id: str, doc_version: str) -> StoredDocument:
    _, base = ingest_document(_SAMPLE_HTML.read_bytes(), "tiger.html", InMemoryDocumentStore())
    return StoredDocument(
        doc_id=doc_id,
        doc_version=doc_version,
        filename=base.filename,
        parser=base.parser,
        total_pages=base.total_pages,
        raw=base.raw,
        parsed=base.parsed,
    )


def test_alt_store_conforms_to_protocol() -> None:
    """The fake alternate store satisfies the runtime-checkable DocumentStore."""
    from app.ingestion.store import DocumentStore

    assert isinstance(_FakeAltStore([]), DocumentStore)


def test_scoped_iter_scoped_works_with_non_inmemory_store() -> None:
    """iter_scoped must enumerate a NON-in-memory store, filtered to scope.

    The prior implementation type-sniffed ``InMemoryDocumentStore`` and silently
    returned ``[]`` for any other store, 404-ing every citation for non-admins on
    a swapped store. It must now return the in-scope docs via the protocol method.
    """
    from app.api.security import ScopedDocumentStore

    alpha = _alt_stored("doc-alpha", "va")
    beta = _alt_stored("doc-beta", "vb")
    store = _FakeAltStore([alpha, beta])

    scoped_alice = ScopedDocumentStore(store, _ALICE)  # scope: doc-alpha
    result = scoped_alice.iter_scoped()
    assert [s.doc_id for s in result] == ["doc-alpha"]

    scoped_bob = ScopedDocumentStore(store, _BOB)  # scope: doc-beta
    assert [s.doc_id for s in scoped_bob.iter_scoped()] == ["doc-beta"]

    admin = Principal(
        principal_id="admin",
        roles=frozenset({"admin"}),
        allowed_doc_ids=frozenset({"*"}),
    )
    scoped_admin = ScopedDocumentStore(store, admin)
    assert {s.doc_id for s in scoped_admin.iter_scoped()} == {"doc-alpha", "doc-beta"}
