"""Authentication + authorization for the analyst API (Milestone 7.3).

RHPs are CONFIDENTIAL pre-listing documents, so access control and audit are
first-class. This module provides:

- **AuthN** — bearer-token authentication. The client sends
  ``Authorization: Bearer <token>``; the token is looked up (by salted hash,
  never plaintext) in a pluggable :class:`PrincipalProvider`. A missing or
  invalid credential is rejected with **401**.
- **AuthZ** — per-document scoping. A :class:`Principal` carries the set of
  document ids it may access (or the ``*`` wildcard for an admin/analyst-lead).
  :func:`authorize_document` enforces deny-by-default: any document not in scope
  is rejected with **403**. Every check — allow or deny — is audited.

Why bearer tokens (not full OIDC/JWT here): the system must run and be tested
with **no external IdP**. A token→principal lookup behind a
:class:`PrincipalProvider` interface keeps the API real and hermetic while
leaving a clearly-marked swap point: replace the in-memory provider with one that
validates a signed JWT from a real IdP and maps its claims to a
:class:`Principal`. Tokens are stored only as salted SHA-256 hashes, so a leaked
provider dump does not expose usable credentials.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Request

from app.api.errors import APIError
from app.core.audit import AuditAction, AuditEvent, AuditOutcome, AuditStore, emit_audit
from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.core.redaction import redact_secret
from app.ingestion.store import DocumentStore, StoredDocument

log = get_logger("app.security")

# Wildcard scope: this principal may access every document (analyst lead / admin).
SCOPE_ALL = "*"

# Fixed salt for token hashing — see redaction module for the same rationale. The
# hash is a lookup key, not a password store; tokens are high-entropy secrets.
_TOKEN_SALT = b"rhp-auth-token-v1"


def hash_token(token: str) -> str:
    """Return the salted SHA-256 hash used to key a token → principal lookup.

    Tokens are never stored in plaintext: the provider holds only these hashes,
    so a dump of the provider does not yield usable credentials.
    """
    return hashlib.sha256(_TOKEN_SALT + token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Principal:
    """An authenticated caller: identity + roles + document scope.

    ``allowed_doc_ids`` holds the logical document ids the principal may access;
    the sentinel :data:`SCOPE_ALL` grants access to every document. Scope is by
    ``doc_id`` (the logical document), so it holds across all versions of that
    document.
    """

    principal_id: str
    roles: frozenset[str] = field(default_factory=frozenset)
    allowed_doc_ids: frozenset[str] = field(default_factory=frozenset)

    @property
    def is_admin(self) -> bool:
        return SCOPE_ALL in self.allowed_doc_ids or "admin" in self.roles

    def can_access(self, doc_id: str) -> bool:
        """Deny-by-default: only true if the doc is explicitly in scope or admin."""
        return self.is_admin or doc_id in self.allowed_doc_ids


class PrincipalProvider:
    """Contract for resolving a bearer token to a :class:`Principal`.

    Swap point for a real IdP: implement :meth:`resolve` to validate a signed JWT
    and map its claims (subject → ``principal_id``, roles, document grants →
    ``allowed_doc_ids``) to a :class:`Principal`. Return ``None`` for an unknown
    or invalid credential so the dependency raises 401.
    """

    def resolve(self, token: str) -> Principal | None:  # pragma: no cover - interface
        raise NotImplementedError


class InMemoryPrincipalProvider(PrincipalProvider):
    """In-memory token → principal map for dev / tests (no external IdP).

    Seeded from ``{plaintext_token: Principal}`` at construction; only the token
    HASH is retained, never the plaintext. Constant-time hash comparison avoids a
    timing side channel on lookup.
    """

    def __init__(self, tokens: dict[str, Principal]) -> None:
        self._by_hash: dict[str, Principal] = {
            hash_token(tok): principal for tok, principal in tokens.items()
        }

    def resolve(self, token: str) -> Principal | None:
        candidate = hash_token(token)
        # Constant-time scan so a match doesn't leak via timing.
        found: Principal | None = None
        for stored_hash, principal in self._by_hash.items():
            if hmac.compare_digest(stored_hash, candidate):
                found = principal
        return found


# ── Default (seeded) provider ────────────────────────────────────────────────────
#
# Two seeded users with DIFFERENT document scopes make the authz matrix real out
# of the box and are what the dev-bypass admin maps onto. Real deployments
# override ``get_principal_provider`` with an IdP-backed provider; these tokens
# are non-secret dev fixtures, not production credentials.

_DEV_ADMIN = Principal(
    principal_id="dev-admin",
    roles=frozenset({"admin"}),
    allowed_doc_ids=frozenset({SCOPE_ALL}),
)


@lru_cache(maxsize=1)
def _default_principal_provider() -> InMemoryPrincipalProvider:
    return InMemoryPrincipalProvider(
        {
            # Analyst lead: every document.
            "dev-token-admin": _DEV_ADMIN,
            # Two analysts scoped to disjoint documents (the authz matrix).
            "dev-token-alice": Principal(
                principal_id="analyst-alice",
                roles=frozenset({"analyst"}),
                allowed_doc_ids=frozenset({"doc-alpha"}),
            ),
            "dev-token-bob": Principal(
                principal_id="analyst-bob",
                roles=frozenset({"analyst"}),
                allowed_doc_ids=frozenset({"doc-beta"}),
            ),
        }
    )


def get_principal_provider() -> PrincipalProvider:
    """Provide the principal provider. Overridden in tests / by a real IdP."""
    return _default_principal_provider()


@lru_cache(maxsize=1)
def _default_audit_store() -> AuditStore:
    from app.core.audit import InMemoryAuditStore

    return InMemoryAuditStore()


def get_audit_store() -> AuditStore:
    """Provide the audit store. Overridden in tests / by a Postgres store."""
    return _default_audit_store()


# ── AuthN dependency ─────────────────────────────────────────────────────────────


def _extract_bearer(request: Request) -> str | None:
    header = request.headers.get("authorization")
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def get_current_principal(
    request: Request,
    provider: Annotated[PrincipalProvider, Depends(get_principal_provider)],
    audit: Annotated[AuditStore, Depends(get_audit_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Principal:
    """Resolve the authenticated principal, or reject with 401.

    - Auth disabled (``auth_enabled=False``): resolves to an admin principal so a
      fully-open local run is possible only by explicit, insecure config — and
      ONLY in a development environment. The config validator already refuses to
      construct a non-development Settings with auth disabled; this is
      defense-in-depth at the boundary so even a hand-built Settings cannot open
      the corpus outside development. Fail closed (401) otherwise.
    - Dev bypass (development only): a missing credential resolves to the dev
      admin. Never available outside a development environment (config validator
      enforces this).
    - Otherwise: a bearer token is required and must resolve; missing/invalid →
      401. The rejection is audited (with only a token FINGERPRINT, never the
      token).
    """
    if not settings.auth_enabled:
        if settings.environment == "development":
            return _DEV_ADMIN
        _audit_auth_failure(audit, request, reason="auth_disabled_outside_development")
        raise APIError(401, "unauthorized", "Missing bearer credential.")

    token = _extract_bearer(request)

    if token is None:
        # Dev bypass is DEVELOPMENT-ONLY. The config validator already refuses to
        # construct such a Settings outside development; this is defense-in-depth at
        # the auth boundary so the bypass can never grant admin in a non-dev
        # environment even if a Settings object were somehow constructed with both
        # set. Fail closed.
        if settings.auth_dev_bypass and settings.environment == "development":
            return _DEV_ADMIN
        _audit_auth_failure(audit, request, reason="missing_credential")
        raise APIError(401, "unauthorized", "Missing bearer credential.")

    principal = provider.resolve(token)
    if principal is None:
        # Log a non-reversible fingerprint so repeated bad-token use is visible
        # without ever recording the token itself.
        log.info("auth_rejected", token=redact_secret(token))
        _audit_auth_failure(audit, request, reason="invalid_credential")
        raise APIError(401, "unauthorized", "Invalid bearer credential.")

    return principal


def _audit_auth_failure(audit: AuditStore, request: Request, *, reason: str) -> None:
    emit_audit(
        audit,
        AuditEvent(
            principal_id="anonymous",
            endpoint=request.url.path,
            action=AuditAction.authenticate,
            outcome=AuditOutcome.denied,
            reason=reason,
        ),
    )


CurrentPrincipal = Annotated[Principal, Depends(get_current_principal)]


# ── AuthZ enforcement ────────────────────────────────────────────────────────────


def authorize_document(
    principal: Principal,
    doc_id: str,
    *,
    audit: AuditStore,
    endpoint: str,
    action: AuditAction,
    doc_version: str | None = None,
    source_ref: str | None = None,
) -> None:
    """Enforce per-document scope, auditing both the allow and the deny.

    Deny-by-default: unless the document is in the principal's scope (or the
    principal is admin), raise **403**. Every outcome is written to the audit log
    so the record shows who accessed (or was refused) which document, when.
    """
    allowed = principal.can_access(doc_id)
    emit_audit(
        audit,
        AuditEvent(
            principal_id=principal.principal_id,
            endpoint=endpoint,
            action=action,
            outcome=AuditOutcome.allowed if allowed else AuditOutcome.denied,
            doc_id=doc_id,
            doc_version=doc_version,
            source_ref=source_ref,
            reason=None if allowed else "out_of_scope",
        ),
    )
    if not allowed:
        raise APIError(
            403,
            "forbidden",
            f"Principal {principal.principal_id!r} is not authorized for document " f"{doc_id!r}.",
        )


def authorize_role(
    principal: Principal,
    role: str,
    *,
    audit: AuditStore,
    endpoint: str,
    action: AuditAction,
) -> None:
    """Enforce that the principal holds a required role, auditing both outcomes.

    Deny-by-default: unless the principal holds ``role`` (or is an admin), raise
    **403**. Used by the human-in-the-loop review routes so only a reviewer (or
    admin) can act on the review queue. Every outcome — allow or deny — is written
    to the audit log (who / endpoint / action / outcome), never a token.
    """
    allowed = principal.is_admin or role in principal.roles
    emit_audit(
        audit,
        AuditEvent(
            principal_id=principal.principal_id,
            endpoint=endpoint,
            action=action,
            outcome=AuditOutcome.allowed if allowed else AuditOutcome.denied,
            reason=None if allowed else "missing_role",
        ),
    )
    if not allowed:
        raise APIError(
            403,
            "forbidden",
            f"Principal {principal.principal_id!r} lacks required role {role!r}.",
        )


class ScopedDocumentStore:
    """A :class:`~app.ingestion.store.DocumentStore` view limited to a principal's scope.

    Wraps a real store and transparently hides any document the principal may not
    access: :meth:`get_by_version` / :meth:`get_latest` return ``None`` for an
    out-of-scope document (indistinguishable from "not found", so existence is not
    leaked) and :meth:`iter_scoped` enumerates only in-scope versions. Used by the
    source-resolution path so a citation ref for an out-of-scope document never
    resolves — scope is applied before any provenance is read, not after.
    """

    def __init__(self, inner: DocumentStore, principal: Principal) -> None:
        self._inner = inner
        self._principal = principal

    def get_by_version(self, doc_version: str) -> StoredDocument | None:
        stored = self._inner.get_by_version(doc_version)
        if stored is None or not self._principal.can_access(stored.doc_id):
            return None
        return stored

    def get_latest(self, doc_id: str) -> StoredDocument | None:
        if not self._principal.can_access(doc_id):
            return None
        return self._inner.get_latest(doc_id)

    def put(self, stored: StoredDocument) -> None:  # pragma: no cover - read-only view
        raise NotImplementedError("ScopedDocumentStore is a read-only scoping view.")

    def exists(self, doc_version: str) -> bool:
        return self.get_by_version(doc_version) is not None

    def iter_all(self) -> list[StoredDocument]:
        """Enumerate stored versions — SCOPED, satisfying the store protocol.

        The scoping view is itself a :class:`DocumentStore`, so its ``iter_all``
        MUST already respect scope: it delegates to :meth:`iter_scoped` so no
        enumeration path (protocol or resolver-specific) can ever leak an
        out-of-scope document.
        """
        return self.iter_scoped()

    def iter_scoped(self) -> list[StoredDocument]:
        """Enumerate only the in-scope stored versions (used by ref resolution).

        Enumeration goes through the :class:`DocumentStore` protocol
        (:meth:`~app.ingestion.store.DocumentStore.iter_all`), then filters to the
        principal's scope. Using the contract method (not a concrete store's
        private state) is what makes scoping work for ANY conforming store — the
        swappable-store claim — instead of silently yielding nothing for a
        non-in-memory implementation.
        """
        return [s for s in self._inner.iter_all() if self._principal.can_access(s.doc_id)]


def authorized_doc_ids(principal: Principal, all_doc_ids: Iterable[str]) -> set[str]:
    """Return the subset of ``all_doc_ids`` the principal may access.

    Used by listing/scan paths (e.g. source resolution) so an out-of-scope
    document is never even considered, not merely hidden after the fact.
    """
    if principal.is_admin:
        return set(all_doc_ids)
    return {d for d in all_doc_ids if d in principal.allowed_doc_ids}


__all__ = [
    "SCOPE_ALL",
    "Principal",
    "PrincipalProvider",
    "InMemoryPrincipalProvider",
    "hash_token",
    "get_principal_provider",
    "get_audit_store",
    "get_current_principal",
    "CurrentPrincipal",
    "authorize_document",
    "authorize_role",
    "authorized_doc_ids",
    "ScopedDocumentStore",
]
