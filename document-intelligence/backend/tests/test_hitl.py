"""Tests for Milestone 7.4 — Human-in-the-Loop Review Workflow.

Run with ``pytest -k hitl``. Fully hermetic: no live DB, no LLM, no API keys.
Auth is exercised for REAL on the review routes (the ``get_current_principal``
dependency is NOT overridden) against an in-memory :class:`PrincipalProvider`
seeded with a reviewer, a non-reviewer analyst, and an admin. The review store,
golden-append target, and audit store are injected via ``app.dependency_overrides``
so the suite never touches the network and never mutates the committed golden file
(the golden target writes to a pytest ``tmp_path``).

Coverage (maps to the milestone DoD + test spec):
- **Lifecycle** — enqueue → pending → approve → approved → a VALID golden label
  appears in the reviewed golden target.
- **Edit** — reviewer edits answer + spans → approved → the golden label carries
  the EDITED answer/spans, not the original.
- **Reject** — a rejected item does NOT append to the golden set.
- **Authz** — non-reviewer → 403; reviewer → 200; missing credential → 401.
- **Audit** — each decision produces an audit record (reviewer + item + outcome +
  timestamp).
- **Inline spans** — the queue/item responses carry the citation source spans.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.api.app import create_app
from app.api.dependencies import get_golden_target, get_review_store
from app.api.security import (
    Principal,
    get_audit_store,
    get_principal_provider,
    hash_token,
)
from app.core.audit import AuditAction, AuditOutcome, InMemoryAuditStore
from app.models.eval import GoldenItem, GoldenSet, QuestionCategory
from app.reasoning.review import (
    InMemoryReviewStore,
    JsonFileGoldenAppendTarget,
)
from fastapi.testclient import TestClient

# ── Seeded principals ─────────────────────────────────────────────────────────────

_REVIEWER = Principal(
    principal_id="analyst-reviewer",
    roles=frozenset({"analyst", "reviewer"}),
    allowed_doc_ids=frozenset({"doc-alpha"}),
)
_NON_REVIEWER = Principal(
    principal_id="analyst-plain",
    roles=frozenset({"analyst"}),
    allowed_doc_ids=frozenset({"doc-alpha"}),
)

_TOKENS = {"tok-reviewer": _REVIEWER, "tok-plain": _NON_REVIEWER}


class _StubProvider:
    """In-memory token→principal provider seeded with the review matrix (no IdP)."""

    def __init__(self) -> None:
        self._by_hash = {hash_token(t): p for t, p in _TOKENS.items()}

    def resolve(self, token: str) -> Principal | None:
        return self._by_hash.get(hash_token(token))


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def audit() -> InMemoryAuditStore:
    return InMemoryAuditStore()


@pytest.fixture
def golden_path(tmp_path: Path) -> Path:
    return tmp_path / "reviewed_appends.json"


@pytest.fixture
def client(audit: InMemoryAuditStore, golden_path: Path) -> TestClient:
    """Client with REAL auth + injected in-memory review/golden/audit stores."""
    app = create_app()
    app.dependency_overrides[get_principal_provider] = lambda: _StubProvider()
    app.dependency_overrides[get_audit_store] = lambda: audit
    review_store = InMemoryReviewStore()
    golden_target = JsonFileGoldenAppendTarget(golden_path)
    app.dependency_overrides[get_review_store] = lambda: review_store
    app.dependency_overrides[get_golden_target] = lambda: golden_target
    return TestClient(app)


def _enqueue_payload() -> dict[str, object]:
    return {
        "question": "What was revenue growth in FY23?",
        "answer": "Revenue grew 24% in FY23.",
        "kind": "answer",
        "spans": [
            {
                "chunk_id": "chunk-abc",
                "source_class": "document",
                "page": 12,
                "section": "Financial Overview",
                "excerpt": "Revenue grew 24% in FY23.",
            }
        ],
        "doc_version": "v1",
    }


def _enqueue(client: TestClient, token: str = "tok-reviewer") -> str:
    resp = client.post("/review", json=_enqueue_payload(), headers=_bearer(token))
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]


def _load_golden(golden_path: Path) -> GoldenSet:
    """Load and validate the reviewed golden target as a GoldenSet."""
    return JsonFileGoldenAppendTarget(golden_path).load()


# ── Lifecycle: enqueue → pending → approve → golden append ──────────────────────


def test_hitl_enqueue_is_pending(client: TestClient) -> None:
    item_id = _enqueue(client)
    resp = client.get(f"/review/{item_id}", headers=_bearer("tok-reviewer"))
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "pending"
    assert body["reviewer_id"] is None


def test_hitl_approve_appends_valid_golden(client: TestClient, golden_path: Path) -> None:
    item_id = _enqueue(client)
    resp = client.post(
        f"/review/{item_id}/decision",
        json={"decision": "approve"},
        headers=_bearer("tok-reviewer"),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["item"]["status"] == "approved"
    assert body["golden_appended"] is True
    assert body["golden_item_id"]

    golden = _load_golden(golden_path)  # validates via GoldenSet/GoldenItem
    assert len(golden.items) == 1
    label = golden.items[0]
    assert isinstance(label, GoldenItem)
    assert label.expected_answer == "Revenue grew 24% in FY23."
    assert label.source_spans and label.source_spans[0].page == 12


# ── Edit path: edited answer + spans become the golden label ────────────────────


def test_hitl_edit_carries_edited_answer_and_spans(client: TestClient, golden_path: Path) -> None:
    item_id = _enqueue(client)
    resp = client.post(
        f"/review/{item_id}/decision",
        json={
            "decision": "edit",
            "edited_answer": "Revenue grew 26.5% in FY23 (restated).",
            "edited_spans": [
                {"page": 13, "section": "Restated Financials", "excerpt": "26.5% growth"}
            ],
            "rationale": "Original cited pre-restatement figure.",
        },
        headers=_bearer("tok-reviewer"),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["item"]["status"] == "edited"

    golden = _load_golden(golden_path)
    assert len(golden.items) == 1
    label = golden.items[0]
    # The EDITED answer/spans, not the original, must be the golden label.
    assert label.expected_answer == "Revenue grew 26.5% in FY23 (restated)."
    assert label.expected_answer != "Revenue grew 24% in FY23."
    assert label.source_spans[0].page == 13
    assert label.source_spans[0].section == "Restated Financials"


# ── Reject path: no golden append ───────────────────────────────────────────────


def test_hitl_reject_does_not_append(client: TestClient, golden_path: Path) -> None:
    item_id = _enqueue(client)
    resp = client.post(
        f"/review/{item_id}/decision",
        json={"decision": "reject", "rationale": "Hallucinated figure."},
        headers=_bearer("tok-reviewer"),
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["item"]["status"] == "rejected"
    assert body["golden_appended"] is False
    assert body["golden_item_id"] is None
    # No golden file written at all (nothing appended).
    assert not golden_path.exists()


# ── Decisions are one-shot ──────────────────────────────────────────────────────


def test_hitl_double_decision_conflicts(client: TestClient) -> None:
    item_id = _enqueue(client)
    ok = client.post(
        f"/review/{item_id}/decision",
        json={"decision": "approve"},
        headers=_bearer("tok-reviewer"),
    )
    assert ok.status_code == 200
    again = client.post(
        f"/review/{item_id}/decision",
        json={"decision": "reject"},
        headers=_bearer("tok-reviewer"),
    )
    assert again.status_code == 409
    assert again.json()["error"] == "review_conflict"


# ── Authz: reviewer vs non-reviewer vs anonymous ────────────────────────────────


def test_hitl_non_reviewer_is_403(client: TestClient) -> None:
    # Enqueue as reviewer, then a plain analyst tries to act on it.
    item_id = _enqueue(client, token="tok-reviewer")
    for method, url, body in [
        ("post", "/review", _enqueue_payload()),
        ("get", "/review", None),
        ("get", f"/review/{item_id}", None),
        ("post", f"/review/{item_id}/decision", {"decision": "approve"}),
    ]:
        call = getattr(client, method)
        resp = (
            call(url, json=body, headers=_bearer("tok-plain"))
            if body is not None
            else call(url, headers=_bearer("tok-plain"))
        )
        assert resp.status_code == 403, (method, url, resp.status_code, resp.text)
        assert resp.json()["error"] == "forbidden"


def test_hitl_reviewer_is_200(client: TestClient) -> None:
    resp = client.get("/review", headers=_bearer("tok-reviewer"))
    assert resp.status_code == 200
    assert "items" in resp.json()


def test_hitl_missing_credential_is_401(client: TestClient) -> None:
    resp = client.get("/review")  # no Authorization header
    assert resp.status_code == 401
    assert resp.json()["error"] == "unauthorized"


# ── Audit: each decision produces a record ──────────────────────────────────────


def test_hitl_decision_is_audited(client: TestClient, audit: InMemoryAuditStore) -> None:
    item_id = _enqueue(client)
    client.post(
        f"/review/{item_id}/decision",
        json={"decision": "approve"},
        headers=_bearer("tok-reviewer"),
    )
    decisions = [
        e
        for e in audit.query(principal_id="analyst-reviewer")
        if e.action == AuditAction.review_decision
    ]
    assert decisions, "expected an audit record for the review decision"
    event = decisions[-1]
    assert event.outcome == AuditOutcome.allowed
    assert event.endpoint == f"/review/{item_id}/decision"
    assert event.timestamp is not None


def test_hitl_denied_decision_is_audited(client: TestClient, audit: InMemoryAuditStore) -> None:
    item_id = _enqueue(client)
    client.post(
        f"/review/{item_id}/decision",
        json={"decision": "approve"},
        headers=_bearer("tok-plain"),
    )
    denied = [
        e
        for e in audit.query(principal_id="analyst-plain", outcome=AuditOutcome.denied)
        if e.action == AuditAction.review_decision
    ]
    assert denied, "expected a denied audit record for the non-reviewer decision attempt"


# ── Inline spans present in queue/item responses ────────────────────────────────


def test_hitl_queue_includes_inline_spans(client: TestClient) -> None:
    _enqueue(client)
    resp = client.get("/review", headers=_bearer("tok-reviewer"))
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 1
    spans = items[0]["spans"]
    assert spans and spans[0]["page"] == 12
    assert spans[0]["section"] == "Financial Overview"
    assert spans[0]["excerpt"]


# ── Best-effort category inference ──────────────────────────────────────────────


def test_hitl_abstention_infers_not_in_doc(client: TestClient) -> None:
    payload = {
        "question": "Does the RHP disclose the CEO's home address?",
        "answer": "I don't know — the document does not disclose this.",
        "kind": "answer",
        "spans": [],
        "abstained": True,
    }
    resp = client.post("/review", json=payload, headers=_bearer("tok-reviewer"))
    assert resp.status_code == 200
    assert resp.json()["category"] == QuestionCategory.not_in_doc.value


# ── DoD end-to-end: route → edit → approve → golden append validated ────────────


def test_hitl_end_to_end_edit_lands_in_golden(client: TestClient, golden_path: Path) -> None:
    """DoD: an answer routed to review, edited, approved, lands in the golden set."""
    item_id = _enqueue(client)
    resp = client.post(
        f"/review/{item_id}/decision",
        json={
            "decision": "edit",
            "edited_answer": "Revenue grew 25% in FY23.",
            "edited_spans": [
                {"page": 12, "section": "Financial Overview", "excerpt": "25% growth"}
            ],
        },
        headers=_bearer("tok-reviewer"),
    )
    assert resp.status_code == 200
    golden_id = resp.json()["golden_item_id"]

    golden = _load_golden(golden_path)
    match = [i for i in golden.items if i.id == golden_id]
    assert len(match) == 1
    assert match[0].expected_answer == "Revenue grew 25% in FY23."
    assert match[0].source_spans[0].page == 12
    # The whole set re-validates (duplicate-id + per-item invariants enforced).
    GoldenSet.model_validate(golden.model_dump(mode="json"))
