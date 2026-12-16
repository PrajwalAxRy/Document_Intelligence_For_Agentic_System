# Data Handling & Confidentiality Policy (Milestone 7.3)

> 📚 **New here?** This is a deep-reference doc. For orientation, start with the
> [documentation index](00_README.md) and the beginner suite (docs 01–06) — in
> particular [01 · Conceptual Foundations](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md)
> and [02 · Design Choices](02_THEORY_DESIGN_CHOICES_AND_ALTERNATIVES.md).

Red Herring Prospectuses (RHPs) processed before listing are **CONFIDENTIAL,
material non-public information (MNPI)**. This document states, per external
service, exactly what data leaves the system, the confidentiality posture, and
the controls that keep secrets and raw document content out of our own logs.

It is the companion to the code in `backend/app/api/security.py` (authN/Z),
`backend/app/core/audit.py` (access audit), and `backend/app/core/redaction.py`
(log redaction).

## Principles

1. **Least data egress.** Only the minimum content required for a given
   capability is sent to any external API. No service receives the whole document
   "just in case."
2. **Deny-by-default access.** A principal accesses only documents in their
   explicit scope (`allowed_doc_ids`); everything else is 403. Auth is ON by
   default and cannot be disabled implicitly (`auth_enabled=True`).
3. **Full auditability.** Every access — allowed or denied, including auth
   failures — is recorded with who / what / when / outcome. See `audit.py`.
4. **No secrets or raw text in logs.** Audit and trace logs carry only ids,
   refs, enums, and aggregate counts. Credentials are fingerprinted; over-long
   free text is truncated. See `redaction.py`.
5. **Web is a distinct source class.** Web-sourced facts never silently override
   document facts and are always cited separately (Draft2 §Stage 9–11).

## What is sent to which cloud API

| Service | Purpose | Data sent | Confidentiality posture |
|---|---|---|---|
| **Mistral OCR** (`mistral-ocr-4-0`) | Primary parsing of the RHP | The **raw document bytes/pages** (the full confidential document) | Highest-exposure hop: the entire RHP is transmitted. Requires a data-processing agreement with a no-training / no-retention clause; use a region/tenant approved for MNPI. This is the single largest egress and must be governed contractually. |
| **OpenAI Embeddings** (`text-embedding-3-large`) | Vectorize chunks for dense retrieval | **Chunk text** (excerpts of document content), never the full doc in one call | Confidential content leaves in chunk-sized pieces. Requires no-training/no-retention terms. Vectors are stored locally (Qdrant); embeddings are not reversible to exact text but are derived from it — treat as confidential. |
| **Cohere Rerank** (default `rerank-english-v3.0`, config-driven via `cohere_rerank_model`) | Re-score candidate chunks for a query | The **query** + **candidate chunk texts** | Confidential content (candidate passages) and the analyst's question leave the system. Requires no-training/no-retention terms. |
| **Anthropic Claude** (Opus/Sonnet) | Reasoning, summarization, grounding support-check, judge panel | The **question**, **retrieved chunk excerpts**, prior conversation turns, and (for summaries) section text | Confidential content leaves as prompt context. Requires no-training/no-retention terms (Anthropic commercial default is no-training). Only reached via the provider-agnostic LLM wrapper. |
| **Web-search provider** (default `null`, off) | Supplementary external context for chat | The **outbound search query** only — derived from the analyst's question | **OFF by default** (`web_search_enabled=False`). When enabled, the query text (which may paraphrase the analyst's intent) leaves the system to a third party. Never send document text to web search. Results are a distinct `source_class=web` and cannot ground or override a document answer. |

Notes:
- **Mistral OCR is the *designed* primary parser, not yet wired.** Today the
  shipping parser is the offline HTML/text parser (`app/ingestion/parser.py`); the
  `mistral` / `docling` selections raise `ParserNotImplementedError` until their
  adapters land. So the "full document → OCR provider" egress described above is the
  **intended** posture to govern *before* enabling Mistral OCR — it does not occur on
  the current offline path. See
  [01 · reality check](01_CONCEPTUAL_FOUNDATIONS_AND_RAG_THEORY.md#️-important-reality-check-before-you-begin).
- Every service above sits behind a **swappable interface** (parser, embeddings,
  reranker, LLM, web provider), so a self-hosted / VPC-private alternative can be
  substituted without touching call sites — the documented path to zero external
  egress for the most sensitive deployments.
- API keys for these services are loaded from environment/config and are **never
  logged**: any credential-shaped value is fingerprinted by `redact_secret` /
  masked by `scrub` before it can reach a log sink.

## Access control (authN / authZ)

- **AuthN:** bearer token (`Authorization: Bearer <token>`). Tokens are stored
  only as salted SHA-256 hashes (`hash_token`), never in plaintext. A
  missing/invalid credential → **401**. The `InMemoryPrincipalProvider` is the
  dev/test default; the documented swap point is a `PrincipalProvider` that
  validates a signed JWT from a real IdP and maps its claims to a `Principal`.
- **AuthZ:** each `Principal` carries `allowed_doc_ids` (or the `*` wildcard for
  an analyst-lead/admin). `authorize_document` enforces per-document scope
  deny-by-default: an out-of-scope document → **403**, audited. Enforced on
  `GET /documents/{id}/summary`, `POST /chat`, session create/chat/stream and
  session reads, and `GET /sources/{ref}` (out-of-scope refs do not resolve).
- **`/health`** is public (liveness only, no data).
- **`/metrics`** exposes only aggregate rates/counts (no document content, no
  PII — see `app/core/tracing.py`). Default posture: open for an in-cluster
  Prometheus and firewalled at the network layer (`metrics_require_auth=False`);
  set `metrics_require_auth=True` to require a bearer token instead.

## Audit

Every access is written to two sinks (`emit_audit`): a structured log line and a
queryable `AuditStore`. Each record holds principal id, endpoint, action,
outcome (allowed/denied), doc id/version, source ref, and a UTC timestamp — ids
and enums only, never credentials or raw text. The in-memory store is the
dev/test default; a Postgres-backed append-only `audit_events` table (indexed by
principal + doc + timestamp) is the documented, infra-dependent swap.

## Logging & redaction (no PII / no MNPI in logs)

- `redact_secret(secret)` → stable, non-reversible `sha256:` fingerprint. Used
  for token fingerprints so repeated bad-token use is visible without exposing
  the token.
- `scrub(value)` masks credential-shaped substrings (`Bearer …`, `sk-…`,
  `api_key=…`) and truncates over-long free text to a short marked preview, so a
  stray raw-document field degrades to a preview rather than dumping confidential
  paragraphs.
- The audit and trace records are **designed** to hold only ids/refs/counts; the
  redaction helpers are defense-in-depth applied at the logging boundary
  (`AuditEvent.log_fields` calls `scrub` on every field).

## Local development escape hatches (never the default)

- `auth_dev_bypass` (default **off**): when auth is enabled AND this is set, a
  credential-less request resolves to a dev admin — purely so a developer can
  poke the API by hand. A config validator **refuses to start** if this is set
  outside `environment=="development"`.
- Tests authenticate via an explicit dependency override
  (`tests/conftest.py::override_auth_admin`); auth is never globally disabled to
  make tests pass.

## Residual risks / follow-ups

- **Full document egress to the OCR provider** is inherent to cloud OCR; the
  mitigation is contractual (no-training/no-retention, approved region) plus the
  swappable-parser path to a self-hosted parser (Docling) for the most sensitive
  documents.
- **Durable audit + IdP + secrets manager** (Postgres audit store, real IdP-backed
  `PrincipalProvider`, KMS-managed keys) are infra-dependent and are the
  documented swaps; the in-memory defaults here are for hermetic dev/test.
