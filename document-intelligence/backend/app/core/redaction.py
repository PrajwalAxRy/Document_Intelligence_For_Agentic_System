"""Log redaction helpers (Milestone 7.3).

Confidential RHP content and credentials must NEVER reach a log sink — audit
logs, trace logs, or otherwise. Everything logged is an id, a ref, or an
aggregate count; free text (raw document paragraphs, table cells) and secrets
(API keys, bearer tokens, passwords) are out of bounds.

This module provides two guards used at every logging boundary:

- :func:`redact_secret` — replace a secret with a stable, non-reversible
  fingerprint (short prefix + salted hash) so operators can correlate "the same
  token was used" without the token ever appearing in a log.
- :func:`scrub` — best-effort scrubbing of a value about to be logged: it masks
  substrings that look like known credential shapes (``Bearer …``, ``sk-…``,
  ``key=…``) and truncates over-long free text to a short, clearly-marked
  preview so a stray raw-text field cannot dump document content.

These are defense-in-depth: the audit/trace records are *designed* to hold only
ids and refs, but the scrubber ensures a mistake degrades to a fingerprint or a
truncated preview rather than a confidentiality breach.
"""

from __future__ import annotations

import hashlib
import re

__all__ = ["redact_secret", "scrub", "REDACTED", "SECRET_FINGERPRINT_PREFIX"]

REDACTED = "«redacted»"
SECRET_FINGERPRINT_PREFIX = "sha256:"

# A fixed salt so fingerprints are stable within a deployment but not trivially
# reversible via a rainbow table of common tokens. This is a log-correlation aid,
# not a cryptographic secret store.
_FINGERPRINT_SALT = b"rhp-audit-redaction-v1"

# Max length of a free-text value we allow into a log before truncating. Anything
# longer is almost certainly document content that has no business being logged.
_MAX_LOGGED_TEXT = 80

# Credential-shaped patterns to mask if they ever appear inside a logged string.
# The bearer and sk- char classes include ``-``, ``+``, ``/`` and ``=`` so modern
# key shapes are masked WHOLE: ``sk-proj-...`` (the ``-`` after ``proj`` no longer
# terminates the match) and base64/base64url JWTs (which use ``-_`` in url-safe form
# and ``+/=`` in standard form, plus ``.`` between segments).
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bbearer\s+[a-z0-9._\-+/=]+"),  # Authorization: Bearer <token/JWT>
    re.compile(r"\bsk-[a-zA-Z0-9._\-+/=]{8,}"),  # OpenAI-style keys incl. sk-proj-...
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\s*[=:]\s*\S+"),
)


def redact_secret(secret: str) -> str:
    """Return a stable, non-reversible fingerprint for a secret.

    The result is safe to log: it lets an operator see whether two requests used
    the same credential without ever exposing the credential itself. An empty
    secret returns :data:`REDACTED` (nothing to fingerprint).
    """
    if not secret:
        return REDACTED
    digest = hashlib.sha256(_FINGERPRINT_SALT + secret.encode("utf-8")).hexdigest()
    return f"{SECRET_FINGERPRINT_PREFIX}{digest[:12]}"


def scrub(value: object) -> str:
    """Scrub an arbitrary value before it is logged.

    - Masks any embedded credential-shaped substrings with :data:`REDACTED`.
    - Truncates over-long free text to a short, marked preview so a raw-document
      field cannot leak paragraphs of confidential content into a log line.

    Ids, refs, and short labels pass through unchanged.
    """
    text = value if isinstance(value, str) else str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    if len(text) > _MAX_LOGGED_TEXT:
        return f"{text[:_MAX_LOGGED_TEXT]}…[+{len(text) - _MAX_LOGGED_TEXT} chars]"
    return text
