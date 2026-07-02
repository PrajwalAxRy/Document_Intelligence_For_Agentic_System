"""FastAPI application factory (Milestone 5.1).

:func:`create_app` assembles the analyst-facing HTTP service: OpenAPI metadata,
a ``GET /health`` liveness probe, structured error handlers, and the four
routers (ingest, summary, chat, source-resolution). Every external handle is
injected via FastAPI dependencies (:mod:`app.api.dependencies`) so tests drive
the whole surface with fakes — no DB, no Qdrant, no LLM, no API keys.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response

from app.api.errors import register_exception_handlers
from app.api.routers import chat, documents, review, sessions, sources
from app.api.security import (
    Principal,
    get_audit_store,
    get_current_principal,
    get_principal_provider,
)
from app.core.config import Settings, get_settings
from app.core.metrics import PROMETHEUS_CONTENT_TYPE, get_metrics

_DESCRIPTION = """\
Analyst-facing API for the RHP Document Intelligence System.

- **POST /documents** — ingest a Red Herring Prospectus (upload or path reference).
- **GET /documents/{doc_id}/summary** — faithful, cited executive summary (Part A).
- **POST /chat** — grounded, cited Q&A (Part B); abstention is a first-class answer.
- **POST /sessions** + **/sessions/{id}/chat[/stream]** — multi-turn chat scoped
  to a document version; streamed (SSE) with a terminal citations payload.
- **GET /sources/{ref}** — resolve any citation to its page/section/bbox/URL.

Every claim and tool result carries resolvable provenance; web-sourced facts are a
distinct, separately-cited source class.
"""


def _metrics_principal(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Principal | None:
    """Conditionally authenticate the ``/metrics`` scrape.

    When ``metrics_require_auth`` is off (the default), the endpoint is public and
    this returns ``None``. When on, it delegates to the normal principal
    dependency, so a missing/invalid credential is rejected with 401 exactly like
    every other protected route.
    """
    if not settings.metrics_require_auth:
        return None
    return get_current_principal(
        request,
        provider=get_principal_provider(),
        audit=get_audit_store(),
        settings=settings,
    )


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="RHP Document Intelligence API",
        version="0.1.0",
        description=_DESCRIPTION,
    )

    register_exception_handlers(app)

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/metrics", tags=["observability"], include_in_schema=False)
    async def metrics(
        _principal: Annotated[Principal | None, Depends(_metrics_principal)],
    ) -> Response:
        """Prometheus scrape endpoint: request/quality metrics in text format.

        Exposes the key quality rates (citation-coverage, abstention,
        flagged-numeric) plus request/error counts and latency. Plain text so a
        Prometheus server scrapes it directly; no client library required.

        Metrics carry only aggregate rates/counts — never document content or PII
        (see :mod:`app.core.tracing`). By default the endpoint is open for an
        in-cluster Prometheus and firewalled at the network layer; set
        ``metrics_require_auth=True`` to require a bearer token instead (enforced
        by :func:`_metrics_principal`).
        """
        return Response(
            content=get_metrics().render_prometheus(),
            media_type=PROMETHEUS_CONTENT_TYPE,
        )

    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(sessions.router)
    app.include_router(sources.router)
    app.include_router(review.router)

    return app


__all__ = ["create_app"]
