"""FastAPI application factory (Milestone 5.1).

:func:`create_app` assembles the analyst-facing HTTP service: OpenAPI metadata,
a ``GET /health`` liveness probe, structured error handlers, and the four
routers (ingest, summary, chat, source-resolution). Every external handle is
injected via FastAPI dependencies (:mod:`app.api.dependencies`) so tests drive
the whole surface with fakes — no DB, no Qdrant, no LLM, no API keys.
"""

from __future__ import annotations

from fastapi import FastAPI, Response

from app.api.errors import register_exception_handlers
from app.api.routers import chat, documents, sessions, sources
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
    async def metrics() -> Response:
        """Prometheus scrape endpoint: request/quality metrics in text format.

        Exposes the key quality rates (citation-coverage, abstention,
        flagged-numeric) plus request/error counts and latency. Plain text so a
        Prometheus server scrapes it directly; no client library required.
        """
        return Response(
            content=get_metrics().render_prometheus(),
            media_type=PROMETHEUS_CONTENT_TYPE,
        )

    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(sessions.router)
    app.include_router(sources.router)

    return app


__all__ = ["create_app"]
