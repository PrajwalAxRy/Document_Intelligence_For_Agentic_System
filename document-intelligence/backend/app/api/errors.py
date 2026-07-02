"""Structured error handling for the API (Milestone 5.1).

Every non-2xx response is rendered as an :class:`~app.models.api.ErrorResponse`
so clients get a consistent, machine-readable envelope instead of ad-hoc bodies.
:class:`APIError` is the internal exception type routers raise; the handlers
registered by :func:`register_exception_handlers` also normalize FastAPI's own
``HTTPException`` and validation errors into the same shape.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from app.core.logging import get_logger
from app.models.api import ErrorResponse

log = get_logger(__name__)


class APIError(Exception):
    """An error a router raises to return a structured non-2xx response."""

    def __init__(self, status_code: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error = error
        self.detail = detail


def _envelope(status_code: int, error: str, detail: str) -> JSONResponse:
    body = ErrorResponse(error=error, detail=detail, status_code=status_code)
    return JSONResponse(status_code=status_code, content=body.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Wire the structured-error handlers onto the app."""

    @app.exception_handler(APIError)
    async def _handle_api_error(_: Request, exc: APIError) -> JSONResponse:
        log.info("api_error", error=exc.error, status_code=exc.status_code)
        return _envelope(exc.status_code, exc.error, exc.detail)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        return _envelope(exc.status_code, "http_error", detail)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _envelope(422, "validation_error", str(exc.errors()))

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.warning("api_unhandled_error", error=str(exc))
        return _envelope(500, "internal_error", "An unexpected error occurred.")


__all__ = ["APIError", "register_exception_handlers"]
