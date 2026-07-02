"""ASGI entry point: ``uvicorn app.api.main:app``.

Configures logging from settings, then exposes the application object built by
:func:`app.api.app.create_app` for the ASGI server to serve.
"""

from __future__ import annotations

from app.api.app import create_app
from app.core.config import get_settings
from app.core.logging import configure_logging

configure_logging(get_settings().log_level)

app = create_app()

__all__ = ["app"]
