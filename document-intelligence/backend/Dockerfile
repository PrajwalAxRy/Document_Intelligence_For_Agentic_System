# RHP Document Intelligence — backend image (Milestone 5.4).
#
# Python 3.11 slim + `uv` for reproducible dependency resolution. The build
# installs dependencies from the locked project, copies the app, and serves the
# ASGI entry point (`app.api.main:app`) with uvicorn. A HEALTHCHECK polls the
# in-app `/health` liveness probe so compose (and any orchestrator) can gate
# dependents on a genuinely-ready backend, not just a running process.

FROM python:3.11-slim AS base

# uv is copied from its official distroless image — pinned for reproducibility.
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Install into the system environment (no nested venv) so `python -m` and the
    # console entry points resolve without activation inside the container.
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy

# curl is used by the container HEALTHCHECK below.
RUN apt-get update \
    && apt-get install --no-install-recommends -y curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependency layer first for cache efficiency: only re-resolves when the project
# manifest changes, not on every source edit.
COPY pyproject.toml ./
RUN uv pip install --system --no-cache .

# Application source.
COPY app ./app
COPY scripts ./scripts

# Run as an unprivileged user (defence in depth): the runtime image installs no
# dev/test dependencies (`uv pip install .` resolves only the runtime deps from
# pyproject, not the [dependency-groups] dev group), and the process owns no files
# it needs to write. Create a non-root user and drop to it.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Liveness: the app's own /health endpoint (no DB/Qdrant/LLM dependency).
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -sf http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
