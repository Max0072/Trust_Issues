# Trust Issues core (ti) image. The image holds no data or models: they live in the TI_DATA_DIR volume.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    TI_DATA_DIR=/data \
    PORT=8000

WORKDIR /app

# Dependencies strictly from uv.lock (the layer is cached until the lock changes)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Code (contracts/ is the JSON Schema, README.md is the package readme)
COPY src ./src
COPY contracts ./contracts
COPY README.md ./README.md
RUN uv sync --frozen --no-dev \
    && useradd --create-home --uid 10001 ti \
    && mkdir -p /data && chown ti:ti /data

ENV PATH="/app/.venv/bin:$PATH"
# Runs as ti by default. The /data volume is often owned by root: if the directory is not
# writable, the entrypoint prints a clear reason and exits with code 78. When started as root,
# the entrypoint chowns /data and drops privileges to ti.
USER ti
EXPOSE 8000

ENTRYPOINT ["python", "-m", "ti.api.entrypoint"]
