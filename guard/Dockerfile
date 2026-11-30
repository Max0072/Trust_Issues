# guard is the second Trust Issues service. The build context is the repository root:
#   docker build -f guard/Dockerfile .
# The core (ti) is installed as a path dependency `..` for ti.contracts; core code is not run.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/app/guard/.venv \
    GUARD_DATA_DIR=/data \
    PORT=8080

WORKDIR /app/guard

# Dependencies strictly from guard/uv.lock (the layer is cached until the lock changes)
COPY pyproject.toml /app/pyproject.toml
COPY README.md /app/README.md
COPY src/ti /app/src/ti
COPY guard/pyproject.toml guard/uv.lock guard/README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY guard/src ./src
RUN uv sync --frozen --no-dev \
    && useradd --create-home --uid 10001 guard \
    && mkdir -p /data && chown guard:guard /data

ENV PATH="/app/guard/.venv/bin:$PATH"
USER guard
EXPOSE 8080

# Listens on $PORT (guard serve reads it itself)
CMD ["guard", "serve"]
