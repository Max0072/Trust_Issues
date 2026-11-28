# demo-bank: static UI, proxy to guard, payment execution in the BoC sandbox. Build context is the repository root:
#   docker build -f apps/demo-bank/Dockerfile -t demo-bank .
# The core (ti) is a path dependency `../..` for the ti.sources.boc adapter only; the core service is not run here.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/app/apps/demo-bank/.venv \
    PORT=8000

WORKDIR /app/apps/demo-bank

# Dependencies strictly from apps/demo-bank/uv.lock (layer is cached while the lock does not change)
COPY pyproject.toml /app/pyproject.toml
COPY docs/BUILD.md /app/docs/BUILD.md
COPY src/ti /app/src/ti
COPY apps/demo-bank/pyproject.toml apps/demo-bank/uv.lock apps/demo-bank/README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY apps/demo-bank/src ./src
RUN uv sync --frozen --no-dev && useradd --create-home --uid 10001 demo

ENV PATH="/app/apps/demo-bank/.venv/bin:$PATH"
USER demo
EXPOSE 8000

# Listens on $PORT (demo-bank reads it itself)
CMD ["demo-bank"]
