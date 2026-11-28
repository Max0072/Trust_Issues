# demo-bank: static UI + proxy to guard. Build context is this folder:
#   docker build -t demo-bank apps/demo-bank
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PORT=8000

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev && useradd --create-home --uid 10001 demo

ENV PATH="/app/.venv/bin:$PATH"
USER demo
EXPOSE 8000

# Listens on $PORT (demo-bank reads it itself)
CMD ["demo-bank"]
