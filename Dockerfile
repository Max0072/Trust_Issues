# Trust Issues — образ сервиса для Railway. Данных и моделей в образе нет: они в томе TI_DATA_DIR.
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

# Зависимости строго по uv.lock (слой кешируется, пока lock не меняется)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Код (contracts/ — JSON Schema, docs/BUILD.md — readme пакета)
COPY src ./src
COPY contracts ./contracts
COPY docs/BUILD.md ./docs/BUILD.md
RUN uv sync --frozen --no-dev \
    && useradd --create-home --uid 10001 ti \
    && mkdir -p /data && chown ti:ti /data

ENV PATH="/app/.venv/bin:$PATH"
USER ti
EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn ti.api:app --host 0.0.0.0 --port ${PORT}"]
