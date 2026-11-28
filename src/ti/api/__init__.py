"""HTTP API: FastAPI-приложение, собирающее модули в один процесс.

Фаза 1: только /healthz. Маршруты из BUILD.md («HTTP API») добавляет фаза 3 поверх
функций ti.api.pipeline (те же цепочки, что у CLI). Запуск: ``uvicorn ti.api:app``.
"""

from __future__ import annotations

from fastapi import FastAPI

from ti.contracts import FEATURE_SET_VERSION

app = FastAPI(title="Trust Issues", version="0.1.0")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "feature_set_version": FEATURE_SET_VERSION}
