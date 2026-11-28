"""HTTP API: FastAPI-приложение, собирающее модули в один процесс.

Маршруты BUILD.md («HTTP API») — в ti.api.app поверх функций ti.api.pipeline (те же
цепочки, что у CLI). Состояние процесса (ключи, движок решений, фоновое обучение) —
ti.api.service. Запуск: ``uvicorn ti.api:app``; настройки и ключи читаются из окружения
при старте.
"""

from __future__ import annotations

from ti.api.app import create_app

app = create_app()

__all__ = ["app", "create_app"]
