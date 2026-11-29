"""Маршруты HTTP API по областям: один файл — один ``router = APIRouter(...)``.

Подключение — одна строка в :data:`ROUTE_MODULES` (имя файла без ``.py``). Модуль может
дополнительно объявить ``EXCEPTION_HANDLERS: dict[type[Exception], handler]`` — app.py
зарегистрирует их сам, и ``STARTUP(app, service)`` — вызывается после старта сервиса
(не должен блокировать старт: долгую работу — в фоновый поток). Общие зависимости (ключи, сервис, хранилища) — ``ti.api.deps``.
"""

from __future__ import annotations

ROUTE_MODULES: tuple[str, ...] = (
    "health",
    "mode",
    "datasets",
    "training",
    "models",
    "decision_config",
    "decisions",
    "monitoring",
    "read",
    "watchlist",
    "sources_boc",
    "sources_jinius",
    "sources_bank",
    "audit",
    "demo",
    "status",
    "settings",  # последним: каталог /v1/settings/{section_id} не должен перехватывать маршруты выше
)
