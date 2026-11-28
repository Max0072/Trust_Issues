"""Общие зависимости маршрутов: доступ к сервису и хранилищам, ключи, ошибки, проверка id.

Роутер области (``ti/api/routes/<область>.py``) берёт отсюда всё общее и не правит app.py:

    from ti.api.deps import AdminSvc, DataSvc, ReadSvc, ApiError

    router = APIRouter(tags=["watchlist"])

    @router.get("/v1/serving/watchlist")
    def list_watchlist(svc: ReadSvc) -> dict: ...
        # svc.storage.watchlist — хранилище (файлы или Postgres), svc.settings, svc.engine
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Callable

from fastapi import Depends, Header, Request

from ti import audit
from ti.api.service import Scope, Service


class ApiError(Exception):
    """Ошибка с HTTP-статусом: ответ ``{"error": error, "message": message, **extra}``."""

    def __init__(self, status: int, error: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status, self.error, self.message, self.extra = status, error, message, extra


def get_service(request: Request) -> Service:
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        raise ApiError(503, "starting", "сервис ещё не запущен")
    return svc


_FORBIDDEN = {
    "data": "нужен ключ данных (TI_DATA_KEY) или администратора",
    "admin": "нужен ключ администратора (TI_ADMIN_KEY)",
}


def require(scope: Scope) -> Callable[..., Any]:
    """Зависимость: заголовок X-API-Key с правами не ниже ``scope`` (read < data < admin).

    Заодно — кто действует, для аудита (``ti.audit.CALLER``): роль ключа (read | data | admin; без
    авторизации — уровень маршрута) и заголовок ``X-Actor``. Зависимость асинхронная: значение ставится
    в контексте запроса, а синхронный маршрут выполняется в пуле потоков с копией этого контекста —
    все записи аудита маршрута (реестр, watchlist, режим, конфигурация …) берут роль и имя отсюда."""

    async def dep(
        request: Request,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
        x_actor: Annotated[str | None, Header(alias="X-Actor")] = None,
    ) -> Service:
        svc = get_service(request)
        role: str = scope
        if svc.auth.enabled:
            ok = svc.auth.allows(x_api_key, scope)
            if ok is None:
                raise ApiError(401, "unauthorized", "нужен верный заголовок X-API-Key")
            if not ok:
                raise ApiError(403, "forbidden", _FORBIDDEN[scope])
            role = svc.auth.scope_of(x_api_key) or scope
        audit.CALLER.set(audit.Caller(role=role, name=(x_actor or None) and x_actor[:100]))
        return svc

    dep.__name__ = f"require_{scope}"
    return dep


require_read = require("read")
"""Маршруты чтения (GET, кроме отдающих секреты и требующих администратора): любой из трёх ключей."""
require_data = require("data")
"""Загрузка данных, /v1/serving/decisions, ответы, исходы: ключ данных или администратора."""
require_admin = require("admin")
"""Одобрение моделей, конфигурация, режим, обучение: только ключ администратора."""

ReadSvc = Annotated[Service, Depends(require_read)]
DataSvc = Annotated[Service, Depends(require_data)]
AdminSvc = Annotated[Service, Depends(require_admin)]


def check_id(value: str, pattern: re.Pattern[str], what: str) -> str:
    if not pattern.match(value):
        raise ApiError(400, "bad_request", f"некорректный {what}: {value!r}")
    return value


def actor(given: str | None, default: str = "api") -> str:
    return (given or default)[:100]


UPLOAD_ID = re.compile(r"^up_\d{4,}$")
RUN_ID = re.compile(r"^tr_\d{4,}$")
DATASET_ID = re.compile(r"^ds_\d{4,}$")
MODEL_VERSION = re.compile(r"^(fraud|scam_type|mule)-\d{4,}$")
ENTITY = re.compile(r"^[a-z_]{1,40}(\.json)?$")
