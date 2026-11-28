"""Аудит и удаление по запросу субъекта (ключ администратора).

- ``GET /v1/audit`` — журнал: фильтры по событию, объекту, кто, времени; постранично;
- ``GET /v1/audit/verify`` — проверка цепочки хешей, первая повреждённая запись;
- ``POST /v1/serving/subjects/{customer_id}/erase`` — удаление субъекта (``dry_run=true`` — только план).

Сбой записи аудита административного действия → 503 ``audit_unavailable`` (обработчик ниже
действует для всех маршрутов).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import JSONResponse

from ti import audit
from ti.api.deps import AdminSvc, check_id
from ti.api.pipeline import dump, to_aware
from ti.api.routes.monitoring import clear_reference_cache
from ti.contracts import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT

router = APIRouter()

CUSTOMER_ID = re.compile(r"^[A-Za-z0-9_.:@-]{1,128}$")
ACTION = re.compile(r"^[a-z_]{1,40}$")


@router.get("/v1/audit", tags=["audit"])
def list_audit(
    svc: AdminSvc,
    event: Annotated[str | None, Query(description="Событие: decision, commit, approve, erase …")] = None,
    subject: Annotated[str | None, Query(max_length=200, description="Объект: decision_id, версия, dataset_id …")] = None,
    actor: Annotated[str | None, Query(max_length=200, description="Роль (admin) или роль:имя (admin:alice)")] = None,
    since: datetime | None = None,
    until: datetime | None = None,
    cursor: Annotated[str | None, Query(max_length=2000)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)] = DEFAULT_PAGE_LIMIT,
) -> dict[str, Any]:
    """Записи в порядке журнала (старые первыми); ``next_cursor`` — следующая страница."""
    if event is not None:
        check_id(event, ACTION, "event")
    page = svc.audit.query(action=event, subject=subject, actor=actor,
                           since=to_aware(since) if since else None, until=to_aware(until) if until else None,
                           cursor=cursor, limit=limit)
    return {"items": [e.model_dump(mode="json") for e in page.items], "next_cursor": page.next_cursor}


@router.get("/v1/audit/verify", tags=["audit"])
def verify_audit(svc: AdminSvc) -> dict[str, Any]:
    """Пересчитать цепочку: ``ok``, сколько проверено, ``first_bad`` — первая повреждённая запись."""
    return dump(svc.audit.verify())


@router.post("/v1/serving/subjects/{customer_id}/erase", tags=["serving-subjects"])
def erase_subject(
    customer_id: str,
    svc: AdminSvc,
    dry_run: bool = False,
    x_actor: Annotated[str | None, Header(alias="X-Actor")] = None,
) -> dict[str, Any]:
    """Удалить клиента: строки — из сырого хранилища, событий и версий датасета; запросы в журнале
    решений обезличиваются; онлайн-хранилище забывает клиента; в аудит — запись без персональных данных.
    Повтор идемпотентен (``already_erased``); прерванное удаление повтор продолжает по сохранённому
    списку идентификаторов (``resumed``). В аудите — план (до изменений) и итог. Решения по платежам на
    время удаления не останавливаются. ``dry_run=true`` — что будет затронуто, ничего не меняется."""
    check_id(customer_id, CUSTOMER_ID, "customer_id")
    with audit.caller("admin", x_actor):
        report = svc.erase_subject(customer_id, actor=x_actor or "api", dry_run=dry_run)
    if not dry_run and report.changed:
        clear_reference_cache()  # таблица признаков обучения в памяти мониторинга могла содержать субъекта
    return dump(report)


async def _audit_unavailable(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": "audit_unavailable",
                                                  "message": f"действие отклонено: {exc}"})


EXCEPTION_HANDLERS = {audit.AuditUnavailable: _audit_unavailable}

