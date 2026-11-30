"""GET /healthz (живость, всегда 200) и GET /readyz (готовность: принимаются ли решения).

Решения принимаются, только когда загружены выпущенные модели (CHAMPION). Нет их — сервис жив и
работает (загрузка данных, метки, обучение, одобрение, выпуск, настройки, чтение, аудит), но
``POST /v1/serving/decisions`` и ``/answers`` отвечают 503 ``not_ready`` с причиной.

Пока при старте идёт инициализация истории клиентов из базы банка (``sources_bank``), ``/readyz`` — 503
с причиной «история клиентов ещё не загружена»; ``history_init`` в обоих ответах — её ход и итог.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse

from ti.api import pipeline
from ti.api.pipeline import NotReady
from ti.api.service import Service
from ti.contracts import FEATURE_SET_VERSION

router = APIRouter(tags=["service"])


def _readiness(svc: Service) -> tuple[bool, NotReady | None]:
    nr = svc.not_ready
    return nr is None and svc.ready, nr


def _history_init(request: Request) -> dict[str, Any] | None:
    """Ход инициализации истории клиентов из базы банка в этом процессе (None — не запускалась)."""
    st = getattr(request.app.state, "bank_init", None)
    return {"status": st.status, "error": st.error} if st is not None and st.status else None


@router.get("/healthz")
def healthz(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> dict[str, Any]:
    """Проверка живости (для оркестратора контейнеров): всегда 200. ``ready`` — принимаются ли решения, ``reason`` — почему нет
    (коротко). С любым ключом (или когда авторизация отключена) — подробности: текст ошибки загрузки
    ``reason_detail``, версии, датасет, ``mule_scores_as_of``, режим сервиса ``service_mode``."""
    svc: Service | None = getattr(request.app.state, "service", None)
    if svc is None:
        return {"status": "starting", "ready": False, "reason": "service is starting"}
    ready, nr = _readiness(svc)
    out: dict[str, Any] = {"status": "ok", "ready": ready, "reason": None if ready else (nr.reason if nr else None)}
    if (hist := _history_init(request)) is not None:
        out["history_init"] = hist
    if svc.auth.enabled and svc.auth.scope_of(x_api_key) is None:
        return out
    engine = svc._engine if ready else None
    st = engine.status if engine is not None else None
    out.update({
        "reason_detail": None if ready or nr is None else nr.detail,
        "models": st.models.as_dict() if st is not None and st.models else None,
        "decision_config_version": st.decision_config_version if st is not None else None,
        "dataset_id": st.dataset_id if st is not None else None,
        "feature_set_version": FEATURE_SET_VERSION,
        "loaded_at": st.loaded_at.isoformat() if st is not None else None,
        "mule_scores_as_of": st.mule_scores_as_of.isoformat() if st is not None and st.mule_scores_as_of else None,
        "auth": "keys" if svc.auth.enabled else "disabled",
        "training_run": svc.training_run_id if svc.training_active else None,
        "service_mode": svc.mode.mode.value,
        "mode_notice": pipeline.mode_notice(svc.mode),
        "storage": svc.storage.kind,
    })
    return out


@router.get("/readyz")
def readyz(request: Request) -> JSONResponse:
    """Готовность: 200 — решения принимаются, 503 — нет (``reason``). Без ключа и без подробностей."""
    svc: Service | None = getattr(request.app.state, "service", None)
    if svc is None:
        return JSONResponse(status_code=503, content={"ready": False, "error": "not_ready",
                                                      "reason": "service is starting"})
    hist = _history_init(request)
    if hist is not None and hist["status"] == "RUNNING":
        from ti.api.routes.sources_bank import NOT_LOADED

        return JSONResponse(status_code=503, content={"ready": False, "error": "not_ready", "reason": NOT_LOADED,
                                                      "history_init": hist})
    ready, nr = _readiness(svc)
    if ready:
        return JSONResponse(status_code=200, content={"ready": True, **({"history_init": hist} if hist else {})})
    return JSONResponse(status_code=503, content={"ready": False, "error": "not_ready",
                                                  "reason": nr.reason if nr else NotReady.NO_RELEASE})


async def _not_ready(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, NotReady)
    return JSONResponse(status_code=503, content={"error": "not_ready", "message": str(exc), "reason": exc.reason})


EXCEPTION_HANDLERS = {NotReady: _not_ready}
