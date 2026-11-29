"""``POST /v1/demo/reset`` — стереть демо-историю (решения, watchlist, метки, события, память процесса).

Только при ``TI_DEMO_RESET_ENABLED=1``; иначе 404. Ключ — тот же, которым guard вызывает ядро (данных)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ti.api import demo_reset, pipeline
from ti.api.deps import ApiError, DataSvc

router = APIRouter(tags=["demo"])


@router.post("/v1/demo/reset")
def reset_demo(svc: DataSvc) -> dict[str, Any]:
    if not demo_reset.enabled():
        raise ApiError(404, "not_found", "Not Found")
    removed = svc.demo_reset()
    pipeline.audit_event(svc.settings, "demo_reset", detail=removed, strict=False)  # цепочка продолжается
    return {"reset": True, "removed": removed}
