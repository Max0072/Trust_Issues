"""Режим сервиса SHADOW / LIVE: GET /v1/settings/mode (чтение), PUT /v1/settings/mode (администратор)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ti.api import pipeline
from ti.api.deps import AdminSvc, ReadSvc, actor
from ti.api.service import Service
from ti.contracts import DecisionMode

router = APIRouter(tags=["mode"])


class ModeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: DecisionMode
    reason: str = ""
    actor: str | None = None


def _view(svc: Service) -> dict[str, Any]:
    m = svc.mode
    return {
        **m.model_dump(mode="json"),
        "live_allowed": not (blockers := svc.live_blockers()),
        "live_blockers": blockers,
        "applied_action_rule": "SHADOW: applied_action = ALLOW; LIVE: applied_action = decision",
    }


@router.get("/v1/settings/mode")
def get_mode(svc: ReadSvc) -> dict[str, Any]:
    """Режим сервиса. Итоговый режим решения — SHADOW, если SHADOW указан здесь, в конфигурации
    решений или в запросе."""
    return _view(svc)


@router.put("/v1/settings/mode")
def put_mode(body: ModeRequest, svc: AdminSvc,
             x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    """LIVE без выпущенных моделей (CHAMPION) или пока они не загружены → 409 с причиной."""
    svc.set_mode(body.mode, actor=actor(body.actor or x_actor), reason=body.reason)
    return _view(svc)


async def _mode_conflict(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"error": "mode_conflict", "message": str(exc)})


EXCEPTION_HANDLERS = {pipeline.ModeConflict: _mode_conflict}
