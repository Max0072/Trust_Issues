"""Конфигурация решений: активная, новая версия, симуляция."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header

from ti.api import pipeline
from ti.api.deps import AdminSvc, ApiError, ReadSvc, actor
from ti.api.pipeline import dump
from ti.contracts import DecisionConfig

router = APIRouter(tags=["decision-config"])


@router.get("/v1/decision-config")
def get_config(svc: ReadSvc) -> dict[str, Any]:
    cfg = pipeline.active_decision_config(svc.settings)
    if cfg is None:
        raise ApiError(404, "not_found", "активной конфигурации решений нет (нет выпущенной модели)")
    return dump(cfg)


@router.put("/v1/decision-config")
def put_config(cfg: DecisionConfig, svc: AdminSvc,
               x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    new = pipeline.run_put_decision_config(cfg, svc.settings, actor=actor(x_actor))
    engine = svc.reload(f"decision-config {new.version}")
    return {"config": dump(new), "engine": dump(engine.status)}


@router.post("/v1/decision-config/simulate")
def simulate(svc: AdminSvc, cfg: DecisionConfig | None = None) -> dict[str, Any]:
    return dump(pipeline.run_simulate(cfg, svc.settings))
