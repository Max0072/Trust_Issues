"""Обучение: запуск в фоне и статус запуска."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ti.api import pipeline
from ti.api.deps import DATASET_ID, RUN_ID, AdminSvc, ReadSvc, check_id
from ti.api.pipeline import dump
from ti.contracts import TrainingParams

router = APIRouter(tags=["training"])


class TrainingRunRequest(BaseModel):
    dataset_id: str | None = None
    """None — актуальный датасет (все версии + метки)."""
    params: TrainingParams | None = None


@router.post("/v1/training-runs", status_code=202)
def start_training(svc: AdminSvc, body: TrainingRunRequest | None = None) -> dict[str, Any]:
    body = body or TrainingRunRequest()
    if body.dataset_id is not None:
        check_id(body.dataset_id, DATASET_ID, "dataset_id")
    return dump(svc.start_training(body.dataset_id, body.params))


@router.get("/v1/training-runs/{run_id}")
def get_training(run_id: str, svc: ReadSvc) -> dict[str, Any]:
    check_id(run_id, RUN_ID, "run_id")
    return dump(pipeline.read_training_run(run_id, svc.settings))
