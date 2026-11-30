"""Training: start a run in the background, list runs, and get run status with progress (step, CatBoost iterations, ETA)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from ti.api import pipeline
from ti.api.deps import DATASET_ID, RUN_ID, AdminSvc, ReadSvc, check_id
from ti.api.pipeline import dump
from ti.contracts import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT, TrainingParams

router = APIRouter(tags=["training-runs"])


class TrainingRunRequest(BaseModel):
    dataset_id: str | None = None
    """None means the current dataset (all versions + labels)."""
    params: TrainingParams | None = None


@router.post("/v1/training/runs", status_code=202)
def start_training(svc: AdminSvc, body: TrainingRunRequest | None = None) -> dict[str, Any]:
    body = body or TrainingRunRequest()
    if body.dataset_id is not None:
        check_id(body.dataset_id, DATASET_ID, "dataset_id")
    return dump(svc.start_training(body.dataset_id, body.params))


@router.get("/v1/training/runs")
def list_training_runs(
    svc: ReadSvc,
    cursor: Annotated[str | None, Query(pattern=r"^\d{1,9}$")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)] = DEFAULT_PAGE_LIMIT,
) -> dict[str, Any]:
    """Training runs, newest first; ``next_cursor`` is the next page."""
    page = pipeline.list_training_runs(svc.settings, cursor=cursor, limit=limit)
    return {"items": dump(page.items), "next_cursor": page.next_cursor}


@router.get("/v1/training/runs/{run_id}")
def get_training(run_id: str, svc: ReadSvc) -> dict[str, Any]:
    check_id(run_id, RUN_ID, "run_id")
    return dump(pipeline.read_training_run(run_id, svc.settings))
