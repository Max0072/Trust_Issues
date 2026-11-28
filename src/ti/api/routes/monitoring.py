"""GET /v1/monitoring."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ti.api import pipeline
from ti.api.deps import ReadSvc
from ti.api.pipeline import dump

router = APIRouter(tags=["monitoring"])


@router.get("/v1/monitoring")
def monitoring(svc: ReadSvc) -> dict[str, Any]:
    return dump(pipeline.run_monitor(svc.settings))
