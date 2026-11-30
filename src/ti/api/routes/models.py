"""Models: list, approval, release, rollback."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ti import registry
from ti.api import pipeline
from ti.api.deps import MODEL_VERSION, AdminSvc, ApiError, ReadSvc, actor, check_id
from ti.api.pipeline import dump
from ti.contracts import ModelName

router = APIRouter(tags=["training-models"])


class ApproveRequest(BaseModel):
    force: bool = False
    """Approve despite blocking failures (checks, control cases); recorded in the registry."""
    reason: str = ""
    actor: str | None = None


class ActorRequest(BaseModel):
    actor: str | None = None


@router.get("/v1/training/models")
def list_models(svc: ReadSvc) -> dict[str, Any]:
    reg = svc.storage.registry
    return {"models": dump(registry.list_models(reg)), "active": dump(registry.active_release(reg))}


@router.post("/v1/training/models/{version}/approve")
def approve(version: str, svc: AdminSvc, body: ApproveRequest | None = None) -> dict[str, Any]:
    check_id(version, MODEL_VERSION, "version")
    body = body or ApproveRequest()
    entry = pipeline.run_approve(version, svc.settings, actor=actor(body.actor), force=body.force, reason=body.reason)
    return dump(entry)


@router.post("/v1/training/models/{version}/promote")
def promote(version: str, svc: AdminSvc, body: ActorRequest | None = None) -> dict[str, Any]:
    check_id(version, MODEL_VERSION, "version")
    change = svc.promote(version, actor=actor(body.actor if body else None))
    return {"entry": dump(change.entry), "engine": svc.status_view(), "changed": change.engine is not None}


@router.post("/v1/training/models/{version}/rollback")
def rollback(version: str, svc: AdminSvc, body: ActorRequest | None = None) -> dict[str, Any]:
    """``version`` is a model name (fraud) or any of its versions (fraud-0003): the CHAMPION of that model is rolled back."""
    name = version.rsplit("-", 1)[0] if MODEL_VERSION.match(version) else version
    try:
        model = ModelName(name)
    except ValueError:
        raise ApiError(400, "bad_request", f"unknown model: {version!r}") from None
    change = svc.rollback(model, actor=actor(body.actor if body else None))
    return {"entry": dump(change.entry), "engine": svc.status_view(), "changed": True}
