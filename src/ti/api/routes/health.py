"""GET /healthz (liveness, always 200) and GET /readyz (readiness: whether decisions are accepted).

Decisions are accepted only when released models (CHAMPION) are loaded. Without them the service is alive and
works (data upload, labels, training, approval, release, settings, reads, audit), but
``POST /v1/serving/decisions`` and ``/answers`` respond 503 ``not_ready`` with the reason.

While customer history is being initialised from the bank database at startup (``sources_bank``), ``/readyz`` returns 503
with the reason "customer history not loaded yet"; ``history_init`` in both responses shows its progress and result.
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
    """Progress of customer history initialisation from the bank database in this process (None — not started)."""
    st = getattr(request.app.state, "bank_init", None)
    return {"status": st.status, "error": st.error} if st is not None and st.status else None


@router.get("/healthz")
def healthz(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> dict[str, Any]:
    """Liveness check (for the container orchestrator): always 200. ``ready`` says whether decisions are accepted, ``reason`` why not
    (briefly). With any key (or when auth is disabled) details are included: the load error text
    ``reason_detail``, versions, dataset, ``mule_scores_as_of``, service mode ``service_mode``."""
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
    """Readiness: 200 — decisions are accepted, 503 — not (``reason``). No key required and no details."""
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
