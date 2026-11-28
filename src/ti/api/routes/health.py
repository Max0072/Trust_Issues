"""GET /healthz."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Header, Request

from ti.api.service import Service
from ti.contracts import FEATURE_SET_VERSION

router = APIRouter(tags=["service"])


@router.get("/healthz")
def healthz(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> dict[str, Any]:
    """Без ключа — только status и mode (полный/деградация); подробности (версии, датасет, причина
    деградации, режим сервиса ``service_mode``) — с любым ключом (или когда авторизация отключена)."""
    svc: Service | None = getattr(request.app.state, "service", None)
    if svc is None:
        return {"status": "starting"}
    st = svc.engine.status
    if svc.auth.enabled and svc.auth.scope_of(x_api_key) is None:
        return {"status": "ok", "mode": st.mode}
    return {
        "status": "ok",
        "mode": st.mode,
        "models_loaded": st.mode == "full",
        "degraded_reason": st.degraded_reason,
        "models": st.models.as_dict() if st.models else None,
        "decision_config_version": st.decision_config_version,
        "dataset_id": st.dataset_id,
        "feature_set_version": FEATURE_SET_VERSION,
        "loaded_at": st.loaded_at.isoformat(),
        "mule_scores_as_of": st.mule_scores_as_of.isoformat() if st.mule_scores_as_of else None,
        "auth": "keys" if svc.auth.enabled else "disabled",
        "training_run": svc.training_run_id if svc.training_active else None,
        "service_mode": svc.mode.mode.value,
        "storage": svc.storage.kind,
    }
