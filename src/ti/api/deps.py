"""Shared route dependencies: access to the service and stores, keys, errors, id validation.

An area router (``ti/api/routes/<area>.py``) takes everything shared from here and does not edit app.py:

    from ti.api.deps import AdminSvc, DataSvc, ReadSvc, ApiError

    router = APIRouter(tags=["watchlist"])

    @router.get("/v1/serving/watchlist")
    def list_watchlist(svc: ReadSvc) -> dict: ...
        # svc.storage.watchlist: the store (files or Postgres), svc.settings, svc.engine
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Callable

from fastapi import Depends, Header, Request

from ti import audit
from ti.api.service import Scope, Service


class ApiError(Exception):
    """Error with an HTTP status: response ``{"error": error, "message": message, **extra}``."""

    def __init__(self, status: int, error: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status, self.error, self.message, self.extra = status, error, message, extra


def get_service(request: Request) -> Service:
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        raise ApiError(503, "starting", "service not started yet")
    return svc


_FORBIDDEN = {
    "data": "data key (TI_DATA_KEY) or admin key required",
    "admin": "admin key (TI_ADMIN_KEY) required",
}


def require(scope: Scope) -> Callable[..., Any]:
    """Dependency: an X-API-Key header with rights no lower than ``scope`` (read < data < admin).

    Also records who is acting, for audit (``ti.audit.CALLER``): the key's role (read | data | admin; with
    auth off, the route's level) and the ``X-Actor`` header. The dependency is async: the value is set in
    the request context, and a sync route runs in the thread pool with a copy of that context, so all
    of the route's audit records (registry, watchlist, mode, configuration …) take role and name from
    here."""

    async def dep(
        request: Request,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
        x_actor: Annotated[str | None, Header(alias="X-Actor")] = None,
    ) -> Service:
        svc = get_service(request)
        role: str = scope
        if svc.auth.enabled:
            ok = svc.auth.allows(x_api_key, scope)
            if ok is None:
                raise ApiError(401, "unauthorized", "valid X-API-Key header required")
            if not ok:
                raise ApiError(403, "forbidden", _FORBIDDEN[scope])
            role = svc.auth.scope_of(x_api_key) or scope
        audit.CALLER.set(audit.Caller(role=role, name=(x_actor or None) and x_actor[:100]))
        return svc

    dep.__name__ = f"require_{scope}"
    return dep


require_read = require("read")
"""Read routes (GET, except those that return secrets or need an admin): any of the three keys."""
require_data = require("data")
"""Data uploads, /v1/serving/decisions, answers, outcomes: the data key or the admin key."""
require_admin = require("admin")
"""Model approval, configuration, mode, training: admin key only."""

ReadSvc = Annotated[Service, Depends(require_read)]
DataSvc = Annotated[Service, Depends(require_data)]
AdminSvc = Annotated[Service, Depends(require_admin)]


def check_id(value: str, pattern: re.Pattern[str], what: str) -> str:
    if not pattern.match(value):
        raise ApiError(400, "bad_request", f"invalid {what}: {value!r}")
    return value


def actor(given: str | None, default: str = "api") -> str:
    return (given or default)[:100]


UPLOAD_ID = re.compile(r"^up_\d{4,}$")
RUN_ID = re.compile(r"^tr_\d{4,}$")
DATASET_ID = re.compile(r"^ds_\d{4,}$")
MODEL_VERSION = re.compile(r"^(fraud|scam_type|mule)-\d{4,}$")
ENTITY = re.compile(r"^[a-z_]{1,40}(\.json)?$")
