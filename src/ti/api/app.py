"""FastAPI: the BUILD.md routes ("HTTP API") on top of the same ti.api.pipeline functions the CLI calls.

Routes are split by area into ``ti/api/routes/<area>.py`` and are mounted from the list
``ti.api.routes.ROUTE_MODULES``; shared dependencies (keys, service, stores) are in ``ti.api.deps``.
This file only assembles the application: lifespan, shared error handlers, router mounting.
"""

from __future__ import annotations

import importlib
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ti import datasets, registry, training
from ti.api import pipeline
from ti.api.deps import ApiError
from ti.api.pipeline import Settings, dump
from ti.api.routes import ROUTE_MODULES
from ti.api.service import AuthConfig, Service, TrainingBusy, api_docs_enabled
from ti.contracts import StorageConflict
from ti.contracts.versions import ContractMismatch

log = logging.getLogger("ti.api")

__all__ = ["ApiError", "create_app"]


def _err(status: int, error: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "message": message, **extra})


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _err(exc.status, exc.error, exc.message, **exc.extra)

    @app.exception_handler(datasets.DatasetRejected)
    async def _rejected(_: Request, exc: datasets.DatasetRejected) -> JSONResponse:
        return _err(422, "dataset_rejected", "data rejected by checks", report=dump(exc.report))

    @app.exception_handler(registry.RegistryError)
    async def _registry(_: Request, exc: registry.RegistryError) -> JSONResponse:
        return _err(409, "registry_error", str(exc))

    @app.exception_handler(ContractMismatch)
    async def _mismatch(_: Request, exc: ContractMismatch) -> JSONResponse:
        return _err(409, "contract_mismatch", str(exc))

    @app.exception_handler(StorageConflict)
    async def _storage_conflict(_: Request, exc: StorageConflict) -> JSONResponse:
        return _err(409, "conflict", str(exc))

    @app.exception_handler(pipeline.OutcomeConflict)
    async def _outcome_conflict(_: Request, exc: pipeline.OutcomeConflict) -> JSONResponse:
        return _err(409, "outcome_conflict", str(exc))

    @app.exception_handler(TrainingBusy)
    async def _busy(_: Request, exc: TrainingBusy) -> JSONResponse:
        return _err(409, "training_busy", str(exc))

    @app.exception_handler(training.TrainingDataError)
    async def _train_data(_: Request, exc: training.TrainingDataError) -> JSONResponse:
        return _err(422, "training_data_error", str(exc))

    @app.exception_handler(FileNotFoundError)
    async def _not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
        return _err(404, "not_found", str(exc))

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        return _err(400, "bad_request", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
                  for e in exc.errors()]
        return _err(422, "validation_error", "request body does not match the schema", errors=errors)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _err(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def _internal(request: Request, exc: Exception) -> JSONResponse:
        log.exception("error handling %s %s", request.method, request.url.path)
        return _err(500, "internal_error", "internal service error; details in the process log")


def create_app(settings: Settings | None = None, auth: AuthConfig | None = None) -> FastAPI:
    """Without arguments, settings and keys are read from the environment at startup (lifespan)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = Service(settings or Settings.from_env(), auth_cfg)
        svc.start()  # no keys and no TI_ALLOW_NO_AUTH=1 -> RuntimeError, the process does not start
        app.state.service = svc
        for hook in startup:
            try:
                hook(app, svc)
            except Exception:  # noqa: BLE001 - a failing optional startup step does not bring the service down
                log.exception("startup step %s failed", getattr(hook, "__module__", hook))
        try:
            yield
        finally:
            svc.stop()

    auth_cfg = auth or AuthConfig.from_env()
    # /docs, /redoc and /openapi.json describe the API (same as docs/REFERENCE.md and contracts/schemas) and
    # serve no data: every call made from them needs its own key. On by default; TI_API_DOCS=0 turns them off.
    docs = {} if api_docs_enabled() else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="Trust Issues", version="0.1.0", lifespan=lifespan, **docs)
    _install_error_handlers(app)
    startup: list = []
    for name in ROUTE_MODULES:
        mod = importlib.import_module(f"ti.api.routes.{name}")
        app.include_router(mod.router)
        for exc_type, handler in getattr(mod, "EXCEPTION_HANDLERS", {}).items():
            app.add_exception_handler(exc_type, handler)
        if getattr(mod, "STARTUP", None) is not None:
            startup.append(mod.STARTUP)
    return app
