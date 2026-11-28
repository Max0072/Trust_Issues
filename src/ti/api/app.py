"""FastAPI: маршруты BUILD.md («HTTP API») поверх тех же функций ti.api.pipeline, что вызывает CLI."""


import logging
import re
from contextlib import asynccontextmanager
from typing import Annotated, Any, Callable, Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from ti import datasets, registry, training
from ti.api import pipeline
from ti.api.pipeline import Settings, dump
from ti.api.service import AuthConfig, Scope, Service, TrainingBusy
from ti.contracts import (
    FEATURE_SET_VERSION,
    ChallengeAnswer,
    Decision,
    DecisionConfig,
    LabelBatch,
    ModelName,
    PaymentRequest,
    TrainingParams,
    paths,
)
from ti.contracts.versions import ContractMismatch

log = logging.getLogger("ti.api")

_UPLOAD_ID = re.compile(r"^up_\d{4,}$")
_RUN_ID = re.compile(r"^tr_\d{4,}$")
_DATASET_ID = re.compile(r"^ds_\d{4,}$")
_MODEL_VERSION = re.compile(r"^(fraud|scam_type|mule)-\d{4,}$")
_ENTITY = re.compile(r"^[a-z_]{1,40}(\.json)?$")


class ApiError(Exception):
    def __init__(self, status: int, error: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status, self.error, self.message, self.extra = status, error, message, extra


def _err(status: int, error: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "message": message, **extra})


def _check_id(value: str, pattern: re.Pattern[str], what: str) -> str:
    if not pattern.match(value):
        raise ApiError(400, "bad_request", f"некорректный {what}: {value!r}")
    return value


# ---------------------------------------------------------------------------
# Тела запросов
# ---------------------------------------------------------------------------


class TrainingRunRequest(BaseModel):
    dataset_id: str | None = None
    """None — актуальный датасет (все версии + метки)."""
    params: TrainingParams | None = None


class ApproveRequest(BaseModel):
    force: bool = False
    """Одобрить вопреки блокирующим провалам (проверки, контрольные случаи); пишется в реестр."""
    reason: str = ""
    actor: str | None = None


class ActorRequest(BaseModel):
    actor: str | None = None


class AnswersRequest(BaseModel):
    answers: list[ChallengeAnswer] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------


def create_app(settings: Settings | None = None, auth: AuthConfig | None = None) -> FastAPI:
    """Без аргументов настройки и ключи читаются из окружения при старте (lifespan)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = Service(settings or Settings.from_env(), auth or AuthConfig.from_env())
        svc.start()  # без ключей и без TI_ALLOW_NO_AUTH=1 — RuntimeError, процесс не стартует
        app.state.service = svc
        yield
        svc.wait_training(timeout=5)

    app = FastAPI(title="Trust Issues", version="0.1.0", lifespan=lifespan)

    def service(request: Request) -> Service:
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            raise ApiError(503, "starting", "сервис ещё не запущен")
        return svc

    def require(scope: Scope) -> Callable[..., Service]:
        def dep(
            request: Request,
            x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
        ) -> Service:
            svc = service(request)
            if not svc.auth.enabled:
                return svc
            granted = svc.auth.scope_of(x_api_key)
            if granted is None:
                raise ApiError(401, "unauthorized", "нужен верный заголовок X-API-Key")
            if scope == "admin" and granted != "admin":
                raise ApiError(403, "forbidden", "нужен ключ администратора (TI_ADMIN_KEY)")
            return svc

        return dep

    DataSvc = Annotated[Service, Depends(require("data"))]
    AdminSvc = Annotated[Service, Depends(require("admin"))]

    # --- ошибки -----------------------------------------------------------
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _err(exc.status, exc.error, exc.message, **exc.extra)

    @app.exception_handler(datasets.DatasetRejected)
    async def _rejected(_: Request, exc: datasets.DatasetRejected) -> JSONResponse:
        return _err(422, "dataset_rejected", "данные отклонены проверками", report=dump(exc.report))

    @app.exception_handler(registry.RegistryError)
    async def _registry(_: Request, exc: registry.RegistryError) -> JSONResponse:
        return _err(409, "registry_error", str(exc))

    @app.exception_handler(ContractMismatch)
    async def _mismatch(_: Request, exc: ContractMismatch) -> JSONResponse:
        return _err(409, "contract_mismatch", str(exc))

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
        return _err(422, "validation_error", "тело запроса не соответствует схеме", errors=errors)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _err(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def _internal(request: Request, exc: Exception) -> JSONResponse:
        log.exception("ошибка обработки %s %s", request.method, request.url.path)
        return _err(500, "internal_error", "внутренняя ошибка сервиса; подробности в журнале процесса")

    # --- служебное --------------------------------------------------------
    @app.get("/healthz")
    def healthz(request: Request) -> dict[str, Any]:
        svc: Service | None = getattr(request.app.state, "service", None)
        if svc is None:
            return {"status": "starting", "feature_set_version": FEATURE_SET_VERSION}
        st = svc.engine.status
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
            "auth": "keys" if svc.auth.enabled else "disabled",
            "training_run": svc.training_run_id if svc.training_active else None,
        }

    # --- данные -----------------------------------------------------------
    @app.post("/v1/datasets", status_code=201)
    def create_upload(svc: DataSvc) -> dict[str, str]:
        upload_id = pipeline.upload_create(svc.settings)
        return {"upload_id": upload_id, "status": "OPEN"}

    @app.get("/v1/datasets")
    def list_datasets(svc: DataSvc) -> list[dict[str, Any]]:
        return dump(datasets.list_datasets(paths.datasets_root(svc.settings.data_root)))

    @app.put("/v1/datasets/{upload_id}/files/{entity}")
    async def put_file(
        upload_id: str,
        entity: str,
        request: Request,
        svc: DataSvc,
        format: Annotated[Literal["parquet", "csv"] | None, Query()] = None,  # noqa: A002
    ) -> dict[str, Any]:
        _check_id(upload_id, _UPLOAD_ID, "upload_id")
        _check_id(entity, _ENTITY, "entity")
        body = await request.body()
        if not body:
            raise ApiError(400, "bad_request", "пустое тело: пришлите файл сущности (Parquet или CSV)")
        fmt = format
        if fmt is None and entity not in ("control_cases", "control_cases.json"):
            ctype = request.headers.get("content-type", "")
            fmt = "csv" if "csv" in ctype else "parquet" if body[:4] == b"PAR1" else None
            if fmt is None:
                raise ApiError(400, "bad_request", "формат не определён: ?format=csv|parquet или Content-Type: text/csv")
        stored = await run_in_threadpool(pipeline.upload_put, upload_id, entity, body, svc.settings, fmt=fmt)
        return {"upload_id": upload_id, "entity": entity, "file": stored.name, "bytes": len(body)}

    @app.post("/v1/datasets/{upload_id}/commit")
    def commit(upload_id: str, svc: DataSvc) -> dict[str, Any]:
        _check_id(upload_id, _UPLOAD_ID, "upload_id")
        return dump(pipeline.upload_commit(upload_id, svc.settings, source=f"api:{upload_id}"))

    @app.post("/v1/labels", status_code=201)
    def post_labels(batch: LabelBatch, svc: DataSvc) -> dict[str, Any]:
        stored = pipeline.run_append_labels(batch.labels, svc.settings)
        svc.engine.add_labels(batch.labels)
        return {"file": stored.name, "rows": len(batch.labels)}

    # --- обучение ---------------------------------------------------------
    @app.post("/v1/training-runs", status_code=202)
    def start_training(svc: AdminSvc, body: TrainingRunRequest | None = None) -> dict[str, Any]:
        body = body or TrainingRunRequest()
        if body.dataset_id is not None:
            _check_id(body.dataset_id, _DATASET_ID, "dataset_id")
        return dump(svc.start_training(body.dataset_id, body.params))

    @app.get("/v1/training-runs/{run_id}")
    def get_training(run_id: str, svc: DataSvc) -> dict[str, Any]:
        _check_id(run_id, _RUN_ID, "run_id")
        return dump(pipeline.read_training_run(run_id, svc.settings))

    # --- модели -----------------------------------------------------------
    @app.get("/v1/models")
    def list_models(svc: DataSvc) -> dict[str, Any]:
        return {
            "models": dump(registry.list_models(svc.settings.registry)),
            "active": dump(registry.active_release(svc.settings.registry)),
        }

    def _actor(given: str | None, default: str = "api") -> str:
        return (given or default)[:100]

    @app.post("/v1/models/{version}/approve")
    def approve(version: str, svc: AdminSvc, body: ApproveRequest | None = None) -> dict[str, Any]:
        _check_id(version, _MODEL_VERSION, "version")
        body = body or ApproveRequest()
        entry = pipeline.run_approve(version, svc.settings, actor=_actor(body.actor), force=body.force,
                                     reason=body.reason)
        return dump(entry)

    @app.post("/v1/models/{version}/promote")
    def promote(version: str, svc: AdminSvc, body: ActorRequest | None = None) -> dict[str, Any]:
        _check_id(version, _MODEL_VERSION, "version")
        entry = pipeline.run_promote(version, svc.settings, actor=_actor(body.actor if body else None))
        engine = svc.reload(f"promote {version}")
        return {"entry": dump(entry), "engine": dump(engine.status)}

    @app.post("/v1/models/{version}/rollback")
    def rollback(version: str, svc: AdminSvc, body: ActorRequest | None = None) -> dict[str, Any]:
        """``version`` — имя модели (fraud) или любая её версия (fraud-0003): откатывается CHAMPION этой модели."""
        name = version.rsplit("-", 1)[0] if _MODEL_VERSION.match(version) else version
        try:
            model = ModelName(name)
        except ValueError:
            raise ApiError(400, "bad_request", f"неизвестная модель: {version!r}") from None
        entry = pipeline.run_rollback(model, svc.settings, actor=_actor(body.actor if body else None))
        engine = svc.reload(f"rollback {model.value}")
        return {"entry": dump(entry), "engine": dump(engine.status)}

    # --- конфигурация решений --------------------------------------------
    @app.get("/v1/decision-config")
    def get_config(svc: DataSvc) -> dict[str, Any]:
        cfg = pipeline.active_decision_config(svc.settings)
        if cfg is None:
            raise ApiError(404, "not_found", "активной конфигурации решений нет (нет выпущенной модели)")
        return dump(cfg)

    @app.put("/v1/decision-config")
    def put_config(cfg: DecisionConfig, svc: AdminSvc,
                   x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
        new = pipeline.run_put_decision_config(cfg, svc.settings, actor=_actor(x_actor))
        engine = svc.reload(f"decision-config {new.version}")
        return {"config": dump(new), "engine": dump(engine.status)}

    @app.post("/v1/decision-config/simulate")
    def simulate(svc: AdminSvc, cfg: DecisionConfig | None = None) -> dict[str, Any]:
        return dump(pipeline.run_simulate(cfg, svc.settings))

    # --- решения ----------------------------------------------------------
    @app.post("/v1/decision", response_model=Decision)
    def decide(req: PaymentRequest, svc: DataSvc) -> Decision:
        return svc.engine.decide(req)

    @app.post("/v1/decision/{decision_id}/answers", response_model=Decision)
    def answers(decision_id: str, body: AnswersRequest, svc: DataSvc) -> Decision:
        return svc.engine.answer(decision_id, body.answers)

    @app.get("/v1/monitoring")
    def monitoring(svc: DataSvc) -> dict[str, Any]:
        return dump(pipeline.run_monitor(svc.settings))

    return app
