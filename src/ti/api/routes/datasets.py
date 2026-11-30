"""Данные двух контуров: ``/v1/training/datasets`` и ``/v1/serving/datasets`` — загрузки, commit (в фоне или
``?wait=true``), статус загрузки, список версий; метки работы — ``POST /v1/serving/labels``.

Назначение (``purpose``) задаёт адрес; в запросе его нет, в ответах и манифесте оно остаётся."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti import datasets
from ti.api import commits, pipeline
from ti.api.deps import ENTITY, UPLOAD_ID, AdminSvc, ApiError, DataSvc, ReadSvc, check_id
from ti.api.pipeline import dump
from ti.contracts import CancelledAfterWarning, DatasetPurpose, DatasetUploadStatus, LabelBatch, paths

CONTOURS: dict[DatasetPurpose, str] = {
    DatasetPurpose.TRAINING: "/v1/training",
    DatasetPurpose.SERVING: "/v1/serving",
}
"""Назначение загрузки задаёт адрес: контур обучения и контур работы — у каждого свои ``datasets``."""

_CONTOUR_NAME = {DatasetPurpose.TRAINING: "training", DatasetPurpose.SERVING: "serving"}

router = APIRouter()


def datasets_url(purpose: DatasetPurpose | str, upload_id: str | None = None) -> str:
    """Адрес загрузок контура (``/v1/training/datasets`` или ``/v1/serving/datasets``), с ``upload_id`` — её статус."""
    base = f"{CONTOURS[DatasetPurpose(purpose)]}/datasets"
    return base if upload_id is None else f"{base}/{upload_id}"


def _in_contour(upload_id: str, svc: Any, purpose: DatasetPurpose) -> None:
    """Загрузка другого контура по этому адресу не видна: 404, как несуществующая."""
    check_id(upload_id, UPLOAD_ID, "upload_id")
    d = paths.upload_dir(upload_id, svc.settings.data_root)
    if not d.is_dir() or datasets.upload_purpose(d) != purpose:
        raise ApiError(404, "not_found", f"upload {upload_id} is not in the {_CONTOUR_NAME[purpose]} contour")


def _contour_routes(purpose: DatasetPurpose) -> None:
    base = datasets_url(purpose)
    tag = f"{CONTOURS[purpose].rsplit('/', 1)[-1]}-datasets"

    @router.post(base, status_code=201, tags=[tag], name=f"{purpose.value.lower()}_create_upload")
    def create_upload(svc: DataSvc) -> dict[str, str]:
        """Новая загрузка этого контура. TRAINING — обучение, пороги, мониторинг, автопереобучение;
        SERVING — история движка решений. Контуры независимы: одни и те же данные для обоих
        загружаются дважды, каждый раз по адресу своего контура."""
        upload_id = pipeline.upload_create(svc.settings, purpose)
        return {"upload_id": upload_id, "status": "OPEN", "purpose": purpose.value}

    @router.get(base, tags=[tag], name=f"{purpose.value.lower()}_list_datasets")
    def list_datasets(svc: ReadSvc) -> list[dict[str, Any]]:
        """Версии датасета этого контура."""
        found = datasets.list_datasets(paths.datasets_root(svc.settings.data_root))
        return dump([m for m in found if m.purpose == purpose])

    @router.put(base + "/{upload_id}/files/{entity}", tags=[tag], name=f"{purpose.value.lower()}_put_file")
    async def put_file(
        upload_id: str,
        entity: str,
        request: Request,
        svc: DataSvc,
        format: Annotated[Literal["parquet", "csv"] | None, Query()] = None,  # noqa: A002
    ) -> dict[str, Any]:
        _in_contour(upload_id, svc, purpose)
        return await _put_file(upload_id, entity, request, svc, format)

    @router.post(base + "/{upload_id}/commit", status_code=202, tags=[tag], name=f"{purpose.value.lower()}_commit")
    def commit(upload_id: str, svc: DataSvc, wait: bool = False) -> Any:
        """По умолчанию 202: проверка идёт в фоне, ход и итог — ``GET …/datasets/{upload_id}`` этого контура.
        ``?wait=true`` — синхронно: 200 и отчёт проверки (отказ — 422 с отчётом).
        Commit этой загрузки уже идёт — 409 ``commit_busy``."""
        _in_contour(upload_id, svc, purpose)
        res = commits.commit(upload_id, svc.settings, source=f"api:{upload_id}", wait=wait,
                             on_committed=svc.after_commit)
        if wait:
            return JSONResponse(status_code=200, content=dump(res))
        view = DatasetUploadStatus(upload_id=upload_id, status=res.status, started_at=res.started_at,
                                   purpose=purpose)
        return {**dump(view), "status_url": datasets_url(purpose, upload_id)}

    @router.get(base + "/{upload_id}", tags=[tag], name=f"{purpose.value.lower()}_upload_status")
    def upload_status(upload_id: str, svc: ReadSvc) -> dict[str, Any]:
        """Состояние загрузки: UPLOADING / COMMITTING / COMMITTED / FAILED; файлы по сущностям (размер, строки);
        в COMMITTING — какая сущность проверяется и сколько пройдено; по окончании — dataset_id и отчёт
        (или ошибки)."""
        _in_contour(upload_id, svc, purpose)
        return dump(commits.upload_status(upload_id, svc.settings))


async def _put_file(upload_id: str, entity: str, request: Request, svc: Any, format: str | None) -> dict[str, Any]:  # noqa: A002
    check_id(entity, ENTITY, "entity")
    limit = svc.settings.max_upload_bytes
    too_big = ApiError(413, "payload_too_large",
                       f"file exceeds {limit // (1024 * 1024)} MB (TI_MAX_UPLOAD_MB); split the upload")
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise too_big
    # тело пишется потоком во временный файл (не в память), с пределом размера
    tmp_dir = paths.uploads_root(svc.settings.data_root)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".incoming_", dir=tmp_dir)
    tmp = Path(tmp_name)
    size, head = 0, b""
    try:
        with os.fdopen(fd, "wb") as fh:
            async for chunk in request.stream():
                if not chunk:
                    continue
                size += len(chunk)
                if size > limit:
                    raise too_big
                if len(head) < 4:
                    head = (head + chunk)[:4]
                fh.write(chunk)
        if size == 0:
            raise ApiError(400, "bad_request", "empty body: send the entity file (Parquet or CSV)")
        fmt = format
        if fmt is None and entity not in ("control_cases", "control_cases.json"):
            ctype = request.headers.get("content-type", "")
            fmt = "csv" if "csv" in ctype else "parquet" if head == b"PAR1" else None
            if fmt is None:
                raise ApiError(400, "bad_request",
                               "format not detected: use ?format=csv|parquet or Content-Type: text/csv")
        stored = await run_in_threadpool(pipeline.upload_put, upload_id, entity, tmp, svc.settings, fmt=fmt)
    finally:
        tmp.unlink(missing_ok=True)
    return {"upload_id": upload_id, "entity": entity, "file": stored.name, "bytes": size}


for _p in CONTOURS:
    _contour_routes(_p)


class FromServingBody(BaseModel):
    """Body of POST /v1/training/harvests (every field optional)."""

    model_config = ConfigDict(extra="forbid")
    as_of: AwareDatetime | None = None
    """Labels and outcomes known after this moment are not used (default: now)."""
    maturation_days: int | None = Field(None, ge=1)
    """Maturation period (default: 30, as in training)."""
    cancelled_after_warning: CancelledAfterWarning | None = None
    """Default: the retraining policy's ``cancelled_after_warning``."""


@router.post("/v1/training/harvests", status_code=201, tags=["training-harvests"], name="training_harvest")
def upload_from_serving(svc: AdminSvc, body: FromServingBody | None = None) -> dict[str, Any]:
    """Serving history → a new TRAINING upload labelled by the feedback rules (the same step as
    ``ti datasets export-serving``): one label per payment, holdout mark, ``harvest_report.json``. Nothing is
    committed: review the upload (``GET /v1/training/datasets/{upload_id}``), then commit it with
    ``POST /v1/training/datasets/{upload_id}/commit``. No serving history — 404."""
    from ti.api.serving_export import export_to_upload

    b = body or FromServingBody()
    try:
        upload_id, exp = export_to_upload(svc.settings, as_of=b.as_of, maturation_days=b.maturation_days,
                                          cancelled_after_warning=b.cancelled_after_warning)
    except FileNotFoundError as exc:
        raise ApiError(404, "not_found", str(exc)) from exc
    return {"upload_id": upload_id, "status": "OPEN", "purpose": DatasetPurpose.TRAINING.value,
            "status_url": datasets_url(DatasetPurpose.TRAINING, upload_id),
            "commit_url": datasets_url(DatasetPurpose.TRAINING, upload_id) + "/commit",
            "export": dump(exp)}


@router.post("/v1/serving/labels", status_code=201, tags=["serving-labels"])
def post_labels(batch: LabelBatch, svc: DataSvc) -> dict[str, Any]:
    """Метки приходят из работы (решения оператора, жалобы) и остаются в контуре работы."""
    stored = pipeline.run_append_labels(batch.labels, svc.settings)
    svc.add_labels(batch.labels)  # модели не загружены — метки всё равно в хранилище меток
    return {"file": stored.name, "rows": len(batch.labels)}


async def _commit_busy(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"error": "commit_busy", "message": str(exc)})


EXCEPTION_HANDLERS = {commits.CommitBusy: _commit_busy}
