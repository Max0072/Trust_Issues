"""Данные: загрузки, commit (в фоне или ``?wait=true``), статус загрузки, метки."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ti import datasets
from ti.api import commits, pipeline
from ti.api.deps import ENTITY, UPLOAD_ID, ApiError, DataSvc, ReadSvc, check_id
from ti.api.pipeline import dump
from ti.contracts import DatasetPurpose, DatasetUploadStatus, LabelBatch, paths

router = APIRouter(tags=["datasets"])


class CreateUploadBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purpose: DatasetPurpose = DatasetPurpose.TRAINING


@router.post("/v1/datasets", status_code=201)
def create_upload(
    svc: DataSvc,
    purpose: Annotated[DatasetPurpose | None, Query(description="TRAINING (по умолчанию) или SERVING")] = None,
    body: Annotated[CreateUploadBody | None, Body()] = None,
) -> dict[str, str]:
    """Новая загрузка. ``purpose`` (query или тело ``{"purpose": ...}``): TRAINING — обучение, пороги,
    мониторинг, автопереобучение; SERVING — история движка решений. Контуры независимы: одни и те же
    данные для обоих загружаются дважды."""
    if purpose is not None and body is not None and body.purpose != purpose:
        raise ApiError(422, "bad_request", "purpose в query и в теле различаются")
    p = purpose or (body.purpose if body is not None else DatasetPurpose.TRAINING)
    upload_id = pipeline.upload_create(svc.settings, p)
    return {"upload_id": upload_id, "status": "OPEN", "purpose": p.value}


@router.get("/v1/datasets")
def list_datasets(svc: ReadSvc) -> list[dict[str, Any]]:
    return dump(datasets.list_datasets(paths.datasets_root(svc.settings.data_root)))


@router.put("/v1/datasets/{upload_id}/files/{entity}")
async def put_file(
    upload_id: str,
    entity: str,
    request: Request,
    svc: DataSvc,
    format: Annotated[Literal["parquet", "csv"] | None, Query()] = None,  # noqa: A002
) -> dict[str, Any]:
    check_id(upload_id, UPLOAD_ID, "upload_id")
    check_id(entity, ENTITY, "entity")
    limit = svc.settings.max_upload_bytes
    too_big = ApiError(413, "payload_too_large",
                       f"файл больше {limit // (1024 * 1024)} МБ (TI_MAX_UPLOAD_MB); разбейте загрузку")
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
            raise ApiError(400, "bad_request", "пустое тело: пришлите файл сущности (Parquet или CSV)")
        fmt = format
        if fmt is None and entity not in ("control_cases", "control_cases.json"):
            ctype = request.headers.get("content-type", "")
            fmt = "csv" if "csv" in ctype else "parquet" if head == b"PAR1" else None
            if fmt is None:
                raise ApiError(400, "bad_request",
                               "формат не определён: ?format=csv|parquet или Content-Type: text/csv")
        stored = await run_in_threadpool(pipeline.upload_put, upload_id, entity, tmp, svc.settings, fmt=fmt)
    finally:
        tmp.unlink(missing_ok=True)
    return {"upload_id": upload_id, "entity": entity, "file": stored.name, "bytes": size}


@router.post("/v1/datasets/{upload_id}/commit", status_code=202)
def commit(upload_id: str, svc: DataSvc, wait: bool = False) -> Any:
    """По умолчанию 202: проверка идёт в фоне, ход и итог — ``GET /v1/datasets/{upload_id}``.
    ``?wait=true`` — синхронно, как раньше: 200 и отчёт проверки (отказ — 422 с отчётом).
    Commit этой загрузки уже идёт — 409 ``commit_busy``."""
    check_id(upload_id, UPLOAD_ID, "upload_id")
    res = commits.commit(upload_id, svc.settings, source=f"api:{upload_id}", wait=wait,
                         on_committed=svc.after_commit)
    if wait:
        return JSONResponse(status_code=200, content=dump(res))
    view = DatasetUploadStatus(upload_id=upload_id, status=res.status, started_at=res.started_at,
                               purpose=datasets.upload_purpose(paths.upload_dir(upload_id, svc.settings.data_root)))
    return {**dump(view), "status_url": f"/v1/datasets/{upload_id}"}


@router.get("/v1/datasets/{upload_id}")
def upload_status(upload_id: str, svc: ReadSvc) -> dict[str, Any]:
    """Состояние загрузки: UPLOADING / COMMITTING / COMMITTED / FAILED; файлы по сущностям (размер, строки);
    в COMMITTING — какая сущность проверяется и сколько пройдено; по окончании — dataset_id и отчёт
    (или ошибки)."""
    check_id(upload_id, UPLOAD_ID, "upload_id")
    return dump(commits.upload_status(upload_id, svc.settings))


@router.post("/v1/labels", status_code=201)
def post_labels(batch: LabelBatch, svc: DataSvc) -> dict[str, Any]:
    stored = pipeline.run_append_labels(batch.labels, svc.settings)
    svc.add_labels(batch.labels)  # модели не загружены — метки всё равно в хранилище меток
    return {"file": stored.name, "rows": len(batch.labels)}


async def _commit_busy(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"error": "commit_busy", "message": str(exc)})


EXCEPTION_HANDLERS = {commits.CommitBusy: _commit_busy}
