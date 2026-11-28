"""Данные: загрузки, commit, метки."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool

from ti import datasets
from ti.api import pipeline
from ti.api.deps import ENTITY, UPLOAD_ID, ApiError, DataSvc, ReadSvc, check_id
from ti.api.pipeline import dump
from ti.contracts import LabelBatch, paths

router = APIRouter(tags=["datasets"])


@router.post("/v1/datasets", status_code=201)
def create_upload(svc: DataSvc) -> dict[str, str]:
    upload_id = pipeline.upload_create(svc.settings)
    return {"upload_id": upload_id, "status": "OPEN"}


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


@router.post("/v1/datasets/{upload_id}/commit")
def commit(upload_id: str, svc: DataSvc) -> dict[str, Any]:
    check_id(upload_id, UPLOAD_ID, "upload_id")
    return dump(pipeline.upload_commit(upload_id, svc.settings, source=f"api:{upload_id}"))


@router.post("/v1/labels", status_code=201)
def post_labels(batch: LabelBatch, svc: DataSvc) -> dict[str, Any]:
    stored = pipeline.run_append_labels(batch.labels, svc.settings)
    svc.add_labels(batch.labels)  # модели не загружены — метки всё равно в хранилище меток
    return {"file": stored.name, "rows": len(batch.labels)}
