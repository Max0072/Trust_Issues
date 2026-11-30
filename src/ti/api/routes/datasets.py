"""Data of the two tracks: ``/v1/training/datasets`` and ``/v1/serving/datasets`` — uploads, commit (in the background or
``?wait=true``), upload status, list of versions; serving labels — ``POST /v1/serving/labels``.

The purpose (``purpose``) is set by the address; it is not in the request, but stays in responses and the manifest."""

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
"""The upload purpose is set by the address: the training track and the serving track each have their own ``datasets``."""

_CONTOUR_NAME = {DatasetPurpose.TRAINING: "training", DatasetPurpose.SERVING: "serving"}

router = APIRouter()


def datasets_url(purpose: DatasetPurpose | str, upload_id: str | None = None) -> str:
    """Upload address of a track (``/v1/training/datasets`` or ``/v1/serving/datasets``); with ``upload_id``, its status."""
    base = f"{CONTOURS[DatasetPurpose(purpose)]}/datasets"
    return base if upload_id is None else f"{base}/{upload_id}"


def _in_contour(upload_id: str, svc: Any, purpose: DatasetPurpose) -> None:
    """An upload of the other track is not visible at this address: 404, as if it did not exist."""
    check_id(upload_id, UPLOAD_ID, "upload_id")
    d = paths.upload_dir(upload_id, svc.settings.data_root)
    if not d.is_dir() or datasets.upload_purpose(d) != purpose:
        raise ApiError(404, "not_found", f"upload {upload_id} is not in the {_CONTOUR_NAME[purpose]} contour")


def _contour_routes(purpose: DatasetPurpose) -> None:
    base = datasets_url(purpose)
    tag = f"{CONTOURS[purpose].rsplit('/', 1)[-1]}-datasets"

    @router.post(base, status_code=201, tags=[tag], name=f"{purpose.value.lower()}_create_upload")
    def create_upload(svc: DataSvc) -> dict[str, str]:
        """New upload for this track. TRAINING: training, thresholds, monitoring, automatic retraining;
        SERVING: decision engine history. The tracks are independent: the same data for both
        is uploaded twice, each time to the address of its own track."""
        upload_id = pipeline.upload_create(svc.settings, purpose)
        return {"upload_id": upload_id, "status": "OPEN", "purpose": purpose.value}

    @router.get(base, tags=[tag], name=f"{purpose.value.lower()}_list_datasets")
    def list_datasets(svc: ReadSvc) -> list[dict[str, Any]]:
        """Dataset versions of this track."""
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
        """202 by default: validation runs in the background; progress and result via ``GET …/datasets/{upload_id}`` of this track.
        ``?wait=true``: synchronous — 200 and the validation report (rejection → 422 with the report).
        A commit of this upload is already running → 409 ``commit_busy``."""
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
        """Upload state: UPLOADING / COMMITTING / COMMITTED / FAILED; files per entity (size, rows);
        in COMMITTING, which entity is being validated and how far it has got; when finished, dataset_id and the report
        (or errors)."""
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
    # the body is streamed to a temporary file (not into memory), with a size limit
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
    """Labels come from serving (operator decisions, complaints) and stay in the serving track."""
    stored = pipeline.run_append_labels(batch.labels, svc.settings)
    svc.add_labels(batch.labels)  # models not loaded: labels still go to the label store
    return {"file": stored.name, "rows": len(batch.labels)}


async def _commit_busy(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"error": "commit_busy", "message": str(exc)})


EXCEPTION_HANDLERS = {commits.CommitBusy: _commit_busy}
