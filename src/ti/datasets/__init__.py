"""Intake of files and labels, checks, raw storage, dataset versions.

Owns: ``data/uploads/``, ``data/datasets/``, ``data/labels/``.
Input: entity files in upload form (ti.contracts.ENTITY_SPECS, stored=False).
Output: a dataset version (artifact 1): ``<datasets_root>/<ds_NNNN>/<entity>.parquet``
in stored form (IBAN → HMAC + derived columns), ``manifest.json`` (DatasetManifest with
ValidationReport) and a copy of ``control_cases.json`` if the source sent one.

Imports only ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal, Sequence

from ti.contracts import (
    CommitProgressCallback,
    DatasetManifest,
    DatasetPurpose,
    LabelRow,
    UploadedFile,
    ValidationReport,
)
from ti.datasets import _store
from ti.datasets._store import DatasetRejected, append_events, current_dataset, latest_per_source


def create_upload(uploads_root: Path, purpose: DatasetPurpose | str = DatasetPurpose.TRAINING) -> str:
    """Create an empty upload (POST /v1/training/datasets or /v1/serving/datasets). Returns an upload_id like ``up_NNNN``.

    ``purpose`` is the purpose of the future version: TRAINING (training, thresholds, monitoring) or
    SERVING (decision engine history); stored in the upload's ``purpose.json``."""
    return _store.create_upload(uploads_root, purpose)


def upload_purpose(upload_dir: Path) -> DatasetPurpose:
    """Purpose of the upload (no file means TRAINING)."""
    return _store.upload_purpose(upload_dir)


def put_entity_file(
    upload_dir: Path,
    entity: str,
    source: Path | bytes,
    *,
    fmt: Literal["parquet", "csv"] | None = None,
) -> Path:
    """Put an entity file into the upload (PUT /v1/training|serving/datasets/{id}/files/{entity}).

    Accepts Parquet or CSV (UTF-8; format from the extension or ``fmt``). Stores it as
    ``<upload_dir>/<entity>.parquet`` in upload form. Unknown entity → ValueError.
    Full validation happens only at commit.
    """
    return _store.put_entity_file(upload_dir, entity, source, fmt=fmt)


def put_control_cases(upload_dir: Path, source: Path | bytes) -> Path:
    """Put ``control_cases.json`` (ti.contracts.ControlCaseSet) into the upload."""
    return _store.put_control_cases(upload_dir, source)


def validate_upload(upload_dir: Path, *, iban_hash_key: bytes) -> ValidationReport:
    """Validate the upload without writing a version (all checks from data-spec.md,
    "Commit checks").

    error: schema and types, required fields, references (EntitySpec.references;
    labels.subject_id → payments/accounts by subject_type), duplicate keys, known_at < event_time.
    warning: null share above the threshold (0.10 by default), out-of-range values
    (amount ≤ 0, date in the future), days without data, few labels (share per label).
    Missing optional entities → missing_entities; missing optional
    columns → missing_optional_fields (``entity.field``).
    """
    return _store.validate_upload(upload_dir, iban_hash_key=iban_hash_key)


def commit_upload(
    upload_dir: Path,
    datasets_root: Path,
    *,
    iban_hash_key: bytes,
    labels_store_dir: Path | None = None,
    source: str | None = None,
    maturation_days: int = 30,
    now: datetime | None = None,
    progress: CommitProgressCallback | None = None,
    purpose: DatasetPurpose | str | None = None,
) -> ValidationReport:
    """Validate the upload and commit an immutable dataset version.

    ``purpose`` (None means taken from the upload, see :func:`create_upload`) is written to
    manifest.json. The TRAINING and SERVING contours are independent: the same
    customer_id/account_id may appear in both; within a contour a repeated id is an update (the row
    with the later known_at wins).

    ``progress`` (ti.contracts.CommitProgressCallback) receives validation progress: the entity
    being checked, how many entities and rows are done, then references, labels and version write.

    On error writes nothing and raises :class:`DatasetRejected`.
    On success writes ``<datasets_root>/<ds_NNNN>/``:

    * all entities in stored form (``ti.contracts.write_entity(..., stored=True)``): IBAN columns
      replaced per ``ti.contracts.IBAN_COLUMNS`` (``hash_iban``, ``iban_country``,
      ``iban_bank_code``);
    * ``labels.parquet`` = upload labels + labels from ``labels_store_dir``
      (POST /v1/serving/labels) +
      maturation: an unlabeled payment with ``event_time + maturation_days <= period.to``
      gets HONEST with source=MATURATION, known_at = event_time + maturation_days;
      the file is written via ``ti.contracts.write_labels``;
    * ``control_cases.json`` (if it was in the upload);
    * ``manifest.json`` (DatasetManifest: report, period, iban_key_fingerprint).

    After a successful commit only ``report.json`` remains in ``upload_dir``: entity files and
    ``control_cases.json`` with plaintext IBANs are deleted. Returns a report with status=COMMITTED
    and dataset_id.
    """
    return _store.commit_upload(
        upload_dir,
        datasets_root,
        iban_hash_key=iban_hash_key,
        labels_store_dir=labels_store_dir,
        source=source,
        maturation_days=maturation_days,
        now=now,
        progress=progress,
        purpose=purpose,
    )


def commit_directory(
    src_dir: Path,
    uploads_root: Path,
    datasets_root: Path,
    *,
    iban_hash_key: bytes,
    labels_store_dir: Path | None = None,
    source: str | None = None,
    purpose: DatasetPurpose | str = DatasetPurpose.TRAINING,
) -> ValidationReport:
    """`ti datasets commit <dir> --purpose training|serving`: create_upload + put_entity_file
    for each ``<entity>.parquet|csv`` in ``src_dir`` (+ control_cases.json) + commit_upload."""
    return _store.commit_directory(
        src_dir,
        uploads_root,
        datasets_root,
        iban_hash_key=iban_hash_key,
        labels_store_dir=labels_store_dir,
        source=source,
        purpose=purpose,
    )


def upload_files(upload_dir: Path) -> dict[str, UploadedFile]:
    """Entity files of the upload (+ control_cases.json): size and row count from Parquet metadata.
    After a successful commit the upload has no files; see :func:`dataset_files`."""
    return _store.upload_files(upload_dir)


def dataset_files(dataset_dir: Path) -> dict[str, UploadedFile]:
    """Files of a dataset version: size and row count (from manifest.json)."""
    return _store.dataset_files(dataset_dir)


def read_upload_report(upload_dir: Path) -> ValidationReport | None:
    """Report of the upload's last finished commit (COMMITTED or REJECTED); None if none."""
    return _store.read_upload_report(upload_dir)


def append_labels(labels_store_dir: Path, rows: Sequence[LabelRow]) -> Path:
    """POST /v1/serving/labels: append labels as a new ``labels_NNNN.parquet`` file (ti.contracts.write_labels).

    Old rows are never changed: replacing a label = a new row with a later known_at.
    Subject references are checked at the next commit, not here.
    """
    return _store.append_labels(labels_store_dir, rows)


def list_datasets(datasets_root: Path) -> list[DatasetManifest]:
    """All dataset versions, in ascending version order."""
    return _store.list_datasets(datasets_root)


def latest_dataset(datasets_root: Path) -> DatasetManifest | None:
    """The latest dataset version, or None."""
    return _store.latest_dataset(datasets_root)


def base_datasets(datasets_root: Path, purposes: Sequence[DatasetPurpose | str] | None = None) -> list[DatasetManifest]:
    """Uploaded versions (no built ``merge:`` ones) of the given purposes, by ascending version."""
    return _store.base_datasets(datasets_root, purposes)


__all__ = [
    "DatasetRejected",
    "append_events",
    "append_labels",
    "base_datasets",
    "commit_directory",
    "commit_upload",
    "create_upload",
    "current_dataset",
    "latest_per_source",
    "dataset_files",
    "latest_dataset",
    "list_datasets",
    "put_control_cases",
    "put_entity_file",
    "read_upload_report",
    "upload_purpose",
    "upload_files",
    "validate_upload",
]
