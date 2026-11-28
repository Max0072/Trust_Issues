"""Приём файлов и меток, проверки, сырое хранилище, версии датасета.

Владеет: ``data/uploads/``, ``data/datasets/``, ``data/labels/``.
Вход — файлы сущностей в upload-форме (ti.contracts.ENTITY_SPECS, stored=False).
Выход — версия датасета (артефакт 1): ``<datasets_root>/<ds_NNNN>/<entity>.parquet``
в stored-форме (IBAN → HMAC + производные колонки), ``manifest.json`` (DatasetManifest с
ValidationReport) и копия ``control_cases.json``, если источник её прислал.

Импортирует только ti.contracts.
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
    """Создать пустую загрузку (POST /v1/training/datasets или /v1/serving/datasets). Возвращает upload_id вида ``up_NNNN``.

    ``purpose`` — назначение будущей версии: TRAINING (обучение, пороги, мониторинг) или SERVING
    (история движка решений); хранится в ``purpose.json`` загрузки."""
    return _store.create_upload(uploads_root, purpose)


def upload_purpose(upload_dir: Path) -> DatasetPurpose:
    """Назначение загрузки (нет файла — TRAINING)."""
    return _store.upload_purpose(upload_dir)


def put_entity_file(
    upload_dir: Path,
    entity: str,
    source: Path | bytes,
    *,
    fmt: Literal["parquet", "csv"] | None = None,
) -> Path:
    """Положить файл сущности в загрузку (PUT /v1/training|serving/datasets/{id}/files/{entity}).

    Принимает Parquet или CSV (UTF-8; формат по расширению или ``fmt``). Хранит как
    ``<upload_dir>/<entity>.parquet`` в upload-форме. Неизвестная сущность → ValueError.
    Полная проверка — только при commit.
    """
    return _store.put_entity_file(upload_dir, entity, source, fmt=fmt)


def put_control_cases(upload_dir: Path, source: Path | bytes) -> Path:
    """Положить ``control_cases.json`` (ti.contracts.ControlCaseSet) в загрузку."""
    return _store.put_control_cases(upload_dir, source)


def validate_upload(upload_dir: Path, *, iban_hash_key: bytes) -> ValidationReport:
    """Проверить загрузку без записи версии (все проверки из data-spec.md, «Проверки при commit»).

    error: схема и типы, обязательные поля, ссылки (EntitySpec.references; labels.subject_id →
    payments/accounts по subject_type), дубликаты ключей, known_at < event_time.
    warning: доля пропусков выше порога (по умолчанию 0.10), значения вне диапазона
    (сумма ≤ 0, дата в будущем), дни без данных, мало меток (доля по каждой метке).
    Отсутствующие необязательные сущности → missing_entities; отсутствующие необязательные
    колонки → missing_optional_fields (``entity.field``).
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
    """Проверить загрузку и зафиксировать неизменяемую версию датасета.

    ``purpose`` (None — из загрузки, см. :func:`create_upload`) пишется в manifest.json. Контуры
    TRAINING и SERVING независимы: одинаковые customer_id/account_id в них допустимы; внутри контура
    повтор id — обновление (действует строка с более поздним known_at).

    ``progress`` (ti.contracts.CommitProgressCallback) получает ход проверки: сущность, которая
    проверяется, сколько сущностей и строк пройдено, затем ссылки, метки и запись версии.

    При error ничего не пишет и бросает :class:`DatasetRejected`.
    При успехе пишет ``<datasets_root>/<ds_NNNN>/``:

    * все сущности в stored-форме (``ti.contracts.write_entity(..., stored=True)``): IBAN-колонки
      заменены по ``ti.contracts.IBAN_COLUMNS`` (``hash_iban``, ``iban_country``, ``iban_bank_code``);
    * ``labels.parquet`` = метки загрузки + метки из ``labels_store_dir`` (POST /v1/serving/labels) +
      созревание: платёж без метки, у которого ``event_time + maturation_days <= period.to``,
      получает HONEST с source=MATURATION, known_at = event_time + maturation_days;
      файл пишется через ``ti.contracts.write_labels``;
    * ``control_cases.json`` (если был в загрузке);
    * ``manifest.json`` (DatasetManifest: report, period, iban_key_fingerprint).

    После успешного commit в ``upload_dir`` остаётся только ``report.json``: файлы сущностей и
    ``control_cases.json`` с открытыми IBAN удаляются. Возвращает отчёт со status=COMMITTED и dataset_id.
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
    """`ti datasets commit <dir> --purpose training|serving`: create_upload + put_entity_file для каждого
    ``<entity>.parquet|csv`` в ``src_dir`` (+ control_cases.json) + commit_upload."""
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
    """Файлы сущностей загрузки (+ control_cases.json): размер и число строк по метаданным Parquet.
    После успешного commit файлов в загрузке нет — см. :func:`dataset_files`."""
    return _store.upload_files(upload_dir)


def dataset_files(dataset_dir: Path) -> dict[str, UploadedFile]:
    """Файлы версии датасета: размер и число строк (из manifest.json)."""
    return _store.dataset_files(dataset_dir)


def read_upload_report(upload_dir: Path) -> ValidationReport | None:
    """Отчёт последнего завершённого commit загрузки (COMMITTED или REJECTED); не было — None."""
    return _store.read_upload_report(upload_dir)


def append_labels(labels_store_dir: Path, rows: Sequence[LabelRow]) -> Path:
    """POST /v1/serving/labels: дописать метки новым файлом ``labels_NNNN.parquet`` (ti.contracts.write_labels).

    Старые строки не меняются: замена метки = новая строка с более поздним known_at.
    Ссылки на субъекты проверяются при следующем commit, не здесь.
    """
    return _store.append_labels(labels_store_dir, rows)


def list_datasets(datasets_root: Path) -> list[DatasetManifest]:
    """Все версии датасета, по возрастанию version."""
    return _store.list_datasets(datasets_root)


def latest_dataset(datasets_root: Path) -> DatasetManifest | None:
    """Последняя версия датасета или None."""
    return _store.latest_dataset(datasets_root)


def base_datasets(datasets_root: Path, purposes: Sequence[DatasetPurpose | str] | None = None) -> list[DatasetManifest]:
    """Загруженные версии (без собранных ``merge:``) выбранных назначений, по возрастанию version."""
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
