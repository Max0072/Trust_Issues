"""Пути артефактов относительно TI_DATA_DIR (по умолчанию ./data). Одна функция на артефакт.

Все функции принимают необязательный ``root``; без него корень берётся из окружения.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

DATA_DIR_ENV = "TI_DATA_DIR"
IBAN_KEY_ENV = "TI_IBAN_HASH_KEY"
"""Ключ HMAC для IBAN. Читает только слой сборки (cli/api) и передаёт модулям аргументом."""


def data_dir(root: Path | None = None) -> Path:
    return Path(root) if root is not None else Path(os.environ.get(DATA_DIR_ENV, "./data"))


# --- 1. Версия датасета -----------------------------------------------------
def uploads_root(root: Path | None = None) -> Path:
    return data_dir(root) / "uploads"


def upload_dir(upload_id: str, root: Path | None = None) -> Path:
    """Незафиксированная загрузка (POST /v1/training/datasets или /v1/serving/datasets): файлы сущностей до commit."""
    return uploads_root(root) / upload_id


def datasets_root(root: Path | None = None) -> Path:
    return data_dir(root) / "datasets"


def dataset_dir(dataset_id: str, root: Path | None = None) -> Path:
    return datasets_root(root) / dataset_id


# --- 2. Таблица признаков ---------------------------------------------------
def feature_tables_root(root: Path | None = None) -> Path:
    return data_dir(root) / "features"


def feature_table_dir(feature_table_id: str, root: Path | None = None) -> Path:
    return feature_tables_root(root) / feature_table_id


# --- 3. Пакет модели --------------------------------------------------------
def models_root(root: Path | None = None) -> Path:
    return data_dir(root) / "models"


def model_package_dir(version: str, root: Path | None = None) -> Path:
    """data/models/<name>-<NNNN>/"""
    return models_root(root) / version


# --- 4. Конфигурация решений ------------------------------------------------
def decision_configs_root(root: Path | None = None) -> Path:
    return data_dir(root) / "config" / "decision"


def decision_config_path(version: str, root: Path | None = None) -> Path:
    return decision_configs_root(root) / f"{version}.json"


# --- 5. Журнал решений ------------------------------------------------------
def decision_log_dir(root: Path | None = None) -> Path:
    return data_dir(root) / "decisions"


# --- 6. Метки ---------------------------------------------------------------
def labels_dir(root: Path | None = None) -> Path:
    """Хранилище меток, пришедших через POST /v1/serving/labels (дописывается файлами). commit включает их в датасет."""
    return data_dir(root) / "labels"


def events_dir(root: Path | None = None) -> Path:
    """Сырое хранилище дописанных событий (``<entity>/events_NNNN.parquet``, stored-форма): сюда
    POST /v1/serving/payments/{id}/outcome пишет строку поручения с исходом. Входит в актуальный датасет."""
    return data_dir(root) / "events"


# --- Служебное --------------------------------------------------------------
def registry_path(root: Path | None = None) -> Path:
    return data_dir(root) / "registry" / "registry.json"


def training_run_path(run_id: str, root: Path | None = None) -> Path:
    return data_dir(root) / "training_runs" / f"{run_id}.json"


def mule_alerts_path(root: Path | None = None) -> Path:
    return data_dir(root) / "mule" / "alerts.jsonl"


def generated_root(root: Path | None = None) -> Path:
    """Куда `ti demo bootstrap` пишет синтетику перед commit."""
    return data_dir(root) / "generated"


def relative_to_data(path: Path, root: Path | None = None) -> str:
    """Путь относительно TI_DATA_DIR (для записи в реестр)."""
    return str(Path(path).resolve().relative_to(data_dir(root).resolve()))


# --- Идентификаторы ---------------------------------------------------------
ID_PREFIXES = {
    "dataset": "ds_",
    "upload": "up_",
    "feature_table": "ft_",
    "decision_config": "dc-",
    "training_run": "tr_",
}
"""Формат id: <префикс><NNNN>. Версия модели: <name>-<NNNN> (fraud-0001)."""


def next_id(parent: Path, prefix: str, suffix: str = "", width: int = 4) -> str:
    """Следующий свободный id вида <prefix><NNNN> среди имён в ``parent`` (файлов или папок).

    ``suffix`` — расширение файлов (".json"), если id хранятся файлами.
    """
    parent = Path(parent)
    best = 0
    if parent.exists():
        for p in parent.iterdir():
            name = p.name[: -len(suffix)] if suffix and p.name.endswith(suffix) else p.name
            if name.startswith(prefix) and name[len(prefix) :].isdigit():
                best = max(best, int(name[len(prefix) :]))
    return f"{prefix}{best + 1:0{width}d}"


_NUMBER_SUFFIX = re.compile(r"^(.*?)(\d+)$")


def numbered_sort_key(path: Path | str) -> tuple[str, int, str]:
    """Ключ сортировки по числовому суффиксу имени (labels_10000 после labels_9999)."""
    p = Path(path)
    stem = p.name[: -len("".join(p.suffixes))] if p.suffixes else p.name
    m = _NUMBER_SUFFIX.match(stem)
    if m is None:
        return (stem, -1, p.name)
    return (m.group(1), int(m.group(2)), p.name)


def sort_numbered(paths: Iterable[Path]) -> list[Path]:
    """Файлы вида <prefix><NNNN>.<ext> по номеру, а не по строке."""
    return sorted(paths, key=numbered_sort_key)


def model_version_id(name: str, number: int) -> str:
    return f"{name}-{number:04d}"
