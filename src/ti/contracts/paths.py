"""Artifact paths relative to TI_DATA_DIR (./data by default). One function per artifact.

All functions take an optional ``root``; without it the root is taken from the environment.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

DATA_DIR_ENV = "TI_DATA_DIR"
IBAN_KEY_ENV = "TI_IBAN_HASH_KEY"
"""HMAC key for IBANs. Only the assembly layer (cli/api) reads it and passes it to modules as an argument."""


def data_dir(root: Path | None = None) -> Path:
    return Path(root) if root is not None else Path(os.environ.get(DATA_DIR_ENV, "./data"))


# --- 1. Dataset version -----------------------------------------------------
def uploads_root(root: Path | None = None) -> Path:
    return data_dir(root) / "uploads"


def upload_dir(upload_id: str, root: Path | None = None) -> Path:
    """An uncommitted upload (POST /v1/training/datasets or /v1/serving/datasets): entity files before commit."""
    return uploads_root(root) / upload_id


def datasets_root(root: Path | None = None) -> Path:
    return data_dir(root) / "datasets"


def dataset_dir(dataset_id: str, root: Path | None = None) -> Path:
    return datasets_root(root) / dataset_id


# --- 2. Feature table ------------------------------------------------------
def feature_tables_root(root: Path | None = None) -> Path:
    return data_dir(root) / "features"


def feature_table_dir(feature_table_id: str, root: Path | None = None) -> Path:
    return feature_tables_root(root) / feature_table_id


# --- 3. Model package ------------------------------------------------------
def models_root(root: Path | None = None) -> Path:
    return data_dir(root) / "models"


def model_package_dir(version: str, root: Path | None = None) -> Path:
    """data/models/<name>-<NNNN>/"""
    return models_root(root) / version


# --- 4. Decision config ----------------------------------------------------
def decision_configs_root(root: Path | None = None) -> Path:
    return data_dir(root) / "config" / "decision"


def decision_config_path(version: str, root: Path | None = None) -> Path:
    return decision_configs_root(root) / f"{version}.json"


# --- 5. Decision log -------------------------------------------------------
def decision_log_dir(root: Path | None = None) -> Path:
    return data_dir(root) / "decisions"


# --- 6. Labels -------------------------------------------------------------
def labels_dir(root: Path | None = None) -> Path:
    """Store of labels received via POST /v1/serving/labels (appended as files). commit includes them in the dataset."""
    return data_dir(root) / "labels"


def events_dir(root: Path | None = None) -> Path:
    """Raw store of appended events (``<entity>/events_NNNN.parquet``, stored form): this is where
    POST /v1/serving/payments/{id}/outcome writes the payment order row with its outcome. Part of the current dataset."""
    return data_dir(root) / "events"


# --- Service ----------------------------------------------------------------
def registry_path(root: Path | None = None) -> Path:
    return data_dir(root) / "registry" / "registry.json"


def training_run_path(run_id: str, root: Path | None = None) -> Path:
    return data_dir(root) / "training_runs" / f"{run_id}.json"


def mule_alerts_path(root: Path | None = None) -> Path:
    return data_dir(root) / "mule" / "alerts.jsonl"


def relative_to_data(path: Path, root: Path | None = None) -> str:
    """Path relative to TI_DATA_DIR (for writing to the registry)."""
    return str(Path(path).resolve().relative_to(data_dir(root).resolve()))


# --- Identifiers ------------------------------------------------------------
ID_PREFIXES = {
    "dataset": "ds_",
    "upload": "up_",
    "feature_table": "ft_",
    "decision_config": "dc-",
    "training_run": "tr_",
}
"""Id format: <prefix><NNNN>. Model version: <name>-<NNNN> (fraud-0001)."""


def next_id(parent: Path, prefix: str, suffix: str = "", width: int = 4) -> str:
    """The next free id of the form <prefix><NNNN> among the names in ``parent`` (files or folders).

    ``suffix`` is the file extension (".json") when ids are stored as files.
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
    """Sort key by the numeric suffix of the name (labels_10000 after labels_9999)."""
    p = Path(path)
    stem = p.name[: -len("".join(p.suffixes))] if p.suffixes else p.name
    m = _NUMBER_SUFFIX.match(stem)
    if m is None:
        return (stem, -1, p.name)
    return (m.group(1), int(m.group(2)), p.name)


def sort_numbered(paths: Iterable[Path]) -> list[Path]:
    """Files of the form <prefix><NNNN>.<ext>, sorted by number rather than as strings."""
    return sorted(paths, key=numbered_sort_key)


def model_version_id(name: str, number: int) -> str:
    return f"{name}-{number:04d}"
