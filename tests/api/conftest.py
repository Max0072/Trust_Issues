"""Общие фикстуры HTTP-тестов: сервис на пустом TI_DATA_DIR в tmp_path, тестовые ключи."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import read_control_cases

FIX = Path(__file__).resolve().parents[1] / "fixtures"
UPLOAD = FIX / "upload"
IBAN_KEY = json.loads((FIX / "fixture_info.json").read_text())["iban_hash_key"].encode()

DATA_KEY = "test-data-key"
ADMIN_KEY = "test-admin-key"
DATA = {"X-API-Key": DATA_KEY}
ADMIN = {"X-API-Key": ADMIN_KEY}


def control_requests() -> dict[str, dict]:
    cases = read_control_cases(UPLOAD / "control_cases.json").cases
    return {c.case_id: c.request.model_dump(mode="json") for c in cases}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    """Сервис без моделей: решения → 503 not_ready, остальное работает."""
    app = create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    """Существующая установка: данные образца, выпуск 0001 действует, режима в состоянии ещё нет."""
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def ready_client(released: Settings) -> Iterator[TestClient]:
    """Сервис с выпущенными моделями образца: решения принимаются."""
    app = create_app(released, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Загрузка в оба контура. Контуры данных независимы: TRAINING — обучение, пороги, мониторинг;
# SERVING — история движка решений. Тест, который фиксирует данные и потом решает по их клиентам,
# загружает их дважды (как `ti bootstrap`).
# ---------------------------------------------------------------------------


def datasets_url(purpose: str = "TRAINING") -> str:
    """Загрузки контура: назначение задаёт адрес (``/v1/training/datasets`` | ``/v1/serving/datasets``)."""
    return {"TRAINING": "/v1/training/datasets", "SERVING": "/v1/serving/datasets"}[purpose]


def upload_files(c: TestClient, src: Path = UPLOAD, *, purpose: str = "TRAINING",
                 control_cases: bool = True) -> str:
    """Новая загрузка контура ``purpose`` с файлами каталога ``src`` (Parquet + control_cases.json) → upload_id."""
    base = datasets_url(purpose)
    r = c.post(base, headers=DATA)
    assert r.status_code == 201 and r.json()["purpose"] == purpose, r.text
    up = r.json()["upload_id"]
    for f in sorted(src.glob("*.parquet")):
        r = c.put(f"{base}/{up}/files/{f.stem}", content=f.read_bytes(),
                  headers={**DATA, "Content-Type": "application/octet-stream"})
        assert r.status_code == 200, r.text
    if control_cases and (src / "control_cases.json").exists():
        r = c.put(f"{base}/{up}/files/control_cases", content=(src / "control_cases.json").read_bytes(),
                  headers=DATA)
        assert r.status_code == 200, r.text
    return up


def commit_upload(c: TestClient, up: str, *, purpose: str = "TRAINING") -> dict:
    r = c.post(f"{datasets_url(purpose)}/{up}/commit?wait=true", headers=DATA)
    assert r.status_code == 200, r.text
    return r.json()


def upload_both(c: TestClient, src: Path = UPLOAD, *, control_cases: bool = True) -> tuple[dict, dict]:
    """Каталог в оба контура через HTTP: (отчёт TRAINING, отчёт SERVING)."""
    train = commit_upload(c, upload_files(c, src, purpose="TRAINING", control_cases=control_cases))
    serve = commit_upload(c, upload_files(c, src, purpose="SERVING", control_cases=control_cases), purpose="SERVING")
    return train, serve


def commit_both(src: Path, s: Settings, *, source: str = "test"):  # type: ignore[no-untyped-def]
    """Каталог в оба контура без HTTP (как `ti bootstrap`): (отчёт TRAINING, отчёт SERVING)."""
    from ti.api import pipeline
    from ti.contracts import DatasetPurpose

    return (pipeline.run_commit(src, s, source=source, purpose=DatasetPurpose.TRAINING),
            pipeline.run_commit(src, s, source=source, purpose=DatasetPurpose.SERVING))
