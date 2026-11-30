"""Shared fixtures for HTTP tests: the service on an empty TI_DATA_DIR in tmp_path, test keys."""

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
    """Service without models: decisions → 503 not_ready, everything else works."""
    app = create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    """An existing installation: sample data, release 0001 is active, no mode in the state yet."""
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def ready_client(released: Settings) -> Iterator[TestClient]:
    """Service with the sample's released models: decisions are made."""
    app = create_app(released, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Upload to both tracks. The data tracks are independent: TRAINING is for training, thresholds, monitoring;
# SERVING is the decision engine history. A test that commits data and then decides for its customers
# uploads it twice (like `ti bootstrap`).
# ---------------------------------------------------------------------------


def datasets_url(purpose: str = "TRAINING") -> str:
    """Track uploads: the purpose selects the path (``/v1/training/datasets`` | ``/v1/serving/datasets``)."""
    return {"TRAINING": "/v1/training/datasets", "SERVING": "/v1/serving/datasets"}[purpose]


def upload_files(c: TestClient, src: Path = UPLOAD, *, purpose: str = "TRAINING",
                 control_cases: bool = True) -> str:
    """New ``purpose`` track upload with the files of directory ``src`` (Parquet + control_cases.json) → upload_id."""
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
    """The directory into both tracks over HTTP: (TRAINING report, SERVING report)."""
    train = commit_upload(c, upload_files(c, src, purpose="TRAINING", control_cases=control_cases))
    serve = commit_upload(c, upload_files(c, src, purpose="SERVING", control_cases=control_cases), purpose="SERVING")
    return train, serve


def commit_both(src: Path, s: Settings, *, source: str = "test"):  # type: ignore[no-untyped-def]
    """The directory into both tracks without HTTP (like `ti bootstrap`): (TRAINING report, SERVING report)."""
    from ti.api import pipeline
    from ti.contracts import DatasetPurpose

    return (pipeline.run_commit(src, s, source=source, purpose=DatasetPurpose.TRAINING),
            pipeline.run_commit(src, s, source=source, purpose=DatasetPurpose.SERVING))
