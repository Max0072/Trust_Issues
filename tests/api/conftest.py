"""Общие фикстуры HTTP-тестов: сервис на пустом TI_DATA_DIR в tmp_path, тестовые ключи."""

from __future__ import annotations

import json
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
    app = create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app) as c:
        yield c
