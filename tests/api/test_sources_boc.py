"""Маршруты источника BoC: только выгрузка данных; платежи исполняет приложение банка. Без сети."""

from __future__ import annotations

import json
import logging
import urllib.parse
from typing import Any, Mapping

import pytest
from fastapi.testclient import TestClient

from ti.contracts import paths
from ti.sources import boc

from .conftest import DATA

SECRET = "very-secret-boc-value"
CLIENT_ID = "cid-test-boc"
ACCOUNT_IBAN = "CY17002001280000001200527600"
ENV = {
    "BOC_CLIENT_ID": CLIENT_ID,
    "BOC_CLIENT_SECRET": SECRET,
    "BOC_SUBSCRIPTION_ID": "Subid000001-1700000000000",
    "BOC_BASE_URL": "https://boc.test/sb/psd2",
}


class FakeBoc:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, str]]] = []

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> boc.Response:
        path = urllib.parse.urlsplit(url).path
        self.calls.append((method, path, dict(headers)))

        def ok(data: Any, status: int = 200) -> boc.Response:
            return boc.Response(status, json.dumps(data).encode())

        if path.endswith("/oauth2/token"):
            return ok({"access_token": "app-token-xyz", "expires_in": 3600})
        if path.endswith("/statement"):
            return ok({"transaction": [{"id": "t1", "postingDate": "01/02/2026", "dcInd": "DEBIT",
                                        "transactionAmount": {"amount": 12.5, "currency": "EUR"},
                                        "description": "coffee"}]})
        if path.endswith("/v1/accounts"):
            return ok([{"accountId": "351012345671", "IBAN": ACCOUNT_IBAN, "currency": "EUR",
                        "accountType": "CURRENT", "balances": [{"amount": 100.0, "balanceType": "CURRENT"}]}])
        return ok({"error": "unexpected"}, 404)

    def paths(self) -> list[str]:
        return [p for _, p, _ in self.calls]


@pytest.fixture
def boc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def fake(client: TestClient) -> FakeBoc:
    f = FakeBoc()
    client.app.state.boc_transport = f
    return f


def _no_secrets(text: str) -> None:
    for s in (SECRET, "app-token-xyz", ACCOUNT_IBAN):
        assert s not in text


def test_dataset_without_env_answers_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    r = client.post("/v1/sources/boc/datasets", json={}, headers=DATA)
    assert r.status_code == 503 and "BOC_CLIENT_ID" in r.json()["message"]
    assert "BOC_REDIRECT_URI" not in r.json()["message"]  # ядру адрес возврата не нужен


def test_dataset_needs_data_key(client: TestClient, boc_env: None) -> None:
    assert client.post("/v1/sources/boc/datasets", json={}).status_code == 401


def test_core_has_no_boc_payment_routes(client: TestClient, boc_env: None, fake: FakeBoc) -> None:
    """Ядро только решает: создание, исполнение и статус платежа в BoC — дело приложения банка."""
    assert client.post("/v1/sources/boc/payments", json={}, headers=DATA).status_code in (404, 405)
    assert client.get("/v1/sources/boc/callback", params={"state": "x" * 40, "code": "c"}).status_code == 404
    assert client.get("/v1/sources/boc/payments/PAY123", headers=DATA).status_code == 404
    paths_ = {getattr(r, "path", "") for r in client.app.routes}
    assert not any(p.startswith("/v1/sources/boc/") and p != "/v1/sources/boc/datasets" for p in paths_)
    assert fake.calls == []


def test_dataset_export_creates_upload(
    client: TestClient, boc_env: None, fake: FakeBoc, settings, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    r = client.post("/v1/sources/boc/datasets", json={}, headers=DATA)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["upload_id"].startswith("up_") and body["status"] == "OPEN"
    assert body["rows"] == {"accounts": 1, "transactions": 1}
    d = paths.upload_dir(body["upload_id"], settings.data_root)
    assert (d / "accounts.parquet").is_file() and (d / "transactions.parquet").is_file()
    _no_secrets(r.text)
    _no_secrets(caplog.text)
