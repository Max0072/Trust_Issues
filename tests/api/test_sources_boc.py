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
    r = client.post("/v1/serving/sources/boc/datasets", json={}, headers=DATA)
    assert r.status_code == 503 and "BOC_CLIENT_ID" in r.json()["message"]
    assert "BOC_REDIRECT_URI" not in r.json()["message"]  # ядру адрес возврата не нужен


def test_dataset_needs_data_key(client: TestClient, boc_env: None) -> None:
    assert client.post("/v1/serving/sources/boc/datasets", json={}).status_code == 401


def test_core_has_no_boc_payment_routes(client: TestClient, boc_env: None, fake: FakeBoc) -> None:
    """Ядро только решает: создание, исполнение и статус платежа в BoC — дело приложения банка."""
    assert client.post("/v1/serving/sources/boc/payments", json={}, headers=DATA).status_code in (404, 405)
    assert client.get("/v1/serving/sources/boc/callback", params={"state": "x" * 40, "code": "c"}).status_code == 404
    assert client.get("/v1/serving/sources/boc/payments/PAY123", headers=DATA).status_code == 404
    paths_ = {getattr(r, "path", "") for r in client.app.routes}
    assert not any(p.startswith("/v1/serving/sources/boc/") and p != "/v1/serving/sources/boc/datasets" for p in paths_)
    assert fake.calls == []


def test_dataset_export_creates_upload(
    client: TestClient, boc_env: None, fake: FakeBoc, settings, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    r = client.post("/v1/serving/sources/boc/datasets", json={}, headers=DATA)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["upload_id"].startswith("up_") and body["status"] == "OPEN"
    assert body["purpose"] == "SERVING"  # история для решений, не обучение
    assert body["rows"] == {"accounts": 1, "transactions": 1, "customers": 1,
                            "devices": 0, "sessions": 0, "payees": 0, "payments": 0, "labels": 0}
    d = paths.upload_dir(body["upload_id"], settings.data_root)
    assert (d / "accounts.parquet").is_file() and (d / "transactions.parquet").is_file()
    assert client.get(f"/v1/serving/datasets/{body['upload_id']}", headers=DATA).json()["purpose"] == "SERVING"
    assert body["next"] == f"POST /v1/serving/datasets/{body['upload_id']}/commit"
    _no_secrets(r.text)
    _no_secrets(caplog.text)


class SandboxLikeBoc(FakeBoc):
    """Как живая песочница: второй счёт — CARD (нет в перечислении) и без IBAN."""

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> boc.Response:
        path = urllib.parse.urlsplit(url).path
        if path.endswith("/v1/accounts"):
            self.calls.append((method, path, dict(headers)))
            return boc.Response(200, json.dumps([
                {"accountId": "351012345671", "IBAN": ACCOUNT_IBAN, "currency": "EUR", "accountType": "CURRENT",
                 "balances": [{"amount": 50000.0, "balanceType": "CURRENT"}]},
                {"accountId": "351092345672", "currency": "EUR", "accountType": "CARD",
                 "balances": [{"amount": 10.0, "balanceType": "AVAILABLE"}]},
            ]).encode())
        return super().__call__(method, url, headers, body, timeout)


def _commit(client: TestClient, upload_id: str):  # type: ignore[no-untyped-def]
    return client.post(f"/v1/serving/datasets/{upload_id}/commit?wait=true", headers=DATA)


SOURCE_GAPS = {("transactions", "counterparty_iban"), ("transactions", "counterparty_name"),
               ("transactions", "payment_type")}
"""Чего нет в выписках песочницы: контракт (схема датасета 1.3) допускает пусто, commit показывает
предупреждением ``null_share``, значения не выдумываются."""


def _null_warnings(rep: dict) -> set[tuple[str, str | None]]:
    return {(ent, w.get("field")) for ent, r in rep["entities"].items() for w in r["warnings"]
            if w["check"] == "null_share"}


def test_dataset_commit_as_serving_passes_with_source_gaps(client: TestClient, boc_env: None, fake: FakeBoc) -> None:
    """Загрузка — справочник истории (SERVING): все сущности на месте (клиент подписки, пустые
    устройства/сессии/получатели/платежи/метки), customer_id, opened_at и balance_after выведены.
    Commit проходит; поля, которых в песочнице нет (контрагент, тип платежа), — пустые, с предупреждением."""
    r = client.post("/v1/serving/sources/boc/datasets", json={"customer_id": "cust_boc_demo"}, headers=DATA)
    assert r.status_code == 201, r.text
    res = _commit(client, r.json()["upload_id"])
    assert res.status_code == 200, res.text
    assert res.json()["status"] == "COMMITTED"
    assert all(not e["errors"] for e in res.json()["entities"].values())
    assert _null_warnings(res.json()) >= SOURCE_GAPS
    _no_secrets(res.text)


def test_dataset_purpose_is_not_a_parameter(client: TestClient, boc_env: None, fake: FakeBoc) -> None:
    """Источник пишет только в контур работы: параметра purpose нет (лишнее поле тела — 422)."""
    for purpose in ("TRAINING", "SERVING"):
        r = client.post("/v1/serving/sources/boc/datasets", json={"purpose": purpose}, headers=DATA)
        assert r.status_code == 422, r.text
    assert client.post("/v1/sources/boc/datasets", json={}, headers=DATA).status_code == 404


def test_sandbox_accounts_without_iban_or_type(client: TestClient, boc_env: None) -> None:
    """Как в живой песочнице: счёт CARD без IBAN — допускается (account_type=CARD, iban пусто), не выдумывается."""
    client.app.state.boc_transport = SandboxLikeBoc()
    r = client.post("/v1/serving/sources/boc/datasets", json={}, headers=DATA)
    res = _commit(client, r.json()["upload_id"])
    assert res.status_code == 200, res.text
    assert ("accounts", "iban") in _null_warnings(res.json())
    assert res.json()["entities"]["accounts"]["rows"] == 2
