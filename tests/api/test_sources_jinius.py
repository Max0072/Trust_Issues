"""Маршруты источника Jinius и команды `ti sources ...`: подставной транспорт адаптера, без сети."""

from __future__ import annotations

import json
import logging
import urllib.parse
from typing import Any, Mapping

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ti.cli import app as cli_app
from ti.contracts import PaymentAction, paths
from ti.sources import jinius

from .conftest import DATA

SECRET = "very-secret-jinius-value"
GOOD_IBAN = "CY17002001280000001200527600"
OTHER_IBAN = "CY21002001950000357001234567"
BAD_IBAN = "CY17002001280000001200527601"
ENV = {"JINIUS_CLIENT_ID": "jinius-cid", "JINIUS_CLIENT_SECRET": SECRET, "JINIUS_BASE_URL": "https://jinius.test"}


def line(ref: str, iban: str = GOOD_IBAN, amount: float = 100.0, tin: str = "CY10000000A") -> dict[str, Any]:
    return {
        "paymentDetails": {
            "debtorDetails": {"accountNumber": "ACC-1"},
            "creditorDetails": {"iban": iban, "creditorName": "Acme Ltd"},
            "amount": amount, "currency": "EUR", "paymentReference": ref,
        },
        "supplier": {"taxIdentificationNumber": tin, "vatNumber": "CY10000000X", "companyName": "Acme Ltd"},
        "invoices": [{"supplierInvoiceNumber": f"INV-{ref}", "amount": amount, "currency": "EUR"}],
    }


def remittance(*lines: dict[str, Any], advice: str = "RA-1", total: float | None = None) -> dict[str, Any]:
    amount = sum(x["paymentDetails"]["amount"] for x in lines)
    return {"groupHeader": {"remittanceAdviceId": advice, "numberOfPayments": len(lines),
                            "totalAmount": amount if total is None else total},
            "payments": list(lines)}


class FakeJinius:
    def __init__(self, history: list[dict[str, Any]] | None = None) -> None:
        self.history = history or []
        self.submitted: list[bytes] = []
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> jinius.HttpResponse:
        path = urllib.parse.urlsplit(url).path
        self.calls.append((method, path))

        def ok(data: Any, status: int = 200) -> jinius.HttpResponse:
            return jinius.HttpResponse(status, json.dumps(data).encode())

        if path.endswith("/oauth/token"):
            return ok({"access_token": "jinius-token-xyz", "expires_in": 300})
        if path.endswith("/remittances/sent/payments"):
            return ok(self.history)
        if method == "POST" and path.endswith("/v3/remittances"):
            self.submitted.append(body or b"")
            return ok({"processingStatusId": "PROC-1"}, 202)
        return ok({"Detail": "unexpected"}, 404)


@pytest.fixture
def jinius_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def no_jinius_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ENV:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def allow(ready_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Решение ядра — ALLOW (детерминированно, вне зависимости от режима); запросы — в список.
    Проверка платежей требует выпущенных моделей — сервис поднят с моделями образца."""
    engine = ready_client.app.state.service.engine
    orig = engine.decide
    seen: list[Any] = []

    def decide(req):
        seen.append(req)
        return orig(req).model_copy(update={"decision": PaymentAction.ALLOW,
                                            "applied_action": PaymentAction.ALLOW})

    monkeypatch.setattr(engine, "decide", decide)
    return seen


def _no_secrets(text: str) -> None:
    for s in (SECRET, "jinius-token-xyz", GOOD_IBAN, OTHER_IBAN, BAD_IBAN):
        assert s not in text


PAID_TO_OTHER_IBAN = {
    "paymentReference": "OLD-1", "toAccountIban": OTHER_IBAN, "toBeneficiaryName": "Acme Ltd",
    "supplierName": "Acme Ltd", "supplierTaxIdentificationNumber": "CY10000000A", "amount": 90,
    "currency": "EUR", "status": "Paid", "createdOn": "2026-01-10T10:00:00Z", "paidOn": "2026-01-11T10:00:00Z",
}


def test_screen_without_history_needs_no_env(ready_client: TestClient, no_jinius_env: None, allow: list[Any]) -> None:
    body = {"customer_id": "C1", "use_history": False, "file": remittance(line("R-1"), line("R-2"))}
    r = ready_client.post("/v1/serving/sources/jinius/remittances/screen", json=body, headers=DATA)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["verdict"] == "SEND_ALL" and out["sendable_lines"] == [0, 1]
    assert [x["payment_id"] for x in out["lines"]] == ["jinius:R-1", "jinius:R-2"]
    _no_secrets(r.text)
    # служебные значения канала: не устройство клиента
    assert {q.device_id for q in allow} == {"channel:jinius-batch"}
    assert all(q.session.session_id == "jinius:RA-1" and q.session.payee_added_in_session is False for q in allow)


def test_screen_with_history_needs_env(client: TestClient, no_jinius_env: None) -> None:
    body = {"customer_id": "C1", "file": remittance(line("R-1"))}
    r = client.post("/v1/serving/sources/jinius/remittances/screen", json=body, headers=DATA)
    assert r.status_code == 503 and "JINIUS_CLIENT_ID" in r.json()["message"]
    r = client.post("/v1/serving/sources/jinius/datasets", json={"customer_id": "C1", "debtor_account_id": "A1"},
                    headers=DATA)
    assert r.status_code == 503


def test_screen_lines_and_validation(ready_client: TestClient, no_jinius_env: None, allow: list[Any]) -> None:
    body = {"customer_id": "C1", "use_history": False, "lines": [line("L-1"), line("L-2", iban=BAD_IBAN)]}
    r = ready_client.post("/v1/serving/sources/jinius/remittances/screen", json=body, headers=DATA)
    assert r.status_code == 200, r.text
    assert r.json()["verdict"] == "SEND_WITHOUT_STOPPED" and r.json()["stopped_lines"] == [1]
    _no_secrets(r.text)
    both = {"customer_id": "C1", "lines": [line("L-1")], "file": remittance(line("L-1"))}
    assert ready_client.post("/v1/serving/sources/jinius/remittances/screen", json=both, headers=DATA).status_code == 422
    broken = {"customer_id": "C1", "use_history": False, "lines": [{"paymentDetails": {"amount": 1}}]}
    r = ready_client.post("/v1/serving/sources/jinius/remittances/screen", json=broken, headers=DATA)
    assert r.status_code == 422
    assert ready_client.post("/v1/serving/sources/jinius/remittances/screen", json=body).status_code == 401


def test_screen_with_history_stops_iban_change_and_sends_nothing(
    ready_client: TestClient, jinius_env: None, allow: list[Any], caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    fake = FakeJinius(history=[PAID_TO_OTHER_IBAN])
    ready_client.app.state.jinius_transport = fake
    # P-1 — известному поставщику на новый IBAN (блокирующая проверка), P-2 — новый поставщик
    file = remittance(line("P-1"), line("P-2", iban=OTHER_IBAN, tin="CY20000000B"))
    file["payments"][1]["supplier"].update(vatNumber="CY20000000Y", companyName="Beta Ltd")
    file["payments"][1]["paymentDetails"]["creditorDetails"]["creditorName"] = "Beta Ltd"
    r = ready_client.post("/v1/serving/sources/jinius/remittances/screen", json={"customer_id": "C1", "file": file}, headers=DATA)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["verdict"] == "SEND_WITHOUT_STOPPED" and out["stopped_lines"] == [0]
    assert "SUPPLIER_IBAN_CHANGED" in [c["code"] for c in out["lines"][0]["checks"]]
    assert fake.submitted == []
    assert not any(m == "POST" and p.endswith("/v3/remittances") for m, p in fake.calls)
    _no_secrets(r.text)
    _no_secrets(caplog.text)


def test_core_does_not_send_remittances(client: TestClient, jinius_env: None) -> None:
    """Ядро только решает: отправку файла в Jinius делает приложение банка."""
    fake = FakeJinius()
    client.app.state.jinius_transport = fake
    body = {"customer_id": "C1", "file": remittance(line("S-1"))}
    assert client.post("/v1/serving/sources/jinius/remittances", json=body, headers=DATA).status_code in (404, 405)
    paths_ = {getattr(r, "path", "") for r in client.app.routes}
    assert "/v1/serving/sources/jinius/remittances" not in paths_
    assert fake.submitted == []


def test_dataset_export_creates_upload(client: TestClient, jinius_env: None, settings) -> None:
    client.app.state.jinius_transport = FakeJinius(history=[PAID_TO_OTHER_IBAN])
    body = {"customer_id": "C1", "debtor_account_id": "A1", "own_ibans": [GOOD_IBAN]}
    r = client.post("/v1/serving/sources/jinius/datasets", json=body, headers=DATA)
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["rows"] == {"payees": 1, "payments": 1} and out["status"] == "OPEN"
    d = paths.upload_dir(out["upload_id"], settings.data_root)
    assert (d / "payees.parquet").is_file() and (d / "payments.parquet").is_file()
    assert out["purpose"] == "SERVING"  # история поставщиков для решений, меток нет
    assert client.get(f"/v1/serving/datasets/{out['upload_id']}", headers=DATA).json()["purpose"] == "SERVING"
    assert out["next"] == f"POST /v1/serving/datasets/{out['upload_id']}/commit"
    _no_secrets(r.text)
    r = client.post("/v1/serving/sources/jinius/datasets", json={**body, "purpose": "TRAINING"}, headers=DATA)
    assert r.status_code == 422, r.text  # источник пишет только в контур работы: purpose не параметр


def test_cli_sources_commands_registered() -> None:
    plain = {"NO_COLOR": "1", "TERM": "dumb", "FORCE_COLOR": None}
    runner = CliRunner(env=plain)
    out = runner.invoke(cli_app, ["sources", "--help"]).output
    assert "boc" in out and "jinius" in out
    assert "export" in runner.invoke(cli_app, ["sources", "boc", "--help"]).output
    jout = runner.invoke(cli_app, ["sources", "jinius", "--help"]).output
    assert "screen" in jout and "export" in jout


def test_cli_boc_export_without_env_fails_cleanly(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for k in ("BOC_CLIENT_ID", "BOC_CLIENT_SECRET", "BOC_SUBSCRIPTION_ID"):
        monkeypatch.delenv(k, raising=False)
    res = CliRunner().invoke(cli_app, ["sources", "boc", "export", str(tmp_path / "out")])
    assert res.exit_code == 1
    assert "BOC_CLIENT_ID" in res.output
