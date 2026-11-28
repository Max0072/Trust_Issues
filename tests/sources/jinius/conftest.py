"""Общие подставки для тестов адаптера Jinius: фальшивый транспорт, функция решения, файлы."""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

import pytest

from ti.contracts import Action, Decision, DecisionMode, PaymentAction, PaymentRequest, Reason, ReasonCode, SessionInfo
from ti.sources.jinius import HttpResponse, JiniusClient, JiniusSettings, ScreenContext


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "jinius_live: настоящий Jinius (сеть); запуск только с TI_JINIUS_LIVE=1")


def make_iban(country: str, bban: str) -> str:
    """IBAN с верной контрольной суммой."""
    digits = "".join(str(int(c, 36)) for c in bban + country + "00")
    return f"{country}{98 - int(digits) % 97:02d}{bban}"


IBAN_OLD = make_iban("CY", "002001280000001200527600")
IBAN_NEW = make_iban("CY", "005000000000009876543210")
IBAN_OTHER = make_iban("CY", "002001950000357001234999")

SECRET = "s3cr3t-very-long-client-secret-value"
TOKEN = "eyJhbGciOi.TOKEN-VALUE.sig"


@dataclass
class FakeTransport:
    """Маршруты: (method, path) → ответ или функция(request) → ответ. Пишет все запросы."""

    routes: dict[tuple[str, str], Any] = field(default_factory=dict)
    calls: list[dict[str, Any]] = field(default_factory=list)
    token_calls: int = 0

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> HttpResponse:
        u = urllib.parse.urlsplit(url)
        call = {"method": method, "path": u.path, "query": dict(urllib.parse.parse_qsl(u.query)),
                "headers": dict(headers), "body": body}
        self.calls.append(call)
        if u.path == "/oauth/token":
            self.token_calls += 1
            route = self.routes.get(("POST", "/oauth/token"))
            if route is None:
                return HttpResponse(200, json.dumps({"access_token": f"{TOKEN}{self.token_calls}",
                                                     "expires_in": 300}).encode())
        else:
            route = self.routes.get((method, u.path))
        if route is None:
            return HttpResponse(404, b'{"StatusCode":404,"Detail":"no route"}')
        if callable(route):
            route = route(call)
        status, payload = route
        return HttpResponse(status, payload if isinstance(payload, bytes) else json.dumps(payload).encode())


@pytest.fixture
def transport() -> FakeTransport:
    return FakeTransport()


@pytest.fixture
def client(transport: FakeTransport) -> JiniusClient:
    settings = JiniusSettings(base_url="https://jinius.test", client_id="cid", client_secret=SECRET)
    return JiniusClient(settings, transport)


@dataclass
class FakeDecide:
    """Функция решения ядра: по умолчанию ALLOW, ``actions`` — reference → решение."""

    actions: dict[str, PaymentAction] = field(default_factory=dict)
    fail: set[str] = field(default_factory=set)
    requests: list[PaymentRequest] = field(default_factory=list)

    def __call__(self, req: PaymentRequest) -> Decision:
        self.requests.append(req)
        ref = getattr(req, "payment_reference", "")
        if ref in self.fail:
            raise ConnectionError("core down")
        action = self.actions.get(ref, PaymentAction.ALLOW)
        reasons = [] if action == PaymentAction.ALLOW else [
            Reason(code=ReasonCode.NEW_PAYEE, weight=0.4, text="Новый получатель")]
        return Decision(decision_id=f"d-{req.payment_id}", payment_id=req.payment_id, decision=action,
                        risk_score=0.1 if action == PaymentAction.ALLOW else 0.8, reasons=reasons,
                        action=Action(type=action), model_version="fraud-0001+scam_type-0001+mule-0001@dc-0001",
                        mode=req.mode or DecisionMode.LIVE)


@pytest.fixture
def decide() -> FakeDecide:
    return FakeDecide()


NOW = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def context() -> ScreenContext:
    return ScreenContext(
        customer_id="C-SME-1", device_id="dev-1",
        session=SessionInfo(session_id="s-1", login_at=NOW, payee_added_in_session=False),
        debtor_account_ids={"351012345671": "A-SME-1"}, requested_at=NOW,
    )


def line(ref: str, iban: str, amount: float = 415.0, *, name: str = "Supplier Ltd",
         creditor_name: str | None = None, tin: str | None = "11207060A", vat: str | None = "23807060A",
         reg: str | None = "A807061", invoices: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "paymentDetails": {
            "debtorDetails": {"accountNumber": "351012345671"},
            "creditorDetails": {"iban": iban, "creditorName": creditor_name or name},
            "amount": amount, "currency": "EUR", "paymentReference": ref,
        },
        "supplier": {"taxIdentificationNumber": tin, "vatNumber": vat, "companyRegistrationNumber": reg,
                     "companyName": name, "email": "ap@supplier.test"},
        "invoices": invoices if invoices is not None else [
            {"buyerReferenceNumber": "B1", "supplierInvoiceNumber": f"INV-{ref}", "amount": amount,
             "currency": "EUR", "discount": 0, "issueDate": "2026-11-20"}],
    }


def remittance(lines: list[dict[str, Any]], **header: Any) -> dict[str, Any]:
    h = {"remittanceAdviceId": "TI-TEST-1", "creationDateTime": "2026-11-28T09:00:00Z",
         "executionDate": "2026-11-30", "numberOfPayments": len(lines),
         "totalAmount": sum(x["paymentDetails"]["amount"] for x in lines)}
    h.update(header)
    return {"groupHeader": h, "payments": lines}


def sent(ref: str, iban: str, amount: float = 400.0, status: str = "Paid", *, name: str = "Supplier Ltd",
         tin: str = "11207060A", vat: str = "23807060A", reg: str = "A807061",
         paid_on: str | None = "2026-10-05T10:00:00Z", created: str = "2026-10-05T09:00:00Z") -> dict[str, Any]:
    return {
        "paymentReference": ref, "toAccountIban": iban, "toBeneficiaryName": name,
        "supplierTaxIdentificationNumber": tin, "supplierVatNumber": vat,
        "supplierCompanyRegistrationNumber": reg, "supplierName": name,
        "fromAccountId": "351012345671", "amount": amount, "currency": "EUR", "status": status,
        "createdOn": created, "paidOn": paid_on if status == "Paid" else None, "batchNo": "TI-OLD",
    }


@pytest.fixture
def J() -> Any:
    """Помощники одним объектом (импорт из conftest при --import-mode=importlib ненадёжен)."""
    from types import SimpleNamespace

    return SimpleNamespace(line=line, remittance=remittance, sent=sent, make_iban=make_iban,
                           IBAN_OLD=IBAN_OLD, IBAN_NEW=IBAN_NEW, IBAN_OTHER=IBAN_OTHER,
                           SECRET=SECRET, TOKEN=TOKEN, NOW=NOW)
