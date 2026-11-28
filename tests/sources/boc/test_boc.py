"""Адаптер BoC без сети: подставной транспорт с ответами по образцу docs/boc-*.md."""

from __future__ import annotations

import json
import logging
import urllib.parse
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping

import pyarrow.parquet as pq
import pytest

from ti.contracts import enums as E
from ti.contracts.entities import ENTITY_SPECS, arrow_type
from ti.sources import boc
from ti.sources.boc import (
    BocClient,
    BocConfigError,
    BocHTTPError,
    BocNetworkError,
    BocSettings,
    CustomerContext,
    PaymentOrder,
    Response,
)

SECRET = "sEcReT-value-42"
CLIENT_ID = "cid-test-123"
SUB = "Subid000001-1795801775748"
BASE = "https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/psd2"
IBAN_A = "CY11002003510000000012345671"
IBAN_C = "CY55002003510000000012345673"
FETCHED = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)

ACCOUNTS = [
    {"bankId": "12345678", "accountId": "351012345671", "accountAlias": "Andreas", "accountType": "CURRENT",
     "accountName": "Andreas Michael", "IBAN": IBAN_A, "currency": "EUR",
     "balances": [{"amount": 50000, "balanceType": "AVAILABLE"}, {"amount": 50000, "balanceType": "CURRENT"}]},
    {"bankId": "12345678", "accountId": "351092345672", "accountType": "CARD", "accountName": "Demetris Kosta",
     "IBAN": "CY22002003510000000092345672", "currency": "EUR"},
    {"bankId": "12345678", "accountId": "351012345673", "accountType": "SAVINGS", "accountName": "George Andreou",
     "IBAN": IBAN_C, "currency": "EUR"},
    {"bankId": "12345678", "accountId": "351012345674", "accountType": "30d Notice",
     "accountName": "Christos Savva", "currency": "EUR"},
    {"bankId": "12345678", "accountId": "351092345676", "accountType": "Fixed Deposit",
     "accountName": "Demetris Kosta", "currency": "EUR"},
]


def detail(account_id: str) -> dict[str, Any]:
    a = next(x for x in ACCOUNTS if x["accountId"] == account_id)
    return {**a, "balances": [{"amount": 50000, "balanceType": "AVAILABLE"}, {"amount": 50000, "balanceType": "CURRENT"}]}


def statement(account_id: str) -> dict[str, Any]:
    return {
        "account": {"bankId": "12345678", "accountId": account_id},
        "transaction": [
            {"id": "TX0001", "dcInd": "CREDIT", "transactionAmount": {"amount": 120.5, "currency": "EUR"},
             "description": "Salary Feb", "postingDate": "20/02/2020", "valueDate": "20/02/2020",
             "transactionType": "PAYMENT"},
            {"id": "TX0002", "dcInd": "DEBIT", "transactionAmount": {"amount": 1.23, "currency": "EUR"},
             "description": "Trust Issues test", "postingDate": "27/11/2026", "valueDate": "27/11/2026",
             "transactionType": "PAYMENT"},
        ],
    }


class FakeBank:
    """Подставной транспорт: маршрут (метод, путь) → функция ответа. Пишет все запросы."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.routes: dict[tuple[str, str], Callable[[dict[str, Any]], Response]] = {}
        self.token_calls = 0
        self.on("POST", "/oauth2/token", self._token)
        self.on("GET", "/v1/accounts", lambda r: self._ok(ACCOUNTS))
        for a in ACCOUNTS:
            aid = a["accountId"]
            self.on("GET", f"/v1/accounts/{aid}", lambda r, aid=aid: self._ok(detail(aid)))
            self.on("GET", f"/v1/accounts/{aid}/statement", lambda r, aid=aid: self._ok(statement(aid)))
        self.on("POST", "/sb/jwssignverifyapi/sign", lambda r: self._ok({"payload": "eyJwYXlsb2Fk", "signatures": [{"protected": "x", "signature": "y"}]}))
        self.on("POST", "/v1/payments/initiate", lambda r: Response(201, json.dumps({
            "payment": {"paymentId": "PmtId000001_1795801779999", "status": {"code": "PNDG"},
                        "charges": [{"name": "Transfer_charges", "value": 10}]},
            "authCodeNeeded": True}).encode()))
        self.on("POST", "/v1/payments/PmtId000001_1795801779999/execute", lambda r: self._ok(
            {"code": "CPLT", "description": "The transaction has been successfully completed", "refNumber": "REF123"}))
        self.on("GET", "/v1/payments/PmtId000001_1795801779999/status", lambda r: self._ok(
            {"code": "COMPLETED", "description": "", "refNumber": "REF123",
             "transactionAmount": {"amount": 1.23, "currency": "EUR"}}))
        self.on("POST", "/v1/payments/fundAvailability", lambda r: Response(200, b""))

    @staticmethod
    def _ok(data: Any) -> Response:
        return Response(200, json.dumps(data).encode())

    def _token(self, req: dict[str, Any]) -> Response:
        self.token_calls += 1
        form = dict(urllib.parse.parse_qsl(req["body"].decode()))
        if form.get("grant_type") == "authorization_code":
            assert form["redirect_uri"] == "http://localhost:8000/v1/boc/callback"
            return self._ok({"access_token": "USER-TOKEN-zzz", "expires_in": 3600})
        return self._ok({"access_token": f"APP-TOKEN-{self.token_calls}", "token_type": "Bearer", "expires_in": 3600})

    def on(self, method: str, path: str, fn: Callable[[dict[str, Any]], Response]) -> None:
        self.routes[(method, path)] = fn

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float) -> Response:
        parsed = urllib.parse.urlsplit(url)
        path = parsed.path.split("/sb/psd2", 1)[-1] if "/sb/psd2" in parsed.path else parsed.path.split("/df-boc-org-sb", 1)[-1]
        req = {"method": method, "path": path, "query": dict(urllib.parse.parse_qsl(parsed.query)),
               "headers": dict(headers), "body": body or b"", "timeout": timeout}
        self.calls.append(req)
        fn = self.routes.get((method, path))
        if fn is None:
            return Response(404, b'{"httpCode":"404","httpMessage":"Not Found","moreInformation":"No resources match requested URI"}')
        return fn(req)

    def last(self, path: str) -> dict[str, Any]:
        return [c for c in self.calls if c["path"] == path][-1]


@pytest.fixture
def bank() -> FakeBank:
    return FakeBank()


@pytest.fixture
def client(bank: FakeBank) -> BocClient:
    return BocClient(BocSettings(client_id=CLIENT_ID, client_secret=SECRET, base_url=BASE, timeout_s=5), bank)


# --- настройки ---------------------------------------------------------------


def test_settings_from_env() -> None:
    s = BocSettings.from_env({"BOC_CLIENT_ID": CLIENT_ID, "BOC_CLIENT_SECRET": SECRET, "BOC_BASE_URL": BASE + "/"})
    assert s.base_url == BASE
    assert s.sign_url == "https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/jwssignverifyapi/sign"
    assert SECRET not in repr(s) and CLIENT_ID not in repr(s)


def test_settings_missing_env_names_only() -> None:
    with pytest.raises(BocConfigError, match="BOC_CLIENT_SECRET"):
        BocSettings.from_env({"BOC_CLIENT_ID": CLIENT_ID})
    with pytest.raises(BocConfigError, match="BOC_TIMEOUT_S"):
        BocSettings.from_env({"BOC_CLIENT_ID": CLIENT_ID, "BOC_CLIENT_SECRET": SECRET, "BOC_TIMEOUT_S": "x"})


# --- клиент ------------------------------------------------------------------


def test_app_token_cached(client: BocClient, bank: FakeBank) -> None:
    assert client.app_token() == "APP-TOKEN-1"
    assert client.app_token() == "APP-TOKEN-1"
    assert bank.token_calls == 1
    form = dict(urllib.parse.parse_qsl(bank.last("/oauth2/token")["body"].decode()))
    assert form["grant_type"] == "client_credentials" and form["scope"] == "TPPOAuth2Security"


def test_accounts_use_app_token_and_subscription_header(client: BocClient, bank: FakeBank) -> None:
    accounts = client.list_accounts(SUB)
    assert len(accounts) == len(ACCOUNTS)
    call = bank.last("/v1/accounts")
    h = call["headers"]
    assert h["Authorization"] == "Bearer APP-TOKEN-1"
    assert h["subscriptionId"] == SUB
    assert h["tppid"] == "singpaymentdata" and h["app_name"] == "Trust Issues"
    assert h["journeyId"] and h["timeStamp"].isdigit()
    assert call["query"] == {"client_id": CLIENT_ID, "client_secret": SECRET}
    assert call["timeout"] == 5


def test_statement_dates_in_boc_format(client: BocClient, bank: FakeBank) -> None:
    from datetime import date

    client.get_statement(SUB, "351012345671", start=date(2015, 1, 1), end=date(2026, 11, 27), max_count=1000)
    q = bank.last("/v1/accounts/351012345671/statement")["query"]
    assert q["startDate"] == "01/01/2015" and q["endDate"] == "27/11/2026" and q["maxCount"] == "1000"


def test_http_error_is_readable_and_redacted(client: BocClient, bank: FakeBank, caplog: pytest.LogCaptureFixture) -> None:
    bank.on("GET", "/v1/accounts", lambda r: Response(400, json.dumps({
        "error": {"code": "033", "description": f"AccountID Doesnt Match this Subscription {IBAN_A} 351012345671 {SECRET}"}
    }).encode()))
    caplog.set_level(logging.DEBUG, logger="ti.sources.boc")
    with pytest.raises(BocHTTPError) as ei:
        client.list_accounts(SUB)
    err = ei.value
    assert err.status == 400 and err.code == "033" and err.route == "accounts.list"
    text = str(err)
    assert "AccountID Doesnt Match" in text
    for leaked in (IBAN_A, "351012345671", SECRET, CLIENT_ID, "client_secret"):
        assert leaked not in text
        assert leaked not in caplog.text
    assert "APP-TOKEN" not in caplog.text


def test_network_error_has_no_url(client: BocClient) -> None:
    def boom(*a: Any, **k: Any) -> Response:
        raise BocNetworkError("банк не ответил за 5 с")

    client._transport = boom  # type: ignore[assignment]
    with pytest.raises(BocNetworkError) as ei:
        client.app_token()
    assert "oauth2.app_token" in str(ei.value)
    assert SECRET not in str(ei.value) and "https://" not in str(ei.value)


def test_urllib_transport_timeout_maps_to_network_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from ti.sources.boc import client as mod

    def slow(*a: Any, **k: Any) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr(mod._OPENER, "open", slow)
    with pytest.raises(BocNetworkError, match="не ответил за 2 с"):
        mod.urllib_transport("GET", f"{BASE}/v1/accounts?client_secret={SECRET}", {}, None, 2)


def test_consent_url_redirect_not_encoded(client: BocClient) -> None:
    url = client.consent_url(payment_id="PmtId000001_1")
    assert "redirect_uri=http://localhost:8000/v1/boc/callback&" in url
    assert "paymentid=PmtId000001_1" in url and "scope=UserOAuth2Security" in url
    assert SECRET not in url
    with pytest.raises(ValueError):
        client.consent_url()


def test_check_funds(client: BocClient, bank: FakeBank) -> None:
    order = PaymentOrder("351012345671", "351012345673", Decimal("1.23"))
    assert boc.check_funds(client, SUB, order) is True
    body = json.loads(bank.last("/v1/payments/fundAvailability")["body"])
    assert body["transactionAmount"] == {"amount": 1.23, "currency": "EUR"}
    bank.on("POST", "/v1/payments/fundAvailability", lambda r: Response(400, b'{"error":{"code":"011","description":"Insufficient funds"}}'))
    assert boc.check_funds(client, SUB, order) is False
    bank.on("POST", "/v1/payments/fundAvailability", lambda r: Response(400, b'{"error":{"code":"033","description":"x"}}'))
    with pytest.raises(BocHTTPError):
        boc.check_funds(client, SUB, order)


# --- сценарий платежа ----------------------------------------------------------


def test_payment_flow(client: BocClient, bank: FakeBank) -> None:
    order = PaymentOrder("351012345671", "351012345673", Decimal("1.234"), details="Trust Issues test")
    customer = CustomerContext(device="laptop", ip="10.0.0.1", session_id="1232545908", login_timestamp=1795800000)

    init = boc.initiate(client, SUB, order, customer)
    assert init.payment_id == "PmtId000001_1795801779999"
    assert init.auth_code_needed is True
    assert "paymentid=PmtId000001_1795801779999" in init.consent_url

    sign = bank.last("/sb/jwssignverifyapi/sign")
    assert set(sign["headers"]) == {"Content-Type", "tppId"}
    signed_body = json.loads(sign["body"])
    assert signed_body["transactionAmount"] == {"amount": 1.23, "currency": "EUR"}
    assert signed_body["creditor"] == {"bankId": "BCYPCY2N", "accountId": "351012345673"}
    assert signed_body["debtor"] == {"bankId": "", "accountId": "351012345671"}

    ini = bank.last("/v1/payments/initiate")
    assert json.loads(ini["body"])["payload"] == "eyJwYXlsb2Fk"
    h = ini["headers"]
    assert h["Authorization"].startswith("Bearer APP-TOKEN") and h["subscriptionId"] == SUB
    assert (h["customerDevice"], h["customerIP"], h["customerSessionId"], h["loginTimeStamp"]) == (
        "laptop", "10.0.0.1", "1232545908", "1795800000")

    done = boc.execute(client, SUB, init.payment_id, code="AUTHCODE")
    assert done.code == "CPLT" and done.ref_number == "REF123"
    ex = bank.last("/v1/payments/PmtId000001_1795801779999/execute")
    assert ex["headers"]["Authorization"] == "Bearer USER-TOKEN-zzz"
    assert ex["headers"]["subscriptionId"] == SUB

    st = boc.status(client, SUB, init.payment_id)
    assert st.status == "COMPLETED"


def test_payment_order_rejects_zero() -> None:
    with pytest.raises(ValueError):
        PaymentOrder("a", "b", Decimal("0")).body()


# --- преобразование -------------------------------------------------------------


def test_to_upload_accounts(client: BocClient) -> None:
    tables = boc.fetch_upload(client, SUB, fetched_at=FETCHED, customer_ids={"351012345671": "C-ANDREAS"})
    rows = {r["account_id"]: r for r in tables.accounts.to_pylist()}
    assert set(rows) == {a["accountId"] for a in ACCOUNTS}
    a = rows["351012345671"]
    assert a["customer_id"] == "C-ANDREAS"
    assert a["iban"] == IBAN_A and a["account_type"] == "CURRENT" and a["currency"] == "EUR"
    assert a["balance"] == 50000.0
    # opened_at в песочнице нет: дата первой проводки счёта; event_time = opened_at
    assert a["opened_at"] == date(2020, 2, 20)
    assert a["event_time"] == datetime(2020, 2, 20, tzinfo=timezone.utc)
    assert a["known_at"] == FETCHED
    assert rows["351092345672"]["account_type"] == "CARD"  # карточный счёт (схема датасета 1.3)
    # без сопоставления — клиент подписки (хеш id подписки, сам id в данные не идёт)
    assert rows["351092345672"]["customer_id"] == boc.subscription_customer_id(SUB)
    assert SUB not in rows["351092345672"]["customer_id"]
    cust = {r["customer_id"]: r for r in tables.customers.to_pylist()}
    assert set(cust) == {"C-ANDREAS", boc.subscription_customer_id(SUB)}
    assert cust["C-ANDREAS"]["customer_since"] == date(2020, 2, 20)
    assert {e: t.num_rows for e, t in tables.empty.items()} == {
        "devices": 0, "sessions": 0, "payees": 0, "payments": 0, "labels": 0}
    assert rows["351012345673"]["account_type"] == "SAVINGS"
    assert rows["351012345674"]["account_type"] == "DEPOSIT"
    assert rows["351012345674"]["iban"] is None
    assert rows["351092345676"]["account_type"] == "DEPOSIT"
    assert set(r["account_type"] for r in rows.values()) - {None} <= {e.value for e in E.AccountType}


def test_to_upload_transactions_and_types(client: BocClient, tmp_path: Path) -> None:
    tables = boc.fetch_upload(client, SUB, fetched_at=FETCHED)
    txs = [t for t in tables.transactions.to_pylist() if t["account_id"] == "351012345671"]
    assert len(txs) == 2
    credit, debit = sorted(txs, key=lambda t: t["transaction_id"])
    assert credit["transaction_id"] == "boc:351012345671:TX0001"
    assert credit["direction"] == "CREDIT" and credit["amount"] == 120.5 and credit["amount_eur"] == 120.5
    assert credit["booking_datetime"] == datetime(2020, 2, 20, tzinfo=timezone.utc) == credit["event_time"]
    assert credit["remittance_info"] == "Salary Feb"
    for col in ("counterparty_iban", "counterparty_name", "payment_type"):
        assert credit[col] is None
    # balance_after обратным счётом от текущего остатка (50 000 после последней проводки)
    assert debit["balance_after"] == 50000.0
    assert credit["balance_after"] == pytest.approx(50001.23)
    assert debit["direction"] == "DEBIT" and debit["amount"] == 1.23
    assert all(t["known_at"] >= t["event_time"] for t in txs)
    ids = tables.transactions.column("transaction_id").to_pylist()
    assert len(ids) == len(set(ids))

    paths = boc.write_upload(tables, tmp_path)
    for entity, path in paths.items():
        table = pq.read_table(path)
        spec = ENTITY_SPECS[entity]
        assert set(table.column_names) <= set(spec.column_names)
        assert set(spec.required_columns) <= set(table.column_names)
        for f in table.schema:
            assert f.type == arrow_type(spec.column(f.name).type), f.name


def test_mapping_tolerates_missing_fields() -> None:
    tables = boc.to_upload(
        [{"accountId": "X1"}, {"accountType": "CURRENT"}],
        {"X1": {"transaction": [{"id": "1"}, {"dcInd": "DEBIT"}]}},
        fetched_at=FETCHED,
    )
    assert tables.accounts.num_rows == 1
    # неполные проводки не дополняются выдуманными значениями: пропущены и посчитаны
    assert tables.transactions.num_rows == 0
    assert tables.skipped == {"no_booking_date": 1, "no_id": 1}


def test_module_imports_only_contracts_and_itself() -> None:
    import ast

    root = Path(boc.__file__).parent
    for p in root.glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                if n == "ti" or n.startswith("ti."):
                    assert n.startswith(("ti.contracts", "ti.sources.boc")), f"{p.name}: {n}"
