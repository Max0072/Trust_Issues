"""Fail-open: ядро не дало решения → платёж пропускается без проверки (GUARD_FAIL_MODE=open).

Что пропускается: ядро недоступно (сеть, 5xx), 503 not_ready, таймаут. Что нет: 4xx ядра (ошибка
запроса или ключа), режим closed, уже остановленные платежи (их правила и сроки не ослабляются).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings, Runtime, create_app
from guard.contracts import CoreRejected, CoreUnavailable, FailMode, PaymentAction as PA, PaymentRequest
from guard.core_client import HttpCoreClient
from guard.storage import FileStore
from helpers import BANK, BANK_KEY, IBAN, OP, OP_KEY, FakeClock, FakeCore, request_body


def _app(store: FileStore, core: FakeCore, clock: FakeClock, mode: FailMode) -> TestClient:
    settings = GuardSettings(data_dir=store.root, bank_key=BANK_KEY, operator_key=OP_KEY, fail_mode=mode)
    return TestClient(create_app(Runtime(settings=settings, store=store, core=core, clock=clock)))


@pytest.fixture
def closed(store: FileStore, core: FakeCore, clock: FakeClock) -> Iterator[TestClient]:
    with _app(store, core, clock, FailMode.CLOSED) as c:
        yield c


# --- 1. пропуск без проверки -----------------------------------------------------------------


@pytest.mark.parametrize("reason", ["core_unavailable", "core_not_ready", "core_timeout"])
def test_core_failure_passes_unscreened(client: TestClient, core: FakeCore, store: FileStore,
                                        reason: str) -> None:
    core.available, core.down_reason = False, reason
    r = client.post("/v1/payments", json=request_body(), headers=BANK)
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["status"] == "PASSED_UNSCREENED" and v["passes"] is True and v["unscreened_reason"] == reason
    assert v["decision"] is None and v["decision_id"] is None and v["applied_action"] is None
    assert v["show"]["warning"] is False and v["case_ids"] == []
    # запись guard: кто, сколько, кому — без открытого IBAN; кейса нет; журнал guard
    u = store.get_unscreened("pay_1")
    assert u is not None and (u.customer_id, u.debtor_account_id, u.amount, u.creditor_name) == \
        ("cust_maria", "acc_maria_cur", 48000.0, "Student Mule")
    assert store.get_payment("pay_1") is None
    assert client.get("/v1/cases", headers=OP).json()["total"] == 0
    log = client.get("/v1/operator-log", headers=OP).json()["items"]
    assert [(e["action"], e["operator"], e["payment_id"]) for e in log] == [("unscreened", "guard", "pay_1")]
    assert reason in log[0]["comment"]
    blob = "".join(p.read_text() for p in store.root.rglob("*") if p.is_file())
    assert IBAN not in blob


def test_unscreened_repeat_and_reads(client: TestClient, core: FakeCore) -> None:
    core.available = False
    a = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    core.available = True  # ядро вернулось: уже пропущенный платёж не перерешается
    b = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert b["status"] == "PASSED_UNSCREENED" and b["passes"] is True
    assert not any(c[0] == "decide" for c in core.calls)
    assert client.get("/v1/payments/pay_1", headers=BANK).json()["status"] == "PASSED_UNSCREENED"
    assert a["payment_id"] == b["payment_id"]
    other = request_body(amount=10.0)
    assert client.post("/v1/payments", json=other, headers=BANK).status_code == 409
    for op in ("confirm", "cancel", "review-request"):
        assert client.post(f"/v1/payments/pay_1/{op}", headers=BANK).status_code == 409


def test_core_4xx_is_not_passed(client: TestClient, core: FakeCore, store: FileStore,
                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Ошибка запроса банка или ключа (4xx ядра) — ошибка настройки: ответ ошибкой, без пропуска."""
    for status in (400, 401, 403, 422):
        def rejected(req: PaymentRequest, status: int = status) -> None:
            raise CoreRejected(f"ядро отклонило POST /v1/decisions: HTTP {status}", status)
        monkeypatch.setattr(core, "decide", rejected)
        r = client.post("/v1/payments", json=request_body(f"pay_{status}"), headers=BANK)
        assert r.status_code == 422 and r.json()["error"] == "core_rejected", r.text
        assert "passes" not in r.json() and store.get_unscreened(f"pay_{status}") is None
    assert client.get("/healthz").json()["unscreened_since_start"] == 0


# --- 2. GUARD_FAIL_MODE ------------------------------------------------------------------------


def test_closed_mode_keeps_503(closed: TestClient, core: FakeCore, store: FileStore) -> None:
    core.available = False
    r = closed.post("/v1/payments", json=request_body(), headers=BANK)
    assert r.status_code == 503 and r.json()["error"] == "core_unavailable" and "passes" not in r.json()
    assert store.get_unscreened("pay_1") is None
    assert closed.get("/v1/payments/pay_1", headers=BANK).status_code == 404
    assert closed.get("/healthz").json()["fail_mode"] == "closed"


def test_fail_mode_and_timeout_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARD_FAIL_MODE", raising=False)
    monkeypatch.delenv("GUARD_CORE_TIMEOUT_S", raising=False)
    s = GuardSettings.from_env()
    assert s.fail_mode == FailMode.OPEN and 0 < s.core_timeout_s <= 3
    monkeypatch.setenv("GUARD_FAIL_MODE", "Closed")
    assert GuardSettings.from_env().fail_mode == FailMode.CLOSED
    monkeypatch.setenv("GUARD_FAIL_MODE", "maybe")
    with pytest.raises(RuntimeError, match="GUARD_FAIL_MODE"):
        GuardSettings.from_env()


def test_http_client_reasons() -> None:
    def client(handler) -> HttpCoreClient:
        return HttpCoreClient("http://core", "k", client=httpx.Client(base_url="http://core",
                                                                     transport=httpx.MockTransport(handler)))
    req = PaymentRequest.model_validate(request_body())

    def timeout(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=r)

    def refused(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    cases = [
        (lambda r: httpx.Response(503, json={"error": "not_ready", "message": "нет CHAMPION"}), "core_not_ready"),
        (lambda r: httpx.Response(503, text="busy"), "core_unavailable"),
        (lambda r: httpx.Response(500, json={}), "core_unavailable"),
        (timeout, "core_timeout"),
        (refused, "core_unavailable"),
    ]
    for handler, reason in cases:
        with pytest.raises(CoreUnavailable) as e:
            client(handler).decide(req)
        assert e.value.reason == reason


# --- 3. остановленные платежи не ослабляются ---------------------------------------------------


@pytest.mark.parametrize("action", [PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD])
def test_stopped_payment_stays_stopped_when_core_down(client: TestClient, core: FakeCore, clock: FakeClock,
                                                      store: FileStore, action: PA) -> None:
    core.actions["pay_1"] = action
    v0 = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v0["passes"] is False
    core.available = False

    # повтор того же платежа — сохранённое состояние, не пропуск
    again = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert again["status"] == v0["status"] and again["passes"] is False
    if action == PA.CHALLENGE:
        answers = {"answers": [{"question_id": "called_by", "value": "nobody", "answered_at": "2026-11-27T14:06:00Z"}]}
        r = client.post("/v1/payments/pay_1/answers", json=answers, headers=BANK)
        assert r.status_code == 503 and r.json()["error"] == "core_unavailable"
    r = client.post("/v1/payments/pay_1/confirm", headers=BANK)
    assert r.status_code == 409
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["status"] == v0["status"] and v["passes"] is False and v["show"]["expires_at"] == v0["show"]["expires_at"]
    assert store.get_unscreened("pay_1") is None
    assert client.get("/healthz").json()["unscreened_since_start"] == 0

    # сроки действуют как раньше: CHALLENGE без ответа истекает, пауза кончается по своему сроку
    if action == PA.CHALLENGE:
        clock.advance(minutes=31)
        assert client.get("/v1/payments/pay_1", headers=BANK).json()["status"] == "EXPIRED"
    elif action == PA.COOLING_OFF:
        clock.advance(hours=23)
        assert client.post("/v1/payments/pay_1/confirm", headers=BANK).status_code == 409
        clock.advance(hours=2)
        v = client.post("/v1/payments/pay_1/confirm", headers=BANK).json()
        assert v["status"] == "CONFIRMED" and v["passes"] is True
        assert v["outcome_reported"] is False and v["undelivered"][0]["what"] == "outcome"
    else:
        clock.advance(days=30)
        assert client.get("/v1/payments/pay_1", headers=BANK).json()["status"] == "HOLD"


# --- 4. исход пропущенного платежа ---------------------------------------------------------------


def test_outcome_undelivered_then_delivered(client: TestClient, core: FakeCore) -> None:
    core.available = False
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["outcome_reported"] is False and v["undelivered"][0]["what"] == "outcome"
    item = client.get("/v1/payments/unscreened", headers=OP).json()["items"][0]
    assert item["undelivered"] is True
    core.available = True
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is True and v["undelivered"] == []
    assert [(p, o) for p, o, _ in core.outcomes] == [("pay_1", "EXECUTED")]
    client.get("/v1/payments/pay_1", headers=BANK)
    assert len(core.outcomes) == 1


def test_outcome_retried_by_expire_due(client: TestClient, core: FakeCore) -> None:
    core.available = False
    client.post("/v1/payments", json=request_body(), headers=BANK)
    assert client.post("/v1/payments/expire-due", headers=OP).json()["pending"] == ["pay_1"]
    core.available = True
    out = client.post("/v1/payments/expire-due", headers=OP).json()
    assert out["reported"] == ["pay_1"] and core.outcomes[0][:2] == ("pay_1", "EXECUTED")
    assert client.post("/v1/payments/expire-due", headers=OP).json()["reported"] == []


def test_outcome_not_tried_right_after_timeout(client: TestClient, core: FakeCore) -> None:
    """После таймаута банк уже ждал: исход не шлётся в том же запросе, отметка undelivered."""
    core.available, core.down_reason = False, "core_timeout"
    client.post("/v1/payments", json=request_body(), headers=BANK)
    assert not any(c[0] == "outcome" for c in core.calls)


def test_outcome_rejected_by_core(client: TestClient, core: FakeCore) -> None:
    core.available = False
    client.post("/v1/payments", json=request_body(), headers=BANK)
    core.available, core.outcome_rejects = True, True
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is False and v["outcome_error"] and v["undelivered"] == []
    log = client.get("/v1/operator-log", headers=OP).json()["items"]
    assert [e["action"] for e in log] == ["unscreened", "core_rejected"]
    client.get("/v1/payments/pay_1", headers=BANK)
    assert sum(1 for c in core.calls if c[0] == "outcome") == 1  # без повтора


# --- 5. видимость для оператора ------------------------------------------------------------------


def test_operator_list_counter_and_healthz(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    h = client.get("/healthz").json()
    assert h["core_link"]["state"] == "unknown" and h["unscreened_since_start"] == 0
    client.post("/v1/payments", json=request_body("pay_ok"), headers=BANK)
    assert client.get("/healthz").json()["core_link"]["state"] == "ok"
    core.available = False
    for i in range(3):
        clock.advance(minutes=1)
        client.post("/v1/payments", json=request_body(f"pay_{i}"), headers=BANK)
    h = client.get("/healthz").json()
    assert h["core_link"]["state"] == "core_unavailable" and h["unscreened_since_start"] == 3
    assert h["core_link"]["since"].startswith("2026-11-27T14:06")

    assert client.get("/v1/payments/unscreened", headers=BANK).status_code == 401
    page = client.get("/v1/payments/unscreened?limit=2", headers=OP).json()
    assert (page["total"], page["since_start"], page["undelivered"]) == (3, 3, 3)
    assert [i["payment_id"] for i in page["items"]] == ["pay_2", "pay_1"]  # новые первыми
    item = page["items"][0]
    assert item["unscreened_reason"] == "core_unavailable" and item["creditor_name"] == "Student Mule"
    assert IBAN not in str(page)
    assert client.get("/v1/cases", headers=OP).json()["total"] == 0

    core.available = True
    client.post("/v1/payments", json=request_body("pay_back"), headers=BANK)
    assert client.get("/healthz").json()["core_link"]["state"] == "ok"


def test_counter_since_start_is_per_process(store: FileStore, core: FakeCore, clock: FakeClock) -> None:
    core.available = False
    with _app(store, core, clock, FailMode.OPEN) as c:
        c.post("/v1/payments", json=request_body(), headers=BANK)
    with _app(store, core, clock, FailMode.OPEN) as c:
        assert c.get("/healthz").json()["unscreened_since_start"] == 0
        page = c.get("/v1/payments/unscreened", headers=OP).json()
        assert page["total"] == 1 and page["since_start"] == 0


def test_reserved_payment_ids(client: TestClient) -> None:
    for pid in ("unscreened", "expire-due"):
        r = client.post("/v1/payments", json=request_body(pid), headers=BANK)
        assert r.status_code == 400, r.text


def test_storage_unscreened(tmp_path: Path) -> None:
    from guard.contracts import UnscreenedPayment
    from helpers import T0

    s = FileStore(tmp_path)
    u = UnscreenedPayment(payment_id="p1", customer_id="c", debtor_account_id="a", amount=1.0, currency="EUR",
                          requested_at=T0, passed_at=T0, unscreened_reason="core_timeout")
    s.put_unscreened(u)
    assert s.get_unscreened("p1") == u and s.undelivered_unscreened() == [u]
    s.put_unscreened(u.model_copy(update={"outcome_reported": True}))
    assert s.undelivered_unscreened() == [] and s.list_unscreened(0, 10).total == 1
