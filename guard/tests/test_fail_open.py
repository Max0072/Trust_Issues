"""Fail-open: the core gave no decision → the payment passes unscreened (GUARD_FAIL_MODE=open).

What passes: core unavailable (network, 5xx), 503 not_ready, timeout. What does not: core 4xx (bad request
or key), closed mode, payments already stopped (their rules and deadlines are not loosened).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings, Runtime, create_app
from guard.api.app import NOT_SENT_NEVER_SAW, NOT_SENT_NO_DECISION, PROBE_TTL_S
from guard.contracts import CoreRejected, CoreUnavailable, FailMode, PaymentAction as PA, PaymentRequest
from guard.core_client import HttpCoreClient
from guard.storage import FileStore
from helpers import BANK, BANK_KEY, IBAN, OP, OP_KEY, FakeClock, FakeCore, make_decision, request_body


def _app(store: FileStore, core: FakeCore, clock: FakeClock, mode: FailMode, probe: bool = False) -> TestClient:
    settings = GuardSettings(data_dir=store.root, bank_key=BANK_KEY, operator_key=OP_KEY, fail_mode=mode)
    return TestClient(create_app(Runtime(settings=settings, store=store, core=core, clock=clock,
                                         probe=core.probe_ready if probe else None)))


@pytest.fixture
def closed(store: FileStore, core: FakeCore, clock: FakeClock) -> Iterator[TestClient]:
    with _app(store, core, clock, FailMode.CLOSED) as c:
        yield c


# --- 1. passing unscreened -----------------------------------------------------------------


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
    # guard record: who, how much, to whom — no plain IBAN; no case; guard log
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
    core.available = True  # the core is back: an already passed payment is not re-decided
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
    """A bad bank request or key (core 4xx) is a configuration error: answered with an error, not passed."""
    for status in (400, 401, 403, 422):
        def rejected(req: PaymentRequest, status: int = status) -> None:
            raise CoreRejected(f"core rejected POST /v1/serving/decisions: HTTP {status}", status)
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
    # 5 s by default: enough for the core to decide, while the bank waits for guard longer
    assert s.fail_mode == FailMode.OPEN and s.core_timeout_s == 5.0 and s.core_timeout_s < 10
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
        (lambda r: httpx.Response(503, json={"error": "not_ready", "message": "no CHAMPION"}), "core_not_ready"),
        (lambda r: httpx.Response(503, text="busy"), "core_unavailable"),
        (lambda r: httpx.Response(500, json={}), "core_unavailable"),
        (timeout, "core_timeout"),
        (refused, "core_unavailable"),
    ]
    for handler, reason in cases:
        with pytest.raises(CoreUnavailable) as e:
            client(handler).decide(req)
        assert e.value.reason == reason


# --- 3. stopped payments are not loosened ---------------------------------------------------


@pytest.mark.parametrize("action", [PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD])
def test_stopped_payment_stays_stopped_when_core_down(client: TestClient, core: FakeCore, clock: FakeClock,
                                                      store: FileStore, action: PA) -> None:
    core.actions["pay_1"] = action
    v0 = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v0["passes"] is False
    core.available = False

    # a repeat of the same payment — the stored state, not a pass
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

    # deadlines apply as before: an unanswered CHALLENGE expires, the pause ends on its own schedule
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


# --- 4. outcome of an unscreened payment ---------------------------------------------------------------


@pytest.mark.parametrize("reason", ["core_unavailable", "core_not_ready"])
def test_outcome_not_sent_when_core_never_saw_payment(client: TestClient, core: FakeCore, reason: str) -> None:
    """The core never saw the payment: the outcome is sent neither now nor later; not an error and not "undelivered"."""
    core.available, core.down_reason = False, reason
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["outcome_not_sent"] == NOT_SENT_NEVER_SAW and v["undelivered"] == [] and v["outcome_error"] is None
    core.available = True
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is False and v["outcome_not_sent"] == NOT_SENT_NEVER_SAW and v["undelivered"] == []
    out = client.post("/v1/payments/expire-due", headers=OP).json()
    assert out["pending"] == [] and out["rejected"] == []
    assert not any(c[0] == "outcome" for c in core.calls)
    page = client.get("/v1/payments/unscreened", headers=OP).json()
    assert page["undelivered"] == 0 and page["items"][0]["outcome_not_sent"] == NOT_SENT_NEVER_SAW
    log = client.get("/v1/operator-log", headers=OP).json()["items"]
    assert [e["action"] for e in log if e["action"] != "expire_due"] == ["unscreened"]


def test_legacy_record_never_saw_is_not_sent(client: TestClient, core: FakeCore, store: FileStore) -> None:
    """A pre-fix core_unavailable record (outcome awaiting redelivery) is marked "not sent" without calling the core."""
    from guard.contracts import UnscreenedPayment
    from helpers import T0

    store.put_unscreened(UnscreenedPayment(payment_id="pay_1", customer_id="c", debtor_account_id="a", amount=1.0,
                                           currency="EUR", requested_at=T0, passed_at=T0,
                                           unscreened_reason="core_unavailable"))
    assert client.post("/v1/payments/expire-due", headers=OP).json()["not_sent"] == ["pay_1"]
    assert store.get_unscreened("pay_1").outcome_not_sent == NOT_SENT_NEVER_SAW
    assert not any(c[0] == "outcome" for c in core.calls)


def test_outcome_after_timeout_delivered_when_core_decided(client: TestClient, core: FakeCore) -> None:
    """Timeout: the core may have decided in time — the outcome is sent later and gets through."""
    core.available, core.down_reason = False, "core_timeout"
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert not any(c[0] == "outcome" for c in core.calls)  # the bank already waited: not in the same request
    assert v["outcome_reported"] is False and v["undelivered"][0]["what"] == "outcome"
    assert client.get("/v1/payments/unscreened", headers=OP).json()["items"][0]["undelivered"] is True
    core.available = True
    core.decided["pay_1"] = make_decision("pay_1", PA.ALLOW)  # the core decided, but guard did not wait for the answer
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is True and v["undelivered"] == [] and v["outcome_not_sent"] is None
    assert [(p, o) for p, o, _ in core.outcomes] == [("pay_1", "EXECUTED")]
    client.get("/v1/payments/pay_1", headers=BANK)
    assert len(core.outcomes) == 1


def test_outcome_after_timeout_404_is_no_decision(client: TestClient, core: FakeCore) -> None:
    """Timeout and the core has no decision (404): no outcome sent; not a core rejection: no core_rejected, no retry."""
    core.available, core.down_reason = False, "core_timeout"
    client.post("/v1/payments", json=request_body(), headers=BANK)
    core.available = True
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is False and v["outcome_error"] is None and v["undelivered"] == []
    assert v["outcome_not_sent"] == NOT_SENT_NO_DECISION
    log = client.get("/v1/operator-log", headers=OP).json()["items"]
    assert [e["action"] for e in log] == ["unscreened"]
    assert client.post("/v1/payments/expire-due", headers=OP).json()["pending"] == []
    client.get("/v1/payments/pay_1", headers=BANK)
    assert sum(1 for c in core.calls if c[0] == "outcome") == 1


def test_outcome_retried_by_expire_due(client: TestClient, core: FakeCore) -> None:
    core.available, core.down_reason = False, "core_timeout"
    client.post("/v1/payments", json=request_body(), headers=BANK)
    assert client.post("/v1/payments/expire-due", headers=OP).json()["pending"] == ["pay_1"]
    core.available = True
    core.decided["pay_1"] = make_decision("pay_1", PA.ALLOW)
    out = client.post("/v1/payments/expire-due", headers=OP).json()
    assert out["reported"] == ["pay_1"] and core.outcomes[0][:2] == ("pay_1", "EXECUTED")
    assert client.post("/v1/payments/expire-due", headers=OP).json()["reported"] == []


def test_outcome_rejected_by_core(client: TestClient, core: FakeCore) -> None:
    """Another 4xx (not 404) after a timeout is a core rejection: outcome_rejected and core_rejected, no retry."""
    core.available, core.down_reason = False, "core_timeout"
    client.post("/v1/payments", json=request_body(), headers=BANK)
    core.available, core.outcome_rejects = True, True
    core.decided["pay_1"] = make_decision("pay_1", PA.ALLOW)
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is False and v["outcome_error"] and v["undelivered"] == []
    log = client.get("/v1/operator-log", headers=OP).json()["items"]
    assert [e["action"] for e in log] == ["unscreened", "core_rejected"]
    client.get("/v1/payments/pay_1", headers=BANK)
    assert sum(1 for c in core.calls if c[0] == "outcome") == 1  # no retry


# --- 5. visibility for the operator ------------------------------------------------------------------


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
    assert (page["total"], page["since_start"], page["undelivered"]) == (3, 3, 0)  # the core never saw them
    assert [i["payment_id"] for i in page["items"]] == ["pay_2", "pay_1"]  # newest first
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


# --- 6. core probe from /healthz: operator banner without payments ------------------------------------


def test_healthz_probe_follows_core_without_payments(store: FileStore, core: FakeCore, clock: FakeClock) -> None:
    """Core down / not ready / back up — guard's /healthz sees it on its own, within PROBE_TTL_S."""
    probes = lambda: sum(1 for c in core.calls if c[0] == "probe")  # noqa: E731
    with _app(store, core, clock, FailMode.OPEN, probe=True) as c:
        assert c.get("/healthz").json()["core_link"]["state"] == "ok"
        core.available = False
        assert c.get("/healthz").json()["core_link"]["state"] == "ok"  # cached: the core is not polled more often
        assert probes() == 1
        clock.advance(seconds=PROBE_TTL_S)
        link = c.get("/healthz").json()["core_link"]
        assert link["state"] == "core_unavailable" and link["since"] is not None and probes() == 2
        core.down_reason = "core_not_ready"  # the core came up without models
        clock.advance(seconds=PROBE_TTL_S)
        assert c.get("/healthz").json()["core_link"]["state"] == "core_not_ready"
        core.available = True  # models released: /readyz 200 clears core_not_ready
        clock.advance(seconds=PROBE_TTL_S)
        assert c.get("/healthz").json()["core_link"]["state"] == "ok"
        assert c.get("/v1/payments/unscreened", headers=OP).json()["total"] == 0


def test_healthz_probe_does_not_wait_for_running_probe(store: FileStore, core: FakeCore, clock: FakeClock) -> None:
    with _app(store, core, clock, FailMode.OPEN, probe=True) as c:
        svc = c.app.state.service
        with svc._probe_lock:  # a probe is already running in another thread
            assert c.get("/healthz").json()["core_link"]["state"] == "unknown"
        assert not any(x[0] == "probe" for x in core.calls)


def test_healthz_probe_error_is_core_unavailable(store: FileStore, core: FakeCore, clock: FakeClock,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> tuple[str, str]:
        raise RuntimeError("x")
    monkeypatch.setattr(core, "probe_ready", boom)
    with _app(store, core, clock, FailMode.OPEN, probe=True) as c:
        r = c.get("/healthz")
        assert r.status_code == 200 and r.json()["core_link"]["state"] == "core_unavailable"


def test_http_probe_ready() -> None:
    def client(handler) -> HttpCoreClient:
        return HttpCoreClient("http://core", "k", client=httpx.Client(base_url="http://core",
                                                                     transport=httpx.MockTransport(handler)))

    def timeout(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=r)

    def refused(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    seen: list[tuple[str, object]] = []

    def ready(r: httpx.Request) -> httpx.Response:
        seen.append((r.url.path, r.extensions.get("timeout")))
        return httpx.Response(200, json={"ready": True})

    def old_core(r: httpx.Request) -> httpx.Response:
        return httpx.Response(404) if r.url.path == "/readyz" else httpx.Response(200, json={"status": "ok"})

    cases = [
        (ready, "ok"), (old_core, "ok"), (timeout, "core_timeout"), (refused, "core_unavailable"),
        (lambda r: httpx.Response(503, json={"ready": False, "error": "not_ready"}), "core_not_ready"),
        (lambda r: httpx.Response(500), "core_unavailable"),
    ]
    for handler, state in cases:
        assert client(handler).probe_ready(0.5)[0] == state
    assert seen[0][0] == "/readyz" and seen[0][1]["read"] == 0.5
