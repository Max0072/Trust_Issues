"""guard review findings (r2): each test failed on the code before the fix."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings
from guard.api.app import _check_id
from guard.contracts import GuardError
from guard.contracts import PaymentAction as PA
from guard.storage import FileStore
from helpers import BANK, OP, FakeClock, FakeCore, request_body

ALARM = {"answers": [{"question_id": "called_by", "value": "bank_police_support",
                      "answered_at": "2026-11-27T14:10:00Z"}]}


def _open_cases(client: TestClient, payment_id: str, kind: str | None = None) -> list[dict[str, Any]]:
    params = {"limit": 200} | ({"kind": kind} if kind else {})
    items = client.get("/v1/cases", headers=OP, params=params).json()["items"]
    return [c for c in items if c["payment_id"] == payment_id and c["status"] != "RESOLVED"]


def _log(client: TestClient, **params: Any) -> list[dict[str, Any]]:
    return client.get("/v1/operator-log", headers=OP, params=params).json()["items"]


# --- Critical 2: a case decision applies to the state in which the case was opened -------------------


def test_review_release_does_not_lift_hold_from_alarming_answer(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.COOLING_OFF
    client.post("/v1/payments", json=request_body(), headers=BANK)
    review = client.post("/v1/payments/pay_1/review-request", headers=BANK).json()["case_id"]
    v = client.post("/v1/payments/pay_1/answers", headers=BANK, json=ALARM).json()
    assert v["status"] == "HOLD"
    assert [c["kind"] for c in _open_cases(client, "pay_1")] == ["ALARMING_ANSWER", "REVIEW_REQUEST"]

    r = client.post(f"/v1/cases/{review}/resolve", headers=OP, json={"decision": "release"})
    assert r.status_code == 409 and "COOLING_OFF" in r.json()["message"] and "HOLD" in r.json()["message"]
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["status"] == "HOLD" and not v["can_confirm"]
    assert client.post("/v1/payments/pay_1/confirm", headers=BANK).status_code == 409

    # The stale case is closed with keep; the payment stays in HOLD with the alarm case open
    r = client.post(f"/v1/cases/{review}/resolve", headers=OP, json={"decision": "keep"})
    assert r.status_code == 200 and r.json()["payment"]["status"] == "HOLD"
    assert [c["kind"] for c in _open_cases(client, "pay_1")] == ["ALARMING_ANSWER"]


# --- Critical 3: request fingerprint ----------------------------------------------------------------


def test_same_payment_id_with_other_body_is_409(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.WARN
    client.post("/v1/payments", json=request_body(), headers=BANK)
    assert client.post("/v1/payments/pay_1/confirm", headers=BANK).json()["passes"] is True

    other = request_body(amount=99000.0)
    other["creditor_iban"] = "CY21002001950000357001234567"
    r = client.post("/v1/payments", json=other, headers=BANK)
    assert r.status_code == 409 and "different request body" in r.json()["message"]
    assert "CY21" not in r.text
    same = client.post("/v1/payments", json=request_body(), headers=BANK)
    assert same.status_code == 200 and same.json()["status"] == "CONFIRMED"
    assert [c for c in core.calls if c[0] == "decide"] == [("decide", "pay_1")]


# --- Important 4: HOLD is never left without an open case -------------------------------------------------


@pytest.mark.parametrize("decision", ["keep", "hold"])
def test_hold_always_has_open_case(client: TestClient, core: FakeCore, decision: str) -> None:
    core.actions["pay_1"] = PA.CHALLENGE
    client.post("/v1/payments", json=request_body(), headers=BANK)
    client.post("/v1/payments/pay_1/answers", headers=BANK, json=ALARM)
    alarm = _open_cases(client, "pay_1", "ALARMING_ANSWER")[0]["case_id"]

    r = client.post(f"/v1/cases/{alarm}/resolve", headers=OP, json={"decision": decision})
    assert r.status_code == 200 and r.json()["payment"]["status"] == "HOLD"
    hold = _open_cases(client, "pay_1")
    assert [c["kind"] for c in hold] == ["PAYMENT_HOLD"]

    r = client.post(f"/v1/cases/{hold[0]['case_id']}/resolve", headers=OP, json={"decision": decision})
    assert r.status_code == 200
    again = _open_cases(client, "pay_1")
    assert len(again) == 1 and again[0]["case_id"] != hold[0]["case_id"]
    assert again[0]["case_id"] in r.json()["payment"]["case_ids"]


# --- Important 5: label sent, watchlist rejected --------------------------------------------------------


def test_watchlist_rejected_after_label_resolves_case(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.HOLD
    cid = client.post("/v1/payments", json=request_body(), headers=BANK).json()["case_ids"][0]
    core.watchlist_rejects = True
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "fraud_confirmed"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["case"]["status"] == "RESOLVED" and body["payment"]["status"] == "REJECTED"
    assert body["sent"] == {"label": "FRAUD", "watchlist": False}
    assert body["undelivered"][0]["what"] == "watchlist" and "no decision for this payment" in body["undelivered"][0]["message"]
    assert len(core.labels) == 1 and core.watchlist == []
    c = client.get(f"/v1/cases/{cid}", headers=OP).json()["case"]
    assert c["sent"]["watchlist_rejected"] and c["sent"]["watchlist_at"] is None
    assert [e["action"] for e in _log(client, case_id=cid)] == ["core_rejected", "resolve"]


# --- Important 6: outcome — 4xx is not marked delivered; expired ones — expire-due route ------------------


def test_outcome_rejected_is_visible_and_not_marked_reported(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.WARN
    client.post("/v1/payments", json=request_body(), headers=BANK)
    core.outcome_rejects = True
    v = client.post("/v1/payments/pay_1/confirm", headers=BANK).json()
    assert v["status"] == "CONFIRMED" and v["outcome_reported"] is False
    assert "different outcome" in v["outcome_error"]
    client.get("/v1/payments/pay_1", headers=BANK)
    assert [c for c in core.calls if c[0] == "outcome"] == [("outcome", "pay_1")]  # no retries
    entries = [e for e in _log(client) if e["action"] == "core_rejected"]
    assert len(entries) == 1 and entries[0]["payment_id"] == "pay_1" and entries[0]["operator"] == "guard"


def test_expire_due_route_records_expiry_and_sends_outcomes(client: TestClient, core: FakeCore,
                                                            clock: FakeClock) -> None:
    core.actions.update({"pay_1": PA.CHALLENGE, "pay_2": PA.COOLING_OFF})
    client.post("/v1/payments", json=request_body("pay_1"), headers=BANK)
    client.post("/v1/payments", json=request_body("pay_2"), headers=BANK)
    clock.advance(minutes=31)
    assert client.post("/v1/payments/expire-due", headers=BANK).status_code == 401

    core.available = False
    r = client.post("/v1/payments/expire-due", headers=OP)
    assert r.status_code == 200 and r.json()["expired"] == ["pay_1"] and r.json()["pending"] == ["pay_1"]
    assert core.outcomes == []
    core.available = True
    r = client.post("/v1/payments/expire-due", headers=OP).json()
    assert r["expired"] == [] and r["reported"] == ["pay_1"]
    assert [(p, o) for p, o, _ in core.outcomes] == [("pay_1", "CANCELLED")]
    assert client.post("/v1/payments/expire-due", headers=OP).json()["reported"] == []
    assert [e["action"] for e in _log(client)].count("expire_due") == 3


# --- Important 7: write order, retry after a failure -------------------------------------------------------


def _fail_once(monkeypatch: pytest.MonkeyPatch, store: FileStore, method: str) -> None:
    original = getattr(store, method)
    state = {"left": 1}

    def flaky(*a: Any, **kw: Any) -> Any:
        if state["left"]:
            state["left"] -= 1
            raise RuntimeError(f"failure {method}")
        return original(*a, **kw)

    monkeypatch.setattr(store, method, flaky)


def test_crash_before_case_write_leaves_payment_and_heals(client: TestClient, core: FakeCore, store: FileStore,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    core.actions["pay_1"] = PA.HOLD
    _fail_once(monkeypatch, store, "put_case")
    raw = TestClient(client.app, raise_server_exceptions=False)
    assert raw.post("/v1/payments", json=request_body(), headers=BANK).status_code == 500
    p = store.get_payment("pay_1")
    assert p is not None and len(p.case_ids) == 1 and store.get_case(p.case_ids[0]) is None  # no case without payment
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["status"] == "HOLD" and v["case_ids"] == p.case_ids
    assert store.get_case(p.case_ids[0]).kind == "PAYMENT_HOLD"


def test_resolve_retry_after_crash_finishes(client: TestClient, core: FakeCore, store: FileStore,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    core.actions["pay_1"] = PA.COOLING_OFF
    client.post("/v1/payments", json=request_body(), headers=BANK)
    review = client.post("/v1/payments/pay_1/review-request", headers=BANK).json()["case_id"]
    _fail_once(monkeypatch, store, "append_log")
    raw = TestClient(client.app, raise_server_exceptions=False)
    assert raw.post(f"/v1/cases/{review}/resolve", headers=OP, json={"decision": "hold"}).status_code == 500
    # The payment is already in HOLD and has an open HOLD case; the request case is unresolved
    assert store.get_payment("pay_1").action == PA.HOLD
    assert [c["kind"] for c in _open_cases(client, "pay_1")] == ["REVIEW_REQUEST", "PAYMENT_HOLD"]
    assert client.post(f"/v1/cases/{review}/resolve", headers=OP, json={"decision": "release"}).status_code == 409
    r = client.post(f"/v1/cases/{review}/resolve", headers=OP, json={"decision": "hold"})
    assert r.status_code == 200 and r.json()["payment"]["status"] == "HOLD"
    assert [c["kind"] for c in _open_cases(client, "pay_1")] == ["PAYMENT_HOLD"]
    assert [e["action"] for e in _log(client, case_id=review)] == ["resolve"]


# --- Important 8: the assignee or a takeover may resolve ----------------------------------------------------


def test_resolve_checks_assignee_and_logs_takeover(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.HOLD
    cid = client.post("/v1/payments", json=request_body(), headers=BANK).json()["case_ids"][0]
    client.post(f"/v1/cases/{cid}/assign", headers=OP, json={"assignee": "ivan"})
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "keep"})
    assert r.status_code == 403 and r.json()["error"] == "not_assignee" and "ivan" in r.json()["message"]
    ivan = {**OP, "X-Operator": "ivan"}
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "release", "takeover": True})
    assert r.status_code == 200
    res = r.json()["case"]["resolution"]
    assert (res["operator"], res["takeover_from"]) == ("olga", "ivan") and r.json()["case"]["assignee"] == "olga"
    entries = _log(client, case_id=cid)
    assert [e["action"] for e in entries] == ["assign", "takeover", "resolve"]
    assert entries[1]["operator"] == "olga" and "ivan" in entries[1]["comment"]
    assert client.post(f"/v1/cases/{cid}/resolve", headers=ivan, json={"decision": "release"}).status_code == 409


# --- Minor -------------------------------------------------------------------------------------------------


def test_ids_with_trailing_newline_rejected(client: TestClient) -> None:
    with pytest.raises(GuardError):
        _check_id("abc\n", "payment_id")
    assert client.get("/v1/payments/abc%0A", headers=BANK).status_code == 400
    body = request_body("pay_1\n")
    assert client.post("/v1/payments", json=body, headers=BANK).status_code == 400


def test_warn_expires_and_outcome_is_sent(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    core.actions["pay_1"] = PA.WARN
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["show"]["expires_at"].startswith("2026-11-29T14:05")
    clock.advance(hours=49)
    assert client.post("/v1/payments/expire-due", headers=OP).json()["expired"] == ["pay_1"]
    assert [(p, o) for p, o, _ in core.outcomes] == [("pay_1", "CANCELLED")]
    assert client.post("/v1/payments/pay_1/confirm", headers=BANK).status_code == 409


def test_cancel_closes_open_cases(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.COOLING_OFF
    client.post("/v1/payments", json=request_body(), headers=BANK)
    review = client.post("/v1/payments/pay_1/review-request", headers=BANK).json()["case_id"]
    assert client.post("/v1/payments/pay_1/cancel", headers=BANK).json()["status"] == "CANCELLED"
    c = client.get(f"/v1/cases/{review}", headers=OP).json()["case"]
    assert c["status"] == "RESOLVED" and c["resolution"]["auto"] and c["resolution"]["operator"] == "guard"
    assert [e["action"] for e in _log(client, case_id=review)] == ["close"]
    assert client.post(f"/v1/cases/{review}/resolve", headers=OP, json={"decision": "release"}).status_code == 409


def test_expiry_closes_open_cases(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    core.actions["pay_1"] = PA.COOLING_OFF
    client.post("/v1/payments", json=request_body(), headers=BANK)
    review = client.post("/v1/payments/pay_1/review-request", headers=BANK).json()["case_id"]
    clock.advance(hours=73)
    assert client.post("/v1/payments/expire-due", headers=OP).json()["expired"] == ["pay_1"]
    c = client.get("/v1/cases", headers=OP, params={"kind": "REVIEW_REQUEST"}).json()["items"][0]
    assert c["case_id"] == review and c["status"] == "RESOLVED" and c["resolution"]["comment"] == "payment expired"


def test_same_bank_and_operator_key_refused(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="identical"):
        GuardSettings(data_dir=tmp_path, bank_key="same", operator_key="same").validate()
