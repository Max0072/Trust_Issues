"""End-to-end guard scenarios over HTTP with a fake core."""

from __future__ import annotations

from fastapi.testclient import TestClient

from guard.contracts import PaymentAction as PA
from helpers import BANK, OP, FakeClock, FakeCore, request_body


def _case(client: TestClient, kind: str) -> dict:
    items = client.get("/v1/cases", headers=OP, params={"kind": kind, "status": "OPEN"}).json()["items"]
    assert len(items) == 1, items
    return items[0]


def test_maria(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    """COOLING_OFF → speed-up request → operator hold → fraud_confirmed → FRAUD label and REJECTED outcome."""
    core.actions["cc_maria"] = PA.COOLING_OFF
    v = client.post("/v1/payments", json=request_body("cc_maria"), headers=BANK).json()
    assert v["status"] == "COOLING_OFF"

    clock.advance(minutes=10)
    r1 = client.post("/v1/payments/cc_maria/review-request", headers=BANK).json()
    r2 = client.post("/v1/payments/cc_maria/review-request", headers=BANK).json()
    assert r1["created"] and not r2["created"] and r1["case_id"] == r2["case_id"]
    assert r1["payment"]["status"] == "COOLING_OFF"  # the request itself lifts nothing
    review = _case(client, "REVIEW_REQUEST")
    assert review["priority"] > 60

    clock.advance(minutes=20)
    r = client.post(f"/v1/cases/{review['case_id']}/resolve", headers=OP,
                    json={"decision": "hold", "comment": "customer is on a call with the 'bank'"}).json()
    assert r["payment"]["status"] == "HOLD" and r["sent"]["label"] is None
    hold = _case(client, "PAYMENT_HOLD")
    assert client.post("/v1/payments/cc_maria/confirm", headers=BANK).status_code == 409

    clock.advance(hours=2)
    r = client.post(f"/v1/cases/{hold['case_id']}/resolve", headers=OP,
                    json={"decision": "fraud_confirmed", "comment": "'safe account' scheme"}).json()
    assert r["payment"]["status"] == "REJECTED" and r["payment"]["outcome_reported"]
    assert [(l.subject_id, l.label, l.scam_type, l.source.value) for l in core.labels] == [
        ("cc_maria", "FRAUD", "SAFE_ACCOUNT", "ANALYST")]
    assert core.labels[0].case_id == hold["case_id"] and r["sent"] == {"label": "FRAUD", "watchlist": True}
    assert [(w.payment_id, w.reason, w.case_id) for w in core.watchlist] == [
        ("cc_maria", "FRAUD_CONFIRMED", hold["case_id"])]
    assert [(p, o) for p, o, _ in core.outcomes] == [("cc_maria", "REJECTED")]
    log = client.get("/v1/operator-log", headers=OP).json()["items"]
    assert [e["decision"] for e in log] == ["hold", "fraud_confirmed"]


def test_honest_customer(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    """COOLING_OFF → request → release → immediate confirmation; no HONEST label."""
    core.actions["pay_ok"] = PA.COOLING_OFF
    client.post("/v1/payments", json=request_body("pay_ok"), headers=BANK)
    assert client.post("/v1/payments/pay_ok/confirm", headers=BANK).status_code == 409
    cid = client.post("/v1/payments/pay_ok/review-request", headers=BANK).json()["case_id"]
    clock.advance(minutes=15)
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "release"}).json()
    assert r["payment"]["can_confirm"] and r["sent"] == {"label": None, "watchlist": False}
    v = client.post("/v1/payments/pay_ok/confirm", headers=BANK).json()
    assert v["status"] == "CONFIRMED"
    assert core.labels == [] and [(p, o) for p, o, _ in core.outcomes] == [("pay_ok", "EXECUTED")]


def test_challenge_alarming_answer_creates_case(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_c"] = PA.CHALLENGE
    client.post("/v1/payments", json=request_body("pay_c"), headers=BANK)
    v = client.post("/v1/payments/pay_c/answers", headers=BANK, json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": "2026-11-27T14:06:00Z"}]}).json()
    assert v["status"] == "HOLD" and v["decision"] == "HOLD"
    case = _case(client, "ALARMING_ANSWER")
    assert case["payment_id"] == "pay_c" and case["priority"] == 100
    assert client.get("/v1/cases", headers=OP, params={"kind": "PAYMENT_HOLD"}).json()["total"] == 0


def test_shadow_no_state(client: TestClient, core: FakeCore, store) -> None:
    """applied_action = ALLOW (SHADOW): the core decided COOLING_OFF, but no state is created."""
    core.actions["pay_s"] = PA.COOLING_OFF
    core.applied["pay_s"] = PA.ALLOW
    v = client.post("/v1/payments", json=request_body("pay_s"), headers=BANK).json()
    assert v["status"] == "ALLOWED" and v["decision"] == "COOLING_OFF" and v["passes"]
    assert store.get_payment("pay_s") is None
    assert client.get("/v1/cases", headers=OP).json()["total"] == 0
