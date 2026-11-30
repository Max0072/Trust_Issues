"""guard.api с подставным ядром: ключи, маршруты банка и оператора, ошибки, отсутствие IBAN."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings, Runtime, create_app
from guard.contracts import PaymentAction as PA
from guard.storage import FileStore
from helpers import BANK, IBAN, OP, T0, FakeClock, FakeCore, request_body


def test_auth(client: TestClient) -> None:
    assert client.get("/healthz").json() == {
        "status": "ok", "core_mode": None, "core_mode_at": None, "fail_mode": "open",
        "core_link": {"state": "unknown", "at": None, "since": None}, "unscreened_since_start": 0}
    assert client.post("/v1/payments", json=request_body()).status_code == 401
    assert client.post("/v1/payments", json=request_body(), headers={"X-API-Key": "op-key"}).status_code == 401
    assert client.get("/v1/cases", headers=BANK).status_code == 401
    assert client.get("/v1/cases", headers=OP).status_code == 200
    r = client.post("/v1/cases/case_1/assign", headers={"X-API-Key": "op-key"})
    assert r.status_code == 400 and "X-Operator" in r.json()["message"]


def test_start_requires_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("GUARD_BANK_KEY", "GUARD_OPERATOR_KEY", "GUARD_ALLOW_NO_AUTH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GUARD_DATA_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="GUARD_ALLOW_NO_AUTH"):
        with TestClient(create_app()):
            pass
    monkeypatch.setenv("GUARD_ALLOW_NO_AUTH", "1")
    with TestClient(create_app()) as c:
        assert c.get("/v1/cases").status_code == 200


def test_no_auth_mode(tmp_path: Path) -> None:
    rt = Runtime(settings=GuardSettings(data_dir=tmp_path, allow_no_auth=True), store=FileStore(tmp_path),
                 core=FakeCore(), clock=FakeClock())
    with TestClient(create_app(rt)) as c:
        assert c.post("/v1/payments", json=request_body()).json()["status"] == "ALLOWED"


def test_allow_passes_without_state(client: TestClient, store: FileStore) -> None:
    r = client.post("/v1/payments", json=request_body(), headers=BANK)
    assert r.status_code == 200 and r.json()["status"] == "ALLOWED" and r.json()["passes"] is True
    assert store.get_payment("pay_1") is None
    assert client.get("/v1/payments/pay_1", headers=BANK).status_code == 404


def test_core_down_passes_unscreened_by_default(client: TestClient, core: FakeCore) -> None:
    """Fail-open по умолчанию (подробно — test_fail_open.py)."""
    core.available = False
    r = client.post("/v1/payments", json=request_body(), headers=BANK)
    assert r.status_code == 200 and r.json()["status"] == "PASSED_UNSCREENED" and r.json()["passes"] is True


def test_validation_error_has_no_iban(client: TestClient) -> None:
    body = request_body()
    body["amount"] = -1
    r = client.post("/v1/payments", json=body, headers=BANK)
    assert r.status_code == 422 and IBAN not in r.text


def test_idempotent_post(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.COOLING_OFF
    a = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    b = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert a == b and a["status"] == "COOLING_OFF"
    assert [c for c in core.calls if c[0] == "decide"] == [("decide", "pay_1")]


def test_warn_confirm_and_outcome(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    core.actions["pay_1"] = PA.WARN
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["status"] == "WARNED" and v["show"]["warning"] and v["can_confirm"]
    v = client.post("/v1/payments/pay_1/confirm", headers=BANK).json()
    assert v["status"] == "CONFIRMED" and v["passes"] and v["outcome_reported"]
    assert core.outcomes == [("pay_1", "EXECUTED", T0)]
    assert client.post("/v1/payments/pay_1/cancel", headers=BANK).status_code == 409


def test_cooling_off_confirm_too_early_409(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    core.actions["pay_1"] = PA.COOLING_OFF
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["show"]["confirm_from"].startswith("2026-11-28T14:05") and v["can_request_review"]
    r = client.post("/v1/payments/pay_1/confirm", headers=BANK)
    assert r.status_code == 409 and "no earlier than" in r.json()["message"]
    clock.advance(hours=24)
    assert client.post("/v1/payments/pay_1/confirm", headers=BANK).json()["status"] == "CONFIRMED"


def test_challenge_expiry_is_lazy_and_reported(client: TestClient, core: FakeCore, clock: FakeClock,
                                               store: FileStore) -> None:
    core.actions["pay_1"] = PA.CHALLENGE
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["status"] == "AWAITING_ANSWERS" and v["show"]["questions"][0]["question_id"] == "called_by"
    assert "alarming" not in str(v)
    clock.advance(minutes=31)
    assert store.get_payment("pay_1").final is None  # таймеров нет
    core.available = False
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["status"] == "EXPIRED" and v["outcome_reported"] is False
    core.available = True
    v = client.get("/v1/payments/pay_1", headers=BANK).json()
    assert v["outcome_reported"] is True and core.outcomes[0][:2] == ("pay_1", "CANCELLED")
    assert client.post("/v1/payments/pay_1/answers", headers=BANK, json={"answers": [
        {"question_id": "called_by", "value": "nobody", "answered_at": "2026-11-27T14:40:00Z"}]}).status_code == 409


def test_challenge_honest_answer_then_confirm(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.CHALLENGE
    client.post("/v1/payments", json=request_body(), headers=BANK)
    v = client.post("/v1/payments/pay_1/answers", headers=BANK, json={"answers": [
        {"question_id": "called_by", "value": "nobody", "answered_at": "2026-11-27T14:06:00Z"}]}).json()
    assert v["status"] == "READY_TO_CONFIRM" and v["case_ids"] == []
    assert client.post("/v1/payments/pay_1/confirm", headers=BANK).json()["status"] == "CONFIRMED"


def test_hold_creates_case(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.HOLD
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["status"] == "HOLD" and len(v["case_ids"]) == 1
    page = client.get("/v1/cases", headers=OP, params={"kind": "PAYMENT_HOLD"}).json()
    assert page["total"] == 1 and page["items"][0]["payment_id"] == "pay_1"
    assert client.post("/v1/payments/pay_1/review-request", headers=BANK).status_code == 409


def test_cases_routes(client: TestClient, core: FakeCore) -> None:
    core.actions.update({"pay_1": PA.HOLD, "pay_2": PA.HOLD})
    client.post("/v1/payments", json=request_body("pay_1"), headers=BANK)
    client.post("/v1/payments", json=request_body("pay_2"), headers=BANK)
    cid = client.get("/v1/cases", headers=OP).json()["items"][0]["case_id"]
    a = client.post(f"/v1/cases/{cid}/assign", headers=OP, json={"assignee": "ivan"}).json()
    assert a["assignee"] == "ivan" and a["status"] == "IN_PROGRESS"
    assert client.get("/v1/cases", headers=OP, params={"assignee": "ivan"}).json()["total"] == 1
    assert client.get("/v1/cases", headers=OP, params={"status": "OPEN"}).json()["total"] == 1
    page = client.get("/v1/cases", headers=OP, params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and len(page["items"]) == 1
    detail = client.get(f"/v1/cases/{cid}", headers=OP).json()
    assert detail["payment"]["status"] == "HOLD"
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "mule_confirmed"})
    assert r.status_code == 400
    assert client.get("/v1/cases/case_999999", headers=OP).status_code == 404
    log = client.get("/v1/operator-log", headers=OP).json()
    assert log["total"] == 1 and log["items"][0]["operator"] == "olga" and log["items"][0]["action"] == "assign"


def test_mule_alert_case(client: TestClient, core: FakeCore) -> None:
    alert = {"alert_id": "ma_1", "account_id": "acc_mule", "created_at": "2026-11-27T10:00:00Z",
             "mule_score": 0.95, "recommended_action": "FREEZE_AND_REPORT", "model_version": "mule-0001"}
    r = client.post("/v1/cases", headers=OP, json={"kind": "MULE_ALERT", "alert": alert})
    assert r.status_code == 201
    cid = r.json()["case"]["case_id"]
    again = client.post("/v1/cases", headers=OP, json={"kind": "MULE_ALERT", "alert": alert})
    assert again.status_code == 200 and again.json()["case"]["case_id"] == cid
    core.available = False
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "mule_confirmed", "comment": "AML"})
    assert r.status_code == 503 and client.get(f"/v1/cases/{cid}", headers=OP).json()["case"]["status"] == "OPEN"
    core.available = True
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "mule_confirmed", "comment": "AML"})
    assert r.status_code == 200 and r.json()["sent"] == {"label": "MULE", "watchlist": True}
    assert core.labels[0].label == "MULE" and core.watchlist[0].account_id == "acc_mule"
    assert client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "not_mule"}).status_code == 409
    entries = client.get("/v1/operator-log", headers=OP, params={"case_id": cid}).json()["items"]
    assert [e["action"] for e in entries] == ["create", "resolve"]
    assert entries[1]["decision"] == "mule_confirmed" and entries[1]["comment"] == "AML"


def test_not_mule(client: TestClient, core: FakeCore) -> None:
    alert = {"alert_id": "ma_2", "account_id": "acc_x", "created_at": "2026-11-27T10:00:00Z",
             "mule_score": 0.6, "recommended_action": "MONITOR", "model_version": "mule-0001"}
    cid = client.post("/v1/cases", headers=OP, json={"alert": alert}).json()["case"]["case_id"]
    client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "not_mule"})
    assert core.labels[0].label == "NOT_MULE" and core.watchlist == []


def test_no_iban_on_disk(client: TestClient, core: FakeCore, store: FileStore) -> None:
    core.actions.update({"pay_1": PA.HOLD, "pay_2": PA.COOLING_OFF})
    client.post("/v1/payments", json=request_body("pay_1"), headers=BANK)
    client.post("/v1/payments", json=request_body("pay_2"), headers=BANK)
    client.post("/v1/payments/pay_2/review-request", headers=BANK)
    cid = client.get("/v1/cases", headers=OP).json()["items"][0]["case_id"]
    client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "release"})
    blob = "".join(p.read_text() for p in store.root.rglob("*") if p.is_file())
    assert blob and IBAN not in blob and IBAN[-4:] not in blob


def test_no_iban_in_logs(client: TestClient, core: FakeCore, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    core.actions["pay_1"] = PA.HOLD
    client.post("/v1/payments", json=request_body(), headers=BANK)
    core.available = False
    client.post("/v1/payments", json=request_body("pay_9"), headers=BANK)
    assert caplog.records and IBAN not in caplog.text


def test_healthz_reports_mode_of_last_decision(client: TestClient, core: FakeCore) -> None:
    core.decided["pay_1"] = __import__("helpers").make_decision("pay_1", PA.COOLING_OFF, mode="SHADOW")
    core.applied["pay_1"] = PA.ALLOW
    client.post("/v1/payments", json=request_body(), headers=BANK)
    h = client.get("/healthz").json()
    assert h["core_mode"] == "SHADOW" and h["core_mode_at"].startswith("2026-11-27T14:05")
    client.post("/v1/payments", json=request_body("pay_2"), headers=BANK)
    assert client.get("/healthz").json()["core_mode"] == "LIVE"


def test_client_reasons_are_codes(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.WARN
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert v["show"]["reasons"] == [{"code": "NEW_PAYEE", "text": "First payment to this recipient"}]
    assert "notify_trusted_contact" not in v["show"] and "weight" not in str(v["show"])


def test_questions_from_core_skip_decision_config(client: TestClient, core: FakeCore) -> None:
    from guard.contracts import ClientQuestion

    core.actions["pay_1"] = PA.CHALLENGE
    core.extra["pay_1"] = {"questions": [ClientQuestion(question_id="purpose", text="What is this transfer for?", options=["other"])],
                           "expires_at": T0.replace(minute=20)}
    v = client.post("/v1/payments", json=request_body(), headers=BANK).json()
    assert [q["question_id"] for q in v["show"]["questions"]] == ["purpose"]
    assert v["show"]["expires_at"].startswith("2026-11-27T14:20")
    assert not [c for c in core.calls if c[0] == "challenge_info"]
    core.actions["pay_2"] = PA.CHALLENGE
    v = client.post("/v1/payments", json=request_body("pay_2"), headers=BANK).json()
    assert v["show"]["questions"][0]["question_id"] == "called_by"  # запасной путь: /v1/settings/decision-config
    assert ("challenge_info", "safe_account_scam") in core.calls


def test_case_card_has_structured_fields(client: TestClient, core: FakeCore, clock: FakeClock) -> None:
    core.actions["pay_1"] = PA.CHALLENGE
    client.post("/v1/payments", json=request_body(), headers=BANK)
    clock.advance(minutes=1)
    client.post("/v1/payments/pay_1/answers", headers=BANK, json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": "2026-11-27T14:06:00Z"}]})
    cid = client.get("/v1/cases", headers=OP).json()["items"][0]["case_id"]
    d = client.get(f"/v1/cases/{cid}", headers=OP).json()
    assert (d["case"]["amount"], d["case"]["currency"], d["case"]["core_decision"]) == (48000.0, "EUR", "HOLD")
    card = d["card"]
    assert (card["amount"], card["currency"], card["creditor_name"]) == (48000.0, "EUR", "Student Mule")
    assert card["creditor_iban_masked"] is None and IBAN not in str(d)
    assert (card["core_decision"], card["applied_action"], card["status"]) == ("HOLD", "HOLD", "HOLD")
    assert card["reasons"][0]["code"] == "NEW_PAYEE" and card["reasons"][0]["weight"] == 0.4
    assert card["answers"] == [{"question_id": "called_by", "value": "bank_police_support",
                                "answered_at": "2026-11-27T14:06:00Z"}]
    assert [q["question_id"] for q in card["questions"]] == ["called_by"]
    assert [(e["event"], e["status"]) for e in card["history"]] == [
        ("opened", "AWAITING_ANSWERS"), ("raised_by_answers", "HOLD")]
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "fraud_confirmed"})
    hist = client.get(f"/v1/cases/{cid}", headers=OP).json()["card"]["history"]
    assert r.status_code == 200 and hist[-1]["event"] == "operator_reject" and hist[-1]["operator"] == "olga"


def test_label_not_resent_after_partial_failure(client: TestClient, core: FakeCore) -> None:
    core.actions["pay_1"] = PA.HOLD
    cid = client.post("/v1/payments", json=request_body(), headers=BANK).json()["case_ids"][0]
    core.watchlist_down = True
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "fraud_confirmed"})
    assert r.status_code == 503 and len(core.labels) == 1 and core.watchlist == []
    c = client.get(f"/v1/cases/{cid}", headers=OP).json()
    assert c["case"]["status"] == "OPEN" and c["case"]["sent"]["label"] == "FRAUD"
    assert c["payment"]["status"] == "HOLD"
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "honest_confirmed"})
    assert r.status_code == 409 and len(core.labels) == 1
    core.watchlist_down = False
    r = client.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "fraud_confirmed"})
    assert r.status_code == 200 and r.json()["payment"]["status"] == "REJECTED"
    assert len(core.labels) == 1 and len(core.watchlist) == 1 and core.watchlist[0].payment_id == "pay_1"
    assert [p for p, _, _ in core.outcomes] == ["pay_1"]
    log = client.get("/v1/operator-log", headers=OP, params={"case_id": cid}).json()["items"]
    assert [e["action"] for e in log] == ["resolve"]
