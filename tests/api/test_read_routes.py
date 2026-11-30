"""Read routes (read key), new response fields of /v1/serving/decisions and mule alerts with a NOT_MULE label."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import (
    AccountAction,
    AccountPolicy,
    AccountThreshold,
    Decision,
    DecisionResponse,
    LabelRow,
    paths,
)

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, control_requests

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def c(released: Settings) -> Iterator[TestClient]:
    app = create_app(released, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY))
    with TestClient(app) as client:
        yield client


def req(case: str = "maria_safe_account", **upd: object) -> dict:
    return {**control_requests()[case], **upd}


def _force(c: TestClient, action: str) -> None:
    """An active config in which any payment above the materiality threshold gets ``action``."""
    cfg = c.get("/v1/settings/decision-config", headers=ADMIN).json()
    for seg in cfg["segments"]:
        seg["thresholds"] = [{"min": 0, "action": action}]
    assert c.put("/v1/settings/decision-config", json=cfg, headers=ADMIN).status_code == 200


# --- decision contract -----------------------------------------------------------------


def test_challenge_response_has_questions_and_deadline(c: TestClient) -> None:
    _force(c, "CHALLENGE")
    before = datetime.now(timezone.utc)
    d = c.post("/v1/serving/decisions", json=req(), headers=DATA).json()
    assert d["decision"] == "CHALLENGE" and d["action"]["flow_id"]
    assert d["expires_after_minutes"] == 30 and d["can_confirm_from"] is None
    exp = datetime.fromisoformat(d["expires_at"])
    assert before + timedelta(minutes=29) < exp < datetime.now(timezone.utc) + timedelta(minutes=31)
    qs = d["questions"]
    assert qs and all(q["text"] and q["options"] for q in qs)
    assert "alarming" not in str(qs) and "!" not in str(qs)
    assert all(r["code"] and r["text"] for r in d["reasons"])
    DecisionResponse.model_validate(d)  # the response is Decision + applied_action_note

    # a reassuring answer keeps the decision; an alarming one gives HOLD, questions and the deadline no longer apply.
    # The question scenario is chosen by the scheme type (the sample model), so the answers come from this
    # scenario's settings: a question that has both a reassuring and an alarming answer.
    flow = c.get("/v1/settings/decision-config", headers=ADMIN).json()["challenge"]["flows"][d["action"]["flow_id"]]
    assert [q["question_id"] for q in qs] == [q["question_id"] for q in flow]
    q = next(q for q in flow if {a["alarming"] for a in q["answers"]} == {False, True})
    calm = next(a["code"] for a in q["answers"] if not a["alarming"])
    alarming = next(a["code"] for a in q["answers"] if a["alarming"])
    a1 = c.post(f"/v1/serving/decisions/{d['decision_id']}/answers", headers=DATA, json={"answers": [
        {"question_id": q["question_id"], "value": calm, "answered_at": "2026-11-28T10:00:00Z"}]}).json()
    assert a1["decision"] == "CHALLENGE" and a1["expires_at"] == d["expires_at"]
    a2 = c.post(f"/v1/serving/decisions/{d['decision_id']}/answers", headers=DATA, json={"answers": [
        {"question_id": q["question_id"], "value": alarming, "answered_at": "2026-11-28T10:01:00Z"}]}).json()
    assert a2["decision"] == "HOLD" and a2["questions"] is None and a2["expires_at"] is None
    assert a2["can_confirm_from"] is None

    stored = c.get(f"/v1/serving/decisions/{d['decision_id']}", headers=READ).json()
    assert stored["event_type"] == "CHALLENGE_ANSWERED" and stored["decision"]["decision"] == "HOLD"


def test_cooling_off_has_can_confirm_from(c: TestClient) -> None:
    _force(c, "COOLING_OFF")
    d = c.post("/v1/serving/decisions", json=req(), headers=DATA).json()
    assert d["decision"] == "COOLING_OFF" and d["questions"] is None and d["expires_at"] is None
    hours = d["action"]["cooling_off_hours"]
    rec = c.get(f"/v1/serving/decisions/{d['decision_id']}", headers=READ).json()
    assert datetime.fromisoformat(d["can_confirm_from"]) == datetime.fromisoformat(rec["created_at"]) + timedelta(hours=hours)


def test_old_decision_without_new_fields_still_reads() -> None:
    d = Decision.model_validate({
        "decision_id": "dec_1", "payment_id": "p", "decision": "ALLOW", "risk_score": 0.1,
        "action": {"type": "ALLOW"}, "model_version": "x", "mode": "LIVE"})
    assert d.questions is None and d.expires_at is None and d.can_confirm_from is None


# --- decision log ----------------------------------------------------------------------


def test_decisions_list_filters_paging_and_no_open_iban(c: TestClient) -> None:
    iban = req()["creditor_iban"]
    c.post("/v1/serving/decisions", json=req(), headers=DATA)
    assert c.get("/v1/serving/decisions").status_code == 401
    r = c.get("/v1/serving/decisions", headers=READ, params={"limit": 3})
    assert r.status_code == 200
    page1 = r.json()
    assert len(page1["items"]) == 3 and page1["next_cursor"]
    assert page1["items"][0]["payment_id"] == req()["payment_id"]  # newest first
    assert "features" not in page1["items"][0]
    rest = c.get("/v1/serving/decisions", headers=READ, params={"limit": 100, "cursor": page1["next_cursor"]}).json()
    assert len(page1["items"]) + len(rest["items"]) == 7 and rest["next_cursor"] is None

    holds = c.get("/v1/serving/decisions", headers=READ, params={"decision": "HOLD"}).json()["items"]
    assert holds and all(x["decision"]["decision"] == "HOLD" for x in holds)
    one = c.get("/v1/serving/decisions", headers=READ, params={"payment_id": req()["payment_id"], "include_features": True})
    assert one.json()["items"][0]["features"]
    since = c.get("/v1/serving/decisions", headers=READ, params={"since": "2026-11-27T00:00:00Z"}).json()["items"]
    assert [x["payment_id"] for x in since] == [req()["payment_id"]]

    full = c.get("/v1/serving/decisions", headers=READ, params={"limit": 100, "include_features": True}).text
    assert iban not in full and "".join(iban.split()) not in full
    assert c.get("/v1/serving/decisions/dec_nope", headers=READ).status_code == 404
    assert c.get("/v1/serving/decisions", headers=READ, params={"decision": "MAYBE"}).status_code == 422


def test_timeseries(c: TestClient) -> None:
    c.post("/v1/serving/decisions", json=req(), headers=DATA)
    r = c.get("/v1/monitoring/timeseries", headers=READ, params={"since": "2026-11-01T00:00:00Z"})
    assert r.status_code == 200
    pts = r.json()["points"]
    assert sum(p["total"] for p in pts) == 7
    fixture_day = next(p for p in pts if p["t"].startswith("2026-11-26"))
    assert fixture_day["total"] == 6 and fixture_day["stopped"] == 2 and fixture_day["saved_eur"] > 0
    hourly = c.get("/v1/monitoring/timeseries", headers=READ, params={"since": "2026-11-26T00:00:00Z",
                                                                  "until": "2026-11-27T00:00:00Z", "bucket": "hour"})
    assert sum(p["total"] for p in hourly.json()["points"]) == 6
    assert c.get("/v1/monitoring/timeseries", headers=READ, params={"since": "2026-11-27T00:00:00Z",
                                                               "until": "2026-11-26T00:00:00Z"}).status_code == 400


# --- account graph and model report ----------------------------------------------------


def test_account_graph(c: TestClient) -> None:
    g = c.get("/v1/serving/accounts/acc_student_mule/graph", headers=READ)
    assert g.status_code == 200, g.text
    body = g.json()
    assert body["customer_id"] == "cust_student_mule" and body["iban_hash"].startswith("ih_")
    assert body["senders"] and all(s["counterparty_iban_hash"].startswith("ih_") for s in body["senders"])
    assert body["shared_devices"] and body["shared_devices"][0]["other_count"] >= 1
    assert len(c.get("/v1/serving/accounts/acc_student_mule/graph", headers=READ, params={"limit": 1}).json()["senders"]) == 1
    assert c.get("/v1/serving/accounts/acc_nope/graph", headers=READ).status_code == 404
    assert c.get("/v1/serving/accounts/bad id/graph", headers=READ).status_code == 400


def test_model_report(c: TestClient) -> None:
    r = c.get("/v1/training/models/fraud-0001/report", headers=READ)
    assert r.status_code == 200 and r.json()
    assert c.get("/v1/training/models/fraud-0099/report", headers=READ).status_code == 404
    assert c.get("/v1/training/models/evil/report", headers=READ).status_code == 400


# --- mule alerts -----------------------------------------------------------------------


def test_mule_alerts_respect_not_mule(c: TestClient, released: Settings) -> None:
    policy = AccountPolicy(thresholds=[AccountThreshold(min=0.0, action=AccountAction.HOLD_INBOUND)],
                           alerts_per_day=100)
    runner = pipeline.models_load(paths.model_package_dir("mule-0001", released.data_root))
    scored = paths.feature_table_dir("ft_0003", released.data_root)
    now = datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
    new = pipeline.run_mule_alerts(released, scored, runner, policy, now=now)
    accounts = {a.account_id for a in new}
    assert accounts and "acc_r14" not in accounts  # already MULE
    assert "acc_r06" in accounts  # the sample's NOT_MULE is older than 30 days, so suppression has ended

    target = sorted(accounts)[0]
    later = now + timedelta(hours=1)
    label = LabelRow(subject_type="ACCOUNT", subject_id=target, label="NOT_MULE", case_id="case_x",
                     event_time=later, known_at=later, source="AML")
    assert c.post("/v1/serving/labels", headers=DATA, json={"labels": [label.model_dump(mode="json")]}).status_code == 201

    listed = c.get("/v1/serving/mule-alerts", headers=READ, params={"account_id": target}).json()["items"]
    assert [a["status"] for a in listed] == ["DISMISSED"]
    open_ = c.get("/v1/serving/mule-alerts", headers=READ, params={"status": "OPEN", "limit": 2}).json()
    assert len(open_["items"]) == 2 and open_["next_cursor"] == "2" and open_["total"] < len(accounts)
    all_open = c.get("/v1/serving/mule-alerts", headers=READ, params={"status": "OPEN", "limit": 1000}).json()["items"]
    assert target not in {a["account_id"] for a in all_open}
    if "acc_student_mule" in accounts:  # late MULE label in the sample's label store
        st = c.get("/v1/serving/mule-alerts", headers=READ, params={"account_id": "acc_student_mule"}).json()["items"]
        assert st[0]["status"] == "CONFIRMED"

    # next day: no new alert for the account with NOT_MULE
    again = pipeline.run_mule_alerts(released, scored, runner, policy, now=now + timedelta(days=1))
    assert target not in {a.account_id for a in again}
