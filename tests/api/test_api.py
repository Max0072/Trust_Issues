"""HTTP API: авторизация, ошибки, сервис без данных (режим деградации)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import paths, read_decision_log

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, control_requests


# --- старт и авторизация -----------------------------------------------------


def test_start_refused_without_keys(settings: Settings) -> None:
    app = create_app(settings, AuthConfig())
    with pytest.raises(RuntimeError, match="TI_ALLOW_NO_AUTH"):
        with TestClient(app):
            pass


def test_start_without_keys_when_allowed(settings: Settings) -> None:
    app = create_app(settings, AuthConfig(allow_no_auth=True))
    with TestClient(app) as c:
        assert c.get("/healthz").json()["auth"] == "disabled"
        r = c.post("/v1/decision", json=control_requests()["maria_safe_account"])
        assert r.status_code == 200


def test_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_DATA_KEY", DATA_KEY)
    monkeypatch.delenv("TI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("TI_ALLOW_NO_AUTH", raising=False)
    auth = AuthConfig.from_env()
    assert auth.enabled and auth.scope_of(DATA_KEY) == "data" and auth.scope_of(ADMIN_KEY) is None
    assert DATA_KEY not in repr(auth)  # ключи не попадают в логи


def test_auth_scopes(client: TestClient) -> None:
    req = control_requests()["maria_safe_account"]
    assert client.get("/healthz").status_code == 200  # без ключа
    for headers in ({}, {"X-API-Key": "wrong"}):
        r = client.post("/v1/decision", json=req, headers=headers)
        assert r.status_code == 401 and r.json()["error"] == "unauthorized"
    assert client.post("/v1/decision", json=req, headers=DATA).status_code == 200
    assert client.post("/v1/decision", json=req, headers=ADMIN).status_code == 200  # admin может всё
    r = client.post("/v1/training-runs", headers=DATA)
    assert r.status_code == 403 and r.json()["error"] == "forbidden"
    r = client.post("/v1/models/fraud-0001/approve", headers=DATA)
    assert r.status_code == 403
    assert client.put("/v1/decision-config", json={}, headers=DATA).status_code == 403


# --- сервис без данных ---------------------------------------------------------


def test_empty_service_degraded(client: TestClient, settings: Settings) -> None:
    h = client.get("/healthz", headers=DATA).json()
    assert h["status"] == "ok" and h["mode"] == "degraded" and h["models_loaded"] is False
    assert h["models"] is None and "нет выпущенных моделей" in h["degraded_reason"]

    req = control_requests()["maria_safe_account"]
    r = client.post("/v1/decision", json=req, headers=DATA)
    assert r.status_code == 200
    d = r.json()
    assert d["degraded"] is True and d["model_version"].startswith("rules-only@")
    assert d["payment_id"] == req["payment_id"] and d["risk_score"] == 0.0

    records = read_decision_log(paths.decision_log_dir(settings.data_root))
    assert len(records) == 1 and records[0].degraded and records[0].decision.degraded
    assert records[0].fraud is None and records[0].models is None

    assert client.get("/v1/decision-config", headers=DATA).status_code == 404
    assert client.get("/v1/models", headers=DATA).json()["models"] == []
    r = client.post("/v1/training-runs", headers=ADMIN)
    assert r.status_code == 404 and "POST /v1/datasets" in r.json()["message"]
    assert client.get("/v1/monitoring", headers=DATA).json()["degraded_count"] == 1


def test_challenge_answers_in_degraded_mode(client: TestClient) -> None:
    d = client.post("/v1/decision", json=control_requests()["maria_safe_account"], headers=DATA).json()
    ans = {"answers": [{"question_id": "called_by", "value": "bank_police_support",
                        "answered_at": "2026-11-27T14:10:00Z"}]}
    r = client.post(f"/v1/decision/{d['decision_id']}/answers", json=ans, headers=DATA)
    assert r.status_code == 200 and r.json()["decision"] == "HOLD" and r.json()["override"] == "CUSTOMER_ANSWER"
    assert client.post("/v1/decision/dec_nope/answers", json=ans, headers=DATA).status_code == 404


# --- ошибки: понятный JSON без трассировок --------------------------------------


def test_errors_are_json(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/v1/decision", content=b"{not json", headers={**DATA, "Content-Type": "application/json"})
        assert r.status_code == 422 and r.json()["error"] == "validation_error"
        r = c.put("/v1/datasets/up_9999/files/customers", content=b"PAR1xx", headers=DATA)
        assert r.status_code == 404 and r.json()["error"] == "not_found"
        r = c.put("/v1/datasets/..%2Fetc/files/customers", content=b"x", headers=DATA)
        assert r.status_code in (400, 404)
        r = c.get("/v1/training-runs/tr_0001", headers=DATA)
        assert r.status_code == 404
        r = c.get("/v1/training-runs/bad", headers=DATA)
        assert r.status_code == 400 and r.json()["error"] == "bad_request"
        r = c.post("/v1/models/fraud-0001/approve", headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"] == "registry_error"
        assert c.get("/nope").json()["error"] == "http_error"

        def boom(_s):
            raise KeyError("secret-detail")

        monkeypatch.setattr(pipeline, "run_monitor", boom)
        r = c.get("/v1/monitoring", headers=DATA)
        assert r.status_code == 500 and r.json()["error"] == "internal_error"
        assert "secret-detail" not in r.text and "Traceback" not in r.text


def test_upload_rejected_report(client: TestClient) -> None:
    up = client.post("/v1/datasets", headers=DATA).json()["upload_id"]
    csv = b"customer_id,customer_type\ncust_x,ALIEN\n"
    r = client.put(f"/v1/datasets/{up}/files/customers", content=csv, headers={**DATA, "Content-Type": "text/csv"})
    assert r.status_code == 200
    r = client.post(f"/v1/datasets/{up}/commit", headers=DATA)
    assert r.status_code == 422 and r.json()["error"] == "dataset_rejected"
    assert r.json()["report"]["status"] == "REJECTED"
    r = client.put(f"/v1/datasets/{up}/files/customers", content=b"???", headers=DATA)
    assert r.status_code == 400  # формат не определён


def test_labels_endpoint(client: TestClient, settings: Settings) -> None:
    row = {"subject_type": "ACCOUNT", "subject_id": "acc_student_mule", "label": "MULE", "source": "ANALYST",
           "event_time": "2026-11-18T00:00:00Z", "known_at": "2026-11-28T10:00:00Z"}
    r = client.post("/v1/labels", json={"labels": [row]}, headers=DATA)
    assert r.status_code == 201 and r.json()["rows"] == 1
    assert list(paths.labels_dir(settings.data_root).glob("labels_*.parquet"))
    assert client.post("/v1/labels", json={"labels": [{"x": 1}]}, headers=DATA).status_code == 422


def test_healthz_before_startup(settings: Settings) -> None:
    app = create_app(settings, AuthConfig(allow_no_auth=True))
    assert TestClient(app).get("/healthz").json()["status"] == "starting"  # без lifespan


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("TI_IBAN_HASH_KEY", "k")
    s = Settings.from_env()
    assert s.data_root == tmp_path / "d" and s.iban_hash_key == b"k"
    assert json.loads(json.dumps(str(s.registry)))
