"""HTTP API: authorization, errors, readiness (no models → decisions return 503 not_ready)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app, pipeline
from ti.api.pipeline import NotReady, Settings
from ti.api.service import AuthConfig
from ti.contracts import paths, read_decision_log

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, control_requests


# --- startup and authorization -----------------------------------------------


def test_start_refused_without_keys(settings: Settings) -> None:
    app = create_app(settings, AuthConfig())
    with pytest.raises(RuntimeError, match="TI_ALLOW_NO_AUTH"):
        with TestClient(app):
            pass


def test_start_without_keys_when_allowed(released: Settings) -> None:
    app = create_app(released, AuthConfig(allow_no_auth=True))
    with TestClient(app) as c:
        assert c.get("/healthz").json()["auth"] == "disabled"
        r = c.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"])
        assert r.status_code == 200


def test_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_DATA_KEY", DATA_KEY)
    monkeypatch.delenv("TI_ADMIN_KEY", raising=False)
    monkeypatch.delenv("TI_ALLOW_NO_AUTH", raising=False)
    auth = AuthConfig.from_env()
    assert auth.enabled and auth.scope_of(DATA_KEY) == "data" and auth.scope_of(ADMIN_KEY) is None
    assert DATA_KEY not in repr(auth)  # keys do not end up in logs


def test_auth_scopes(ready_client: TestClient) -> None:
    client = ready_client
    req = control_requests()["maria_safe_account"]
    assert client.get("/healthz").status_code == 200  # no key
    for headers in ({}, {"X-API-Key": "wrong"}):
        r = client.post("/v1/serving/decisions", json=req, headers=headers)
        assert r.status_code == 401 and r.json()["error"] == "unauthorized"
    assert client.post("/v1/serving/decisions", json=req, headers=DATA).status_code == 200
    assert client.post("/v1/serving/decisions", json=req, headers=ADMIN).status_code == 200  # admin can do everything
    r = client.post("/v1/training/runs", headers=DATA)
    assert r.status_code == 403 and r.json()["error"] == "forbidden"
    r = client.post("/v1/training/models/fraud-0001/approve", headers=DATA)
    assert r.status_code == 403
    assert client.put("/v1/settings/decision-config", json={}, headers=DATA).status_code == 403


# --- without models no decisions are made, everything else works -----------------------


ANS = {"answers": [{"question_id": "called_by", "value": "bank_police_support",
                    "answered_at": "2026-11-27T14:10:00Z"}]}


def test_empty_service_not_ready(client: TestClient, settings: Settings) -> None:
    h = client.get("/healthz").json()  # without a key: short form
    assert h == {"status": "ok", "ready": False, "reason": NotReady.NO_RELEASE}
    h = client.get("/healthz", headers=DATA).json()
    assert h["status"] == "ok" and h["ready"] is False and h["models"] is None and h["reason_detail"]
    assert "mode" not in h and "degraded_reason" not in h
    r = client.get("/readyz")
    assert r.status_code == 503 and r.json() == {"ready": False, "error": "not_ready", "reason": NotReady.NO_RELEASE}

    r = client.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA)
    assert r.status_code == 503 and r.json()["error"] == "not_ready" and r.json()["reason"] == NotReady.NO_RELEASE
    assert client.post("/v1/serving/decisions/dec_x/answers", json=ANS, headers=DATA).status_code == 503
    assert read_decision_log(paths.decision_log_dir(settings.data_root)) == []  # nothing in the log

    assert client.get("/v1/settings/decision-config", headers=DATA).status_code == 404
    assert client.get("/v1/training/models", headers=DATA).json()["models"] == []
    r = client.post("/v1/training/runs", headers=ADMIN)
    assert r.status_code == 404 and "POST /v1/training/datasets" in r.json()["message"]
    assert client.get("/v1/monitoring", headers=DATA).status_code == 200


def test_ready_service(ready_client: TestClient) -> None:
    assert ready_client.get("/readyz").json() == {"ready": True}
    h = ready_client.get("/healthz", headers=DATA).json()
    assert h["ready"] is True and h["reason"] is None and h["models"]["fraud"]
    d = ready_client.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA).json()
    assert "degraded" not in d
    assert not d["model_version"].startswith("rules-only@") and "dc-0000" not in d["model_version"]


def test_challenge_answers(ready_client: TestClient) -> None:
    for req in control_requests().values():
        d = ready_client.post("/v1/serving/decisions", json=req, headers=DATA).json()
        if d["decision"] == "CHALLENGE":
            break
    else:
        pytest.skip("no CHALLENGE request in the sample")
    qid = d["questions"][0]["question_id"]
    ans = {"answers": [{"question_id": qid, "value": d["questions"][0]["options"][0],
                        "answered_at": "2026-11-27T14:10:00Z"}]}
    r = ready_client.post(f"/v1/serving/decisions/{d['decision_id']}/answers", json=ans, headers=DATA)
    assert r.status_code == 200 and r.json()["decision_id"] == d["decision_id"]
    assert ready_client.post("/v1/serving/decisions/dec_nope/answers", json=ANS, headers=DATA).status_code == 404


def test_model_failure_on_request_is_503(ready_client: TestClient, released: Settings,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """A model error on a request gives 503 not_ready (MODEL_FAILED), not a rules-based decision; nothing is logged."""
    from ti.contracts import ModelName

    eng = ready_client.app.state.service.engine  # type: ignore[attr-defined]

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("model exploded")

    monkeypatch.setattr(eng.runners[ModelName.FRAUD], "predict", boom)
    log = paths.decision_log_dir(released.data_root)
    before = len(read_decision_log(log))
    req = {**control_requests()["maria_safe_account"], "payment_id": "pay_model_failure"}  # not an own account
    r = ready_client.post("/v1/serving/decisions", json=req, headers=DATA)
    assert r.status_code == 503 and r.json()["reason"] == NotReady.MODEL_FAILED
    assert len(read_decision_log(log)) == before


# --- errors: clear JSON without tracebacks ---------------------------------------


def test_errors_are_json(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/v1/serving/decisions", content=b"{not json", headers={**DATA, "Content-Type": "application/json"})
        assert r.status_code == 422 and r.json()["error"] == "validation_error"
        r = c.put("/v1/training/datasets/up_9999/files/customers", content=b"PAR1xx", headers=DATA)
        assert r.status_code == 404 and r.json()["error"] == "not_found"
        r = c.put("/v1/training/datasets/..%2Fetc/files/customers", content=b"x", headers=DATA)
        assert r.status_code in (400, 404)
        r = c.get("/v1/training/runs/tr_0001", headers=DATA)
        assert r.status_code == 404
        r = c.get("/v1/training/runs/bad", headers=DATA)
        assert r.status_code == 400 and r.json()["error"] == "bad_request"
        r = c.post("/v1/training/models/fraud-0001/approve", headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"] == "registry_error"
        assert c.get("/nope").json()["error"] == "http_error"

        def boom(_s):
            raise KeyError("secret-detail")

        monkeypatch.setattr(pipeline, "run_monitor", boom)
        r = c.get("/v1/monitoring", headers=DATA)
        assert r.status_code == 500 and r.json()["error"] == "internal_error"
        assert "secret-detail" not in r.text and "Traceback" not in r.text


def test_upload_rejected_report(client: TestClient) -> None:
    up = client.post("/v1/training/datasets", headers=DATA).json()["upload_id"]
    csv = b"customer_id,customer_type\ncust_x,ALIEN\n"
    r = client.put(f"/v1/training/datasets/{up}/files/customers", content=csv, headers={**DATA, "Content-Type": "text/csv"})
    assert r.status_code == 200
    r = client.post(f"/v1/training/datasets/{up}/commit?wait=true", headers=DATA)
    assert r.status_code == 422 and r.json()["error"] == "dataset_rejected"
    assert r.json()["report"]["status"] == "REJECTED"
    r = client.put(f"/v1/training/datasets/{up}/files/customers", content=b"???", headers=DATA)
    assert r.status_code == 400  # format not determined


def test_labels_endpoint(client: TestClient, settings: Settings) -> None:
    row = {"subject_type": "ACCOUNT", "subject_id": "acc_student_mule", "label": "MULE", "source": "ANALYST",
           "event_time": "2026-11-18T00:00:00Z", "known_at": "2026-11-28T10:00:00Z"}
    r = client.post("/v1/serving/labels", json={"labels": [row]}, headers=DATA)
    assert r.status_code == 201 and r.json()["rows"] == 1
    assert list(paths.labels_dir(settings.data_root).glob("labels_*.parquet"))
    assert client.post("/v1/serving/labels", json={"labels": [{"x": 1}]}, headers=DATA).status_code == 422


def test_healthz_before_startup(settings: Settings) -> None:
    app = create_app(settings, AuthConfig(allow_no_auth=True))
    tc = TestClient(app)  # without lifespan
    assert tc.get("/healthz").json()["status"] == "starting"
    assert tc.get("/readyz").status_code == 503


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TI_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("TI_IBAN_HASH_KEY", "k")
    s = Settings.from_env()
    assert s.data_root == tmp_path / "d" and s.iban_hash_key == b"k"
    assert json.loads(json.dumps(str(s.registry)))
