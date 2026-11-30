"""Full cycle over HTTP: upload → sample files → commit (TRAINING and SERVING) → training → approve →
promote → decision."""

from __future__ import annotations

import io
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ti.api.pipeline import Settings
from ti.contracts import ENTITY_SPECS, paths, read_decision_log, read_training_report
from ti.registry import load_state

from .conftest import ADMIN, DATA, UPLOAD, commit_upload, control_requests, upload_files

pytestmark = pytest.mark.slow


def _wait_run(client: TestClient, run_id: str, timeout: float = 120) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        run = client.get(f"/v1/training/runs/{run_id}", headers=DATA).json()
        if run["status"] in ("SUCCEEDED", "FAILED"):
            return run
        time.sleep(0.2)
    raise AssertionError(f"training {run_id} did not finish within {timeout} s")


def test_full_cycle_over_http(client: TestClient, settings: Settings) -> None:
    # 1. Upload: the sample's Parquet files, one entity as CSV, plus control_cases.json
    up = client.post("/v1/training/datasets", headers=DATA)
    assert up.status_code == 201
    upload_id = up.json()["upload_id"]
    for entity in ENTITY_SPECS:
        src = UPLOAD / f"{entity}.parquet"
        if not src.exists():
            continue
        if entity == "customers":
            buf = io.StringIO()
            pd.read_parquet(src).to_csv(buf, index=False)
            r = client.put(f"/v1/training/datasets/{upload_id}/files/{entity}", content=buf.getvalue().encode(),
                           headers={**DATA, "Content-Type": "text/csv"})
        else:
            r = client.put(f"/v1/training/datasets/{upload_id}/files/{entity}", content=src.read_bytes(),
                           headers={**DATA, "Content-Type": "application/octet-stream"})
        assert r.status_code == 200, r.text
    r = client.put(f"/v1/training/datasets/{upload_id}/files/control_cases", content=(UPLOAD / "control_cases.json").read_bytes(),
                   headers=DATA)
    assert r.status_code == 200, r.text

    r = client.post(f"/v1/training/datasets/{upload_id}/commit?wait=true", headers=DATA)
    assert r.status_code == 200, r.text
    dataset_id = r.json()["dataset_id"]
    assert r.json()["status"] == "COMMITTED" and dataset_id == "ds_0001"
    # the same data goes to the decision track (engine history): tracks are independent, a second upload
    serving = commit_upload(client, upload_files(client, UPLOAD, purpose="SERVING"), purpose="SERVING")
    assert serving["status"] == "COMMITTED" and serving["dataset_id"] == "ds_0002"

    # 2. Training in the background; status via GET
    r = client.post("/v1/training/runs", json={"dataset_id": dataset_id}, headers=ADMIN)
    assert r.status_code == 202 and r.json()["status"] == "QUEUED"
    run = _wait_run(client, r.json()["run_id"])
    assert run["status"] == "SUCCEEDED", run.get("error")
    assert set(run["models"]) == {"mule", "fraud", "scam_type"} and run["decision_config_version"]
    assert run["timings_s"]["fraud"] >= 0 and run["warnings"]

    # 3. The sample's control cases: the mechanism is visible in the report; a failure blocks approve
    versions = run["models"]
    fraud_v = versions["fraud"]
    report = read_training_report(paths.model_package_dir(fraud_v, settings.data_root))
    assert len(report.control_cases) == 3
    for c in report.control_cases:
        assert c.risk_score is not None and c.threshold is not None and c.detail.startswith(("OK", "FAIL"))
    if report.blocking_failures:  # a failed control case blocks approve without force
        r = client.post(f"/v1/training/models/{fraud_v}/approve", headers=ADMIN)
        assert r.status_code == 409 and "force" in r.json()["message"]
    for v in (versions["mule"], versions["fraud"], versions["scam_type"]):
        r = client.post(f"/v1/training/models/{v}/approve", json={"force": True, "reason": "sample", "actor": "tester"},
                        headers=ADMIN)
        assert r.status_code == 200, r.text
        # forced_approval is non-empty only if there were blocking failures (scam_type may have none)
        if v == fraud_v and report.blocking_failures:
            assert r.json()["forced_approval"]
    state = load_state(paths.registry_path(settings.data_root))
    approved = [e for e in state.history if e.action == "approve"]
    assert len(approved) == 3 and all(e.actor == "tester" for e in approved)

    # no decisions are made before a release
    assert client.get("/healthz").json()["ready"] is False
    assert client.get("/readyz").status_code == 503
    assert client.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA).status_code == 503
    for v in (versions["mule"], versions["fraud"], versions["scam_type"]):
        r = client.post(f"/v1/training/models/{v}/promote", headers=ADMIN)
        assert r.status_code == 200, r.text

    # 4. Reload without restart: models are loaded
    h = client.get("/healthz", headers=DATA).json()
    assert h["ready"] is True and h["models"] == versions and h["decision_config_version"] == run["decision_config_version"]
    assert h["dataset_id"] is not None
    hist = client.get("/v1/status", headers=DATA).json()["history"]
    assert hist["empty"] is False and hist["customers"] > 0

    # 5. A decision with reasons
    req = control_requests()["maria_safe_account"]
    r = client.post("/v1/serving/decisions", json=req, headers=DATA)
    assert r.status_code == 200, r.text
    d = r.json()
    assert "degraded" not in d and d["reasons"] and d["model_version"].startswith(f"{fraud_v}+")
    assert d["decision"] in ("ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD")
    log = read_decision_log(paths.decision_log_dir(settings.data_root))
    assert log[-1].decision_id == d["decision_id"] and log[-1].fraud is not None

    # 6. Decision config: GET → PUT (new version, active at once) → simulate
    cfg = client.get("/v1/settings/decision-config", headers=DATA).json()
    cfg["holdout_share"] = 0.0
    r = client.put("/v1/settings/decision-config", json=cfg, headers={**ADMIN, "X-Actor": "tester"})
    assert r.status_code == 200, r.text
    new_v = r.json()["config"]["version"]
    assert new_v != cfg["version"] and r.json()["config"]["based_on"] == cfg["version"]
    assert client.get("/healthz", headers=DATA).json()["decision_config_version"] == new_v
    assert client.get("/v1/settings/decision-config", headers=DATA).json()["holdout_share"] == 0.0
    bad = dict(cfg, models={"fraud": "fraud-9999", "scam_type": "scam_type-9999", "mule": "mule-9999"})
    assert client.put("/v1/settings/decision-config", json=bad, headers=ADMIN).status_code == 409
    r = client.post("/v1/settings/decision-config/simulate", headers=ADMIN)
    assert r.status_code == 200 and r.json()["segments"]

    # 7. Monitoring and rollback (no previous version → a clear refusal)
    mon = client.get("/v1/monitoring", headers=DATA).json()
    assert mon["decisions_total"] >= 1
    r = client.post("/v1/training/models/fraud/rollback", headers=ADMIN)
    assert r.status_code == 409 and r.json()["error"] == "registry_error"
    assert client.post("/v1/training/models/fraud-0001/rollback", headers=ADMIN).status_code == 409

    # 8. A second training run, now with a CHAMPION; only one at a time
    r1 = client.post("/v1/training/runs", headers=ADMIN)
    assert r1.status_code == 202
    r2 = client.post("/v1/training/runs", headers=ADMIN)
    assert r2.status_code in (202, 409)
    if r2.status_code == 409:
        assert r2.json()["error"] == "training_busy"
    run2 = _wait_run(client, r1.json()["run_id"])
    assert run2["status"] == "SUCCEEDED", run2.get("error")
    assert run2["models"]["fraud"] != fraud_v
