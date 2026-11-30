"""Audit over HTTP: every event reaches the log, the chain verifies, an audit failure rejects
an administrative action but not a payment decision."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from ti import registry
from ti.api import create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import ENTITY_SPECS, TrainingRunStatus, paths, read_decision_config, write_decision_config

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, UPLOAD, control_requests

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}
NAMES = ("mule", "fraud", "scam_type")


@pytest.fixture
def fx(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def c(fx: Settings) -> Iterator[TestClient]:
    app = create_app(fx, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY))
    with TestClient(app) as client:
        yield client


def register_release(s: Settings, n: int) -> list[str]:
    """Candidates *-000n (copies of the 0001 packages) and config dc-000n, bypassing audit (registry path)."""
    root = s.data_root
    versions = [f"{name}-{n:04d}" for name in NAMES]
    for name, v in zip(NAMES, versions):
        dst = paths.model_package_dir(v, root)
        shutil.copytree(paths.model_package_dir(f"{name}-0001", root), dst)
        for f in ("manifest.json", "report.json"):
            raw = json.loads((dst / f).read_text())
            if f == "manifest.json":
                raw.update(version=v, training_run_id=f"tr_{n:04d}")
            else:
                raw["model_version"] = v
            (dst / f).write_text(json.dumps(raw))
        registry.register(s.registry, dst, data_root=root, actor="test")
    cfg = read_decision_config(paths.decision_config_path("dc-0001", root))
    dc = f"dc-{n:04d}"
    mv = cfg.models.model_copy(update=dict(zip(NAMES, versions)))
    write_decision_config(paths.decision_config_path(dc, root), cfg.model_copy(update={"version": dc, "models": mv}))
    for v in versions:
        registry.attach_decision_config(s.registry, v, dc)
    return versions


def events(c: TestClient, **params: Any) -> list[dict[str, Any]]:
    r = c.get("/v1/audit", headers=ADMIN, params={"limit": 1000, **params})
    assert r.status_code == 200, r.text
    return r.json()["items"]


def upload_fixture(c: TestClient) -> str:
    up = c.post("/v1/training/datasets", headers=DATA).json()["upload_id"]
    for entity in ENTITY_SPECS:
        src = UPLOAD / f"{entity}.parquet"
        if src.exists():
            r = c.put(f"/v1/training/datasets/{up}/files/{entity}", content=src.read_bytes(),
                      headers={**DATA, "Content-Type": "application/octet-stream"})
            assert r.status_code == 200, r.text
    return up


def test_every_event_lands_in_audit(c: TestClient, fx: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = c.app.state.service  # type: ignore[attr-defined]

    def fake_training(dataset_id: str, s: Settings, *, params: Any = None, run_id: str | None = None) -> Any:
        run = pipeline.read_training_run(run_id or "", s)
        run.status = TrainingRunStatus.FAILED
        run.error = "test: training does not start"
        pipeline.storage(s).training_runs.save(run)
        return run

    monkeypatch.setattr(pipeline, "run_training", fake_training)

    # decision
    d = c.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA)
    assert d.status_code == 200, d.text
    decision_id = d.json()["decision_id"]
    # upload, commit, labels
    up = upload_fixture(c)
    r = c.post(f"/v1/training/datasets/{up}/commit?wait=true", headers=DATA)
    assert r.status_code == 200, r.text
    dataset_id = r.json()["dataset_id"]
    row = {"subject_type": "ACCOUNT", "subject_id": "acc_student_mule", "label": "MULE", "source": "ANALYST",
           "event_time": "2026-11-18T00:00:00Z", "known_at": "2026-11-28T10:00:00Z"}
    assert c.post("/v1/serving/labels", json={"labels": [row]}, headers=DATA).status_code == 201
    # training
    r = c.post("/v1/training/runs", json={"dataset_id": "ds_0001"}, headers=ADMIN)
    assert r.status_code == 202, r.text
    run_id = r.json()["run_id"]
    svc.wait_training(timeout=30)
    # approval, release, rollback
    versions = register_release(fx, 2)
    for v in versions:
        r = c.post(f"/v1/training/models/{v}/approve", json={"force": True, "reason": "test", "actor": "alice"}, headers=ADMIN)
        assert r.status_code == 200, r.text
    assert c.post("/v1/training/models/mule-0002/promote", headers=ADMIN).status_code == 200
    assert c.post("/v1/training/models/fraud/rollback", headers=ADMIN).status_code == 200
    # decision config and its rollback
    cfg = c.get("/v1/settings/decision-config", headers=ADMIN).json()
    r = c.put("/v1/settings/decision-config", json=cfg, headers=ADMIN)
    assert r.status_code == 200, r.text
    new_dc = r.json()["config"]["version"]
    r = c.post("/v1/settings/decision-config/versions/dc-0001/activate", json={"comment": "rollback"}, headers=ADMIN)
    assert r.status_code == 200, r.text
    # mode, watchlist, retraining policy
    r = c.put("/v1/settings/mode", json={"mode": "SHADOW", "reason": "check"}, headers={**ADMIN, "X-Actor": "bob"})
    assert r.status_code == 200, r.text
    r = c.post("/v1/serving/watchlist", json={"account_id": "acc_watch_test", "source": "GUARD_OPERATOR"}, headers=DATA)
    assert r.status_code == 201, r.text
    entry_id = r.json()["entry"]["entry_id"]
    assert c.delete(f"/v1/serving/watchlist/{entry_id}", headers=ADMIN).status_code == 200
    r = c.put("/v1/settings/retraining-policy", json={"min_new_labels": 123}, headers=ADMIN)
    assert r.status_code == 200, r.text
    # erasure
    r = c.post("/v1/serving/subjects/cust_andreas/erase", headers={**ADMIN, "X-Actor": "dpo"})
    assert r.status_code == 200, r.text

    evs = events(c)
    by = {}
    for e in evs:
        by.setdefault(e["action"], []).append(e)
    for action in ("decision", "upload", "commit", "labels", "training_run", "approve", "promote", "rollback",
                   "config", "config_rollback", "mode", "watchlist", "retraining_policy", "erase"):
        assert action in by, f"{action} missing from audit: {sorted(by)}"

    dec = next(e for e in by["decision"] if e["subject"] == decision_id)
    assert dec["actor"] == "data" and dec["detail"]["decision"] and "payment_id" not in dec["detail"]
    assert {e["detail"]["op"] for e in by["upload"]} == {"create", "put"}
    assert any(e["subject"] == dataset_id and e["detail"]["upload_id"] == up for e in by["commit"])
    assert by["labels"][0]["detail"]["rows"] == 1
    assert by["training_run"][0]["subject"] == run_id
    assert {e["subject"] for e in by["approve"]} == set(versions)
    assert all(e["actor"] == "admin:alice" for e in by["approve"])
    assert any(e["subject"] == new_dc for e in by["config"])
    assert by["config_rollback"][-1]["subject"] == "dc-0001"
    assert by["mode"][-1]["actor"] == "admin:bob" and by["mode"][-1]["detail"]["to"] == "SHADOW"
    assert [e["detail"]["op"] for e in by["watchlist"]] == ["add", "remove"]
    wl_add = by["watchlist"][0]["detail"]
    assert wl_add["source"] == "GUARD_OPERATOR" and wl_add["key"] == "data"  # entry source and key
    assert by["retraining_policy"][-1]["detail"]["min_new_labels"] == 123
    erase = by["erase"][-1]
    assert erase["actor"] == "admin:dpo" and erase["subject"].startswith("anon_")
    assert [e["detail"]["phase"] for e in by["erase"]] == ["plan", "done"]  # plan before the changes, result after
    assert by["erase"][0]["detail"]["erasure_id"] == erase["detail"]["erasure_id"]

    # no personal data and no plain IBANs
    raw = (fx.data_root / "audit" / "audit.jsonl").read_text()
    for needle in ("cust_maria", "cust_andreas", "acc_watch_test", "acc_student_mule", "cc_maria"):
        assert needle not in raw, needle
    assert re.search(r"[A-Z]{2}\d{2}[0-9A-Z]{11,30}", raw) is None  # plain IBAN

    # filters and pages
    assert [e["subject"] for e in events(c, event="approve")] == versions
    first = c.get("/v1/audit", headers=ADMIN, params={"event": "approve", "limit": 2}).json()
    assert len(first["items"]) == 2 and first["next_cursor"]
    rest = c.get("/v1/audit", headers=ADMIN, params={"event": "approve", "cursor": first["next_cursor"]}).json()
    assert [e["subject"] for e in rest["items"]] == versions[2:]
    assert [e["action"] for e in events(c, subject=decision_id)] == ["decision"]
    assert events(c, actor="admin:bob")[0]["action"] == "mode"

    v = c.get("/v1/audit/verify", headers=ADMIN).json()
    assert v["ok"] is True and v["checked"] == len(evs) and v["first_bad"] is None


def test_audit_routes_need_admin(c: TestClient) -> None:
    for headers in (READ, DATA):
        assert c.get("/v1/audit", headers=headers).status_code == 403
        assert c.get("/v1/audit/verify", headers=headers).status_code == 403
        assert c.post("/v1/serving/subjects/cust_maria/erase", headers=headers).status_code == 403
    assert c.post("/v1/serving/subjects/bad id/erase", headers=ADMIN).status_code == 400


def test_verify_reports_first_tampered_record(c: TestClient, fx: Settings) -> None:
    for mode in ("SHADOW", "LIVE", "SHADOW"):
        assert c.put("/v1/settings/mode", json={"mode": mode}, headers=ADMIN).status_code == 200
    path = fx.data_root / "audit" / "audit.jsonl"
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    ev = json.loads(lines[1])
    ev["detail"]["to"] = "SHADOW"
    lines[1] = json.dumps(ev)
    path.write_text("\n".join(lines) + "\n")
    v = c.get("/v1/audit/verify", headers=ADMIN).json()
    assert v["ok"] is False and v["first_bad"]["index"] == 1 and v["first_bad"]["event_id"] == ev["event_id"]
    assert v["first_bad"]["reason"] == "hash_mismatch"


def test_audit_failure_rejects_admin_action_not_decision(c: TestClient, fx: Settings,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    svc = c.app.state.service  # type: ignore[attr-defined]
    versions = register_release(fx, 2)
    mode_before = c.get("/v1/settings/mode", headers=DATA).json()["mode"]

    def boom(*_: Any, **__: Any) -> None:
        raise OSError("audit unavailable")

    monkeypatch.setattr(svc.audit.store, "append", boom)

    r = c.put("/v1/settings/mode", json={"mode": "SHADOW" if mode_before == "LIVE" else "LIVE"}, headers=ADMIN)
    assert r.status_code == 503 and r.json()["error"] == "audit_unavailable"
    assert c.get("/v1/settings/mode", headers=DATA).json()["mode"] == mode_before

    r = c.post(f"/v1/training/models/{versions[0]}/approve", json={"force": True}, headers=ADMIN)
    assert r.status_code == 503
    assert registry.get_entry(fx.registry, versions[0]).status.value == "CANDIDATE"  # registry unchanged

    r = c.post("/v1/serving/watchlist", json={"account_id": "acc_x"}, headers=DATA)
    assert r.status_code == 503
    assert c.get("/v1/serving/watchlist", headers=DATA).json()["items"] == []

    assert c.post("/v1/serving/subjects/cust_maria/erase", headers=ADMIN).status_code == 503
    assert "cust_maria" in (fx.data_root / "datasets" / "ds_0001" / "control_cases.json").read_text()

    d = c.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA)
    assert d.status_code == 200, d.text  # the payment decision does not fail
