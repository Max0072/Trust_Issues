"""Feedback loop end to end on the fixture: serve payments → outcomes and verdicts → export (rules, holdout
mark) → commit as TRAINING → training succeeds with the labels and weights the rules give."""

from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import json

import pandas as pd
from fastapi.testclient import TestClient

from ti.api import pipeline
from ti.api.pipeline import Settings
from ti.api.serving_export import HARVEST_REPORT_FILE, export_serving
from ti.contracts import (
    DatasetPurpose,
    LabelSource,
    PaymentAction,
    paths,
    read_dataset_manifest,
    read_feature_table,
    read_labels,
    read_model_manifest,
    read_training_report,
    TrainingParams,
)
from ti.decision import is_holdout

from .conftest import ADMIN, DATA, control_requests

DAY0 = datetime(2026, 10, 5, 10, tzinfo=timezone.utc)
PASSED = {PaymentAction.ALLOW, PaymentAction.WARN}
FAST = TrainingParams(iterations=30, depth=4, learning_rate=0.2)


def _request(base: dict[str, Any], pid: str, i: int) -> dict[str, Any]:
    body = copy.deepcopy(base)
    t = DAY0 + timedelta(hours=i)
    body["payment_id"] = pid
    body["requested_at"] = t.isoformat()
    body["session"]["session_id"] = f"ses_{pid}"
    body["session"]["login_at"] = (t - timedelta(minutes=5)).isoformat()
    return body


def _holdout_id(share: float) -> str:
    return next(f"fb_holdout_{i}" for i in range(100_000) if is_holdout(f"fb_holdout_{i}", share))


def _label(pid: str, label: str, source: str, days: float) -> dict[str, Any]:
    return {"subject_type": "PAYMENT", "subject_id": pid, "label": label, "scam_type": None,
            "event_time": DAY0.isoformat(), "known_at": (DAY0 + timedelta(days=days)).isoformat(), "source": source}


def _serve(c: TestClient, s: Settings) -> dict[str, PaymentAction]:
    """Serve eight payments and report what the bank learned about them. → payment_id → applied action."""
    base = control_requests()["andreas_usual_supplier"]
    cfg = pipeline.active_decision_config(s)
    assert cfg is not None
    pids = ["fb_complaint", "fb_rejected_fraud", "fb_executed", "fb_rejected", "fb_cancelled", "fb_silent",
            "fb_released", _holdout_id(cfg.holdout_share)]
    applied: dict[str, PaymentAction] = {}
    for i, pid in enumerate(pids):
        r = c.post("/v1/serving/decisions", json=_request(base, pid, i), headers=DATA)
        assert r.status_code == 200, r.text
        applied[pid] = PaymentAction(r.json()["applied_action"])
    occurred = (DAY0 + timedelta(days=1)).isoformat()
    for pid, outcome in (("fb_complaint", "EXECUTED"), ("fb_rejected_fraud", "REJECTED"), ("fb_executed", "EXECUTED"),
                         ("fb_rejected", "REJECTED"), ("fb_cancelled", "CANCELLED"), ("fb_released", "EXECUTED"),
                         (pids[-1], "EXECUTED")):
        r = c.post(f"/v1/serving/payments/{pid}/outcome", headers=DATA, json={"outcome": outcome, "occurred_at": occurred})
        assert r.status_code == 200, r.text
    labels = [_label("fb_complaint", "FRAUD", "CUSTOMER_COMPLAINT", 6), _label("fb_rejected_fraud", "FRAUD", "ANALYST", 1),
              _label("fb_released", "HONEST", "ANALYST", 1)]
    assert c.post("/v1/serving/labels", headers=DATA, json={"labels": labels}).status_code == 201
    return applied


def test_serve_export_commit_train(ready_client: TestClient, released: Settings, tmp_path: Path) -> None:
    applied = _serve(ready_client, released)
    hold_pid = next(p for p in applied if p.startswith("fb_holdout_"))

    exp = export_serving(released, tmp_path / "harvest")
    assert exp.holdout >= 1 and exp.rows["labels"] > 0
    assert json.loads((tmp_path / "harvest" / HARVEST_REPORT_FILE).read_text())["rules"] == exp.rules
    lab = {r.subject_id: r for r in read_labels(tmp_path / "harvest" / "labels.parquet")}
    assert lab["fb_complaint"].label == "FRAUD" and lab["fb_complaint"].source == LabelSource.CUSTOMER_COMPLAINT
    assert lab["fb_rejected_fraud"].label == "FRAUD"
    assert (lab["fb_executed"].label, lab["fb_executed"].source) == ("HONEST", LabelSource.MATURATION)
    assert (lab["fb_released"].label, lab["fb_released"].source) == ("HONEST", LabelSource.ANALYST)
    assert lab["fb_released"].known_at == DAY0 + timedelta(hours=6, days=30)  # не раньше созревания
    assert lab["fb_rejected"].label == "UNKNOWN" and lab["fb_cancelled"].label == "UNKNOWN"
    silent = "HONEST" if applied["fb_silent"] in PASSED else "UNKNOWN"  # остановлен и без исхода → вне обучения
    assert lab["fb_silent"].label == silent
    assert lab[hold_pid].label == "HONEST"
    pay = pd.read_parquet(tmp_path / "harvest" / "payments.parquet").set_index("payment_id")
    assert bool(pay.loc[hold_pid, "holdout"]) and pay.loc[hold_pid, "holdout_share"] > 0
    assert not bool(pay.loc["fb_executed", "holdout"])

    # человек проверил и фиксирует как TRAINING; обучение — обычное
    rep = pipeline.run_commit(tmp_path / "harvest", released)
    assert read_dataset_manifest(paths.dataset_dir(rep.dataset_id, released.data_root)).purpose == DatasetPurpose.TRAINING
    assert "payments.holdout" not in rep.missing_optional_fields
    ds = pipeline.current_dataset_id(released)
    run = pipeline.run_training(ds, released, params=FAST)
    assert run.status.value == "SUCCEEDED"

    fraud_pkg = paths.model_package_dir(run.models["fraud"], released.data_root)
    table_dir = paths.feature_table_dir(read_model_manifest(fraud_pkg).feature_table_id, released.data_root)
    man, df = read_feature_table(table_dir)
    assert {"holdout", "holdout_share"} <= set(man.extra_columns)
    df = df.set_index("payment_id")
    assert df.loc["fb_complaint", "label"] == "FRAUD" and df.loc["fb_rejected_fraud", "label"] == "FRAUD"
    assert df.loc["fb_executed", "label"] == "HONEST" and df.loc["fb_released", "label"] == "HONEST"
    assert df.loc["fb_rejected", "label"] == "UNKNOWN" and df.loc["fb_cancelled", "label"] == "UNKNOWN"
    assert bool(df.loc[hold_pid, "holdout"]) and not bool(df.loc["fb_executed", "holdout"])
    report = read_training_report(fraud_pkg)
    assert any("holdout rows weighted" in n for n in report.notes)
    assert read_model_manifest(fraud_pkg).params["holdout_weight_cap"] == 20.0
    # новые выпуски ждут одобрения человека: ничего не стало действующим само
    assert pipeline.registry.active_release(pipeline._reg(released)).models.fraud != run.models["fraud"]


def test_harvest_route_creates_upload_to_review(ready_client: TestClient, released: Settings) -> None:
    _serve(ready_client, released)
    assert ready_client.post("/v1/training/harvests", headers=DATA, json={}).status_code == 403
    r = ready_client.post("/v1/training/harvests", headers=ADMIN,
                          json={"cancelled_after_warning": "PROBABLE_FRAUD", "maturation_days": 30})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["purpose"] == "TRAINING" and body["export"]["cancelled_after_warning"] == "PROBABLE_FRAUD"
    st = ready_client.get(body["status_url"], headers=ADMIN).json()
    assert {"payments", "labels", "sessions"} <= set(st["files"])  # файлы на месте, ничего не зафиксировано
    r = ready_client.post(body["commit_url"] + "?wait=true", headers=ADMIN)
    assert r.status_code == 200 and r.json()["status"] == "COMMITTED", r.text
    assert ready_client.post("/v1/training/harvests", headers=ADMIN, json={"bogus": 1}).status_code == 422


def test_harvest_route_without_history(client: TestClient) -> None:
    assert client.post("/v1/training/harvests", headers=ADMIN).status_code == 404


def test_retrain_policy_holds_the_cancel_rule(ready_client: TestClient, released: Settings, tmp_path: Path) -> None:
    r = ready_client.put("/v1/settings/retraining-policy", headers=ADMIN,
                         json={"cancelled_after_warning": "PROBABLE_FRAUD"})
    assert r.status_code == 200 and r.json()["cancelled_after_warning"] == "PROBABLE_FRAUD"
    assert export_serving(released, tmp_path / "o").cancelled_after_warning == "PROBABLE_FRAUD"
    assert ready_client.put("/v1/settings/retraining-policy", headers=ADMIN,
                            json={"cancelled_after_warning": "MAYBE"}).status_code == 422
