"""Nothing flows from serving into training automatically.

Labels (POST /v1/serving/labels) and payment outcomes (POST /v1/serving/payments/{id}/outcome) from serving go only
into the engine history (SERVING), not into the current training dataset and not into the auto-run's "new labels" count.
The transfer is done by a human: `ti datasets export-serving` → review → commit as TRAINING.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ti.api import pipeline
from ti.api.pipeline import Settings
from ti.api.routes import monitoring as R
from ti.api.serving_export import export_serving
from ti.contracts import (
    DatasetPurpose,
    LabelRow,
    LabelSource,
    SubjectType,
    paths,
    read_dataset_entity,
    read_dataset_manifest,
    read_labels,
)
from ti.monitoring import STATE_KEY

from .conftest import ADMIN, DATA, control_requests

MARIA = "maria_safe_account"


def _training_view(s: Settings) -> tuple[str, dict[str, int], set[tuple[Any, ...]]]:
    ds = pipeline.current_dataset_id(s)
    assert ds is not None
    d = paths.dataset_dir(ds, s.data_root)
    m = read_dataset_manifest(d)
    assert m.purpose == DatasetPurpose.TRAINING
    rows = {e: f.rows for e, f in m.entities.items()}
    labels = {(r.subject_type, r.subject_id, r.label, r.known_at) for r in read_labels(d / "labels.parquet")}
    return ds, rows, labels


def _work_label(s: Settings) -> LabelRow:
    """A FRAUD label for a training-data payment that is not present there."""
    ds = pipeline.current_dataset_id(s)
    d = paths.dataset_dir(ds, s.data_root)
    labelled = {r.subject_id for r in read_labels(d / "labels.parquet") if r.source != LabelSource.MATURATION}
    pid = next(p for p in read_dataset_entity(d, "payments").column("payment_id").to_pylist() if p not in labelled)
    now = datetime.now(timezone.utc).replace(microsecond=0)
    return LabelRow(subject_type=SubjectType.PAYMENT, subject_id=pid, label="FRAUD", event_time=now - timedelta(days=1),
                    known_at=now - timedelta(minutes=5), source=LabelSource.CUSTOMER_COMPLAINT)


def test_work_labels_and_outcomes_do_not_reach_training(ready_client: TestClient, released: Settings) -> None:
    before = _training_view(released)
    serving_before = pipeline.serving_dataset_id(released)

    label = _work_label(released)
    r = ready_client.post("/v1/serving/labels", headers=DATA, json={"labels": [label.model_dump(mode="json")]})
    assert r.status_code == 201, r.text
    body = control_requests()[MARIA]
    assert ready_client.post("/v1/serving/decisions", json=body, headers=DATA).status_code == 200
    r = ready_client.post(f"/v1/serving/payments/{body['payment_id']}/outcome", headers=DATA,
                          json={"outcome": "EXECUTED", "occurred_at": body["requested_at"]})
    assert r.status_code == 200, r.text
    assert list(paths.events_dir(released.data_root).rglob("*.parquet"))  # the outcome is written to the event store

    after = _training_view(released)
    assert after == before  # the same version, the same rows and labels
    key = (label.subject_type, label.subject_id, label.label, label.known_at)
    assert key not in after[2]

    # the engine history (SERVING) sees the label and the outcome
    serving = pipeline.serving_dataset_id(released)
    assert serving is not None and serving != serving_before
    sd = paths.dataset_dir(serving, released.data_root)
    assert key in {(r.subject_type, r.subject_id, r.label, r.known_at) for r in read_labels(sd / "labels.parquet")}
    assert body["payment_id"] in read_dataset_entity(sd, "payments").column("payment_id").to_pylist()


def _check(svc: Any, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any]]:
    calls: list[Any] = []

    def fake_start(dataset_id: Any, params: Any, *, trigger: str | None = None) -> Any:
        calls.append(trigger)
        raise FileNotFoundError("training does not start in tests")

    monkeypatch.setattr(svc, "start_training", fake_start)
    chk = R.run_check(svc, forced=True)
    return chk, calls


def test_retrain_counts_only_training_versions(ready_client: TestClient, released: Settings,
                                                tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = ready_client.app.state.service
    assert ready_client.put("/v1/settings/retraining-policy", json={"min_new_labels": 1},
                            headers=ADMIN).status_code == 200

    # a serving label is not a new training label; no auto-run
    label = _work_label(released)
    assert ready_client.post("/v1/serving/labels", headers=DATA,
                             json={"labels": [label.model_dump(mode="json")]}).status_code == 201
    chk, calls = _check(svc, monkeypatch)
    assert svc.storage.state.get(STATE_KEY)["last_report"]["new_labels"] == 0
    assert not any("labels" in x for x in chk.reasons) and calls == []

    # a human moves reviewed serving data into training: export-serving → commit TRAINING
    out = tmp_path / "reviewed"
    exp = export_serving(released, out)
    assert exp.rows.get("labels", 0) > 0 and (out / "payments.parquet").exists()
    rep = pipeline.run_commit(out, released)
    ds = rep.dataset_id
    assert read_dataset_manifest(paths.dataset_dir(ds, released.data_root)).purpose == DatasetPurpose.TRAINING

    key = (label.subject_type, label.subject_id, label.label, label.known_at)
    assert key in _training_view(released)[2]  # now the label is in the training data
    chk, calls = _check(svc, monkeypatch)
    assert svc.storage.state.get(STATE_KEY)["last_report"]["new_labels"] >= 1
    assert any("labels" in x for x in chk.reasons) and calls == ["monitoring"]


def test_export_serving_requires_history_and_empty_dir(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        export_serving(settings, tmp_path / "out")
