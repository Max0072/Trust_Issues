"""Progress of data and model work: background commit and upload status, training steps and iterations,
GET /v1/training/runs, GET /v1/status."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ti import training
from ti.api import commits, create_app, pipeline, progress
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import (
    MODEL_TRAINING_STEPS,
    TRAINING_STEPS,
    DatasetCommitState,
    DatasetCommitStatus,
    TrainingParams,
    TrainingRun,
    TrainingRunStatus,
    TrainingStep,
)

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, UPLOAD

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}
FAST = TrainingParams(iterations=30, depth=4, learning_rate=0.2)
T0 = datetime(2026, 11, 28, 10, tzinfo=timezone.utc)


def _app(s: Settings) -> TestClient:
    return TestClient(create_app(s, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY)))


def _upload(c: TestClient) -> str:
    up = c.post("/v1/training/datasets", headers=DATA).json()["upload_id"]
    for f in sorted(UPLOAD.glob("*.parquet")):
        assert c.put(f"/v1/training/datasets/{up}/files/{f.stem}", content=f.read_bytes(), headers=DATA).status_code == 200
    c.put(f"/v1/training/datasets/{up}/files/control_cases", content=(UPLOAD / "control_cases.json").read_bytes(),
          headers=DATA)
    return up


# ---------------------------------------------------------------------------
# Background commit
# ---------------------------------------------------------------------------


def test_commit_in_background_and_status(settings: Settings) -> None:
    with _app(settings) as c:
        up = _upload(c)
        st = c.get(f"/v1/training/datasets/{up}", headers=READ).json()
        assert st["status"] == "UPLOADING" and st["dataset_id"] is None
        assert st["files"]["payments"]["rows"] > 0 and st["files"]["payments"]["bytes"] > 0
        assert st["files"]["control_cases"]["file"] == "control_cases.json"

        r = c.post(f"/v1/training/datasets/{up}/commit", headers=DATA)
        assert r.status_code == 202, r.text
        assert r.json()["status"] == "COMMITTING" and r.json()["status_url"] == f"/v1/training/datasets/{up}"
        commits.wait(up, 60)
        st = c.get(f"/v1/training/datasets/{up}", headers=READ).json()
        assert st["status"] == "COMMITTED" and st["dataset_id"] == "ds_0001" and st["progress"] is None
        assert st["report"]["status"] == "COMMITTED" and st["started_at"] and st["finished_at"]
        assert st["files"]["payments"]["rows"] > 0  # dataset version files
        # repeated commit of the same upload: same version; synchronously: the previous response
        r = c.post(f"/v1/training/datasets/{up}/commit?wait=true", headers=DATA)
        assert r.status_code == 200 and r.json()["dataset_id"] == "ds_0001"
        assert c.get("/v1/training/datasets/up_9999", headers=READ).status_code == 404
        assert c.get(f"/v1/training/datasets/{up}").status_code == 401


def test_rejected_commit_in_background_is_failed_with_report(settings: Settings) -> None:
    with _app(settings) as c:
        up = c.post("/v1/training/datasets", headers=DATA).json()["upload_id"]
        c.put(f"/v1/training/datasets/{up}/files/customers", content=b"customer_id,customer_type\ncust_x,ALIEN\n",
              headers={**DATA, "Content-Type": "text/csv"})
        assert c.post(f"/v1/training/datasets/{up}/commit", headers=DATA).status_code == 202
        commits.wait(up, 60)
        st = c.get(f"/v1/training/datasets/{up}", headers=READ).json()
        assert st["status"] == "FAILED" and st["report"]["status"] == "REJECTED" and st["error"]
        assert st["dataset_id"] is None


def test_commit_busy_and_progress_visible(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    in_check = threading.Event()
    real = pipeline.upload_commit

    def slow(upload_id: str, s: Settings, **kw: Any):  # type: ignore[no-untyped-def]
        cb = kw["progress"]

        def gated(p):  # type: ignore[no-untyped-def]
            cb(p)
            if p.phase == "entities" and p.entities_done == 1:
                in_check.set()
                release.wait(30)

        return real(upload_id, s, **{**kw, "progress": gated})

    monkeypatch.setattr(pipeline, "upload_commit", slow)
    with _app(settings) as c:
        up = _upload(c)
        assert c.post(f"/v1/training/datasets/{up}/commit", headers=DATA).status_code == 202
        assert in_check.wait(30)
        st = c.get(f"/v1/training/datasets/{up}", headers=READ).json()
        assert st["status"] == "COMMITTING" and st["started_at"] and st["finished_at"] is None
        p = st["progress"]
        assert p["phase"] == "entities" and p["entity"] and p["entities_done"] == 1
        assert p["entities_total"] == len(list(UPLOAD.glob("*.parquet"))) and p["rows_done"] > 0
        r = c.post(f"/v1/training/datasets/{up}/commit", headers=DATA)
        assert r.status_code == 409 and r.json()["error"] == "commit_busy"
        assert c.post(f"/v1/training/datasets/{up}/commit?wait=true", headers=DATA).status_code == 409
        running = c.get("/v1/status", headers=READ).json()["running"]["commits"]
        assert [x["upload_id"] for x in running] == [up] and running[0]["progress"]["entities_done"] == 1
        release.set()
        commits.wait(up, 60)
        assert c.get(f"/v1/training/datasets/{up}", headers=READ).json()["status"] == "COMMITTED"
        assert c.get("/v1/status", headers=READ).json()["running"]["commits"] == []


def _dead_pid() -> int:
    pid = 999_999
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
        except PermissionError:
            pass
        pid -= 1


@pytest.mark.parametrize("owner", ["dead_pid", "same_pid_new_process", "other_host_stale"])
def test_commit_interrupted_by_restart_is_failed(settings: Settings, owner: str) -> None:
    with _app(settings) as c:
        up = _upload(c)
    now = datetime.now(timezone.utc)
    who, at = {
        "dead_pid": (f"{progress.HOST}:{_dead_pid()}:abc", now),
        "same_pid_new_process": (f"{progress.HOST}:{os.getpid()}:previous", now),
        "other_host_stale": ("other-host:1:x", now - timedelta(seconds=progress.STALE_AFTER_S + 5)),
    }[owner]
    st = DatasetCommitState(upload_id=up, status=DatasetCommitStatus.COMMITTING, started_at=at, updated_at=at,
                            owner=who)
    pipeline.storage(settings).state.set(progress.commit_key(up), st.model_dump(mode="json"))
    with _app(settings) as c:  # new service start
        view = c.get(f"/v1/training/datasets/{up}", headers=READ).json()
        assert view["status"] == "FAILED" and "interrupted" in view["error"] and view["dataset_id"] is None
        raw = pipeline.storage(settings).state.get(progress.commit_key(up))
        assert raw["status"] == "FAILED"  # rewritten at start, not only when shown
        # can be retried
        assert c.post(f"/v1/training/datasets/{up}/commit?wait=true", headers=DATA).status_code == 200
        assert c.get(f"/v1/training/datasets/{up}", headers=READ).json()["status"] == "COMMITTED"


def test_live_commit_of_other_host_is_not_failed(settings: Settings) -> None:
    with _app(settings) as c:
        up = _upload(c)
        now = datetime.now(timezone.utc)
        st = DatasetCommitState(upload_id=up, status=DatasetCommitStatus.COMMITTING, started_at=now,
                                updated_at=now, owner="other-host:1:x")
        pipeline.storage(settings).state.set(progress.commit_key(up), st.model_dump(mode="json"))
        assert c.get(f"/v1/training/datasets/{up}", headers=READ).json()["status"] == "COMMITTING"
        assert c.post(f"/v1/training/datasets/{up}/commit", headers=DATA).status_code == 409


# ---------------------------------------------------------------------------
# Training: steps, iterations, ETA
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _run() -> TrainingRun:
    return TrainingRun(run_id="tr_0001", status=TrainingRunStatus.RUNNING, dataset_id="ds_0001", created_at=T0)


def test_run_progress_eta_only_on_model_steps_and_throttled() -> None:
    saved: list[dict] = []
    clock = FakeClock()
    rp = progress.RunProgress(_run(), lambda r: saved.append(r.model_dump(mode="json")), clock=clock)
    with rp.step(TrainingStep.ACCOUNT_FEATURES):
        clock.t += 1.5
    p = rp.run.progress
    assert p.steps_done[0].step == TrainingStep.ACCOUNT_FEATURES and p.steps_done[0].duration_s == 1.5
    with rp.step(TrainingStep.THRESHOLDS):  # not a model training step: iterations without ETA
        rp.fit("fit", 1, 10)
        clock.t += 1
        for i in range(2, 9):
            rp.fit("fit", i, 10)
        assert p.eta_seconds is None and p.step_number == TRAINING_STEPS.index(TrainingStep.THRESHOLDS) + 1
    n0 = len(saved)
    with rp.step(TrainingStep.MULE):
        rp.fit("fit", 1, 101)
        assert p.eta_seconds is None  # speed not known yet
        for i in range(2, 102):
            clock.t += 0.1  # 0.1 s per iteration
            rp.fit("fit", i, 101)
            if i == 51:
                assert p.fit and p.fit.iteration == 51 and p.fit.iterations == 101
                assert p.eta_seconds == pytest.approx(5.0, abs=0.01)
        # new phase: speed measured afresh
        rp.fit("without:payee_mule_score", 1, 20)
        assert p.fit.phase == "without:payee_mule_score" and p.eta_seconds is None
    # 10 s of iterations → at most 10/2 + 1 progress records, plus step start and end
    assert len(saved) - n0 <= 2 + 6
    assert p.fit is None and p.eta_seconds is None
    assert [d.step for d in p.steps_done] == [TrainingStep.ACCOUNT_FEATURES, TrainingStep.THRESHOLDS, TrainingStep.MULE]
    assert rp.run.timings_s == {"features": 1.5, "thresholds": 1.0, "mule": pytest.approx(10.0)}


def test_short_error_hides_iban_and_secrets() -> None:
    e = ValueError("bad CY17002001280000001200527600 at postgresql://ti:hunter2@db/ti password=hunter2 " + "x" * 500)
    out = progress.short_error(e)
    assert out.startswith("ValueError: ") and len(out) <= progress.MAX_ERROR_CHARS
    assert "CY17002001280000001200527600" not in out and "hunter2" not in out


@pytest.fixture
def committed(settings: Settings) -> Settings:
    pipeline.run_commit(UPLOAD, settings, source="test")
    return settings


@pytest.mark.slow
def test_training_run_records_steps_and_iterations(committed: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(progress, "MIN_SAVE_INTERVAL_S", 0.0)
    snaps: list[TrainingRun] = []
    store = pipeline.storage(committed).training_runs
    real_save = store.save

    def spy(run: TrainingRun) -> None:
        snaps.append(run.model_copy(deep=True))
        real_save(run)

    monkeypatch.setattr(store, "save", spy)
    run = pipeline.run_training("ds_0001", committed, params=FAST)
    assert run.status == TrainingRunStatus.SUCCEEDED
    p = run.progress
    assert [d.step for d in p.steps_done] == list(TRAINING_STEPS)
    assert p.step is None and p.fit is None and p.eta_seconds is None and run.failed_step is None
    assert set(run.timings_s) >= {"features", "mule", "mule_oof", "fraud", "scam_type", "thresholds",
                                  "control_cases", "report"}
    steps_seen = [sn.progress.step for sn in snaps if sn.progress.step]
    assert [s for i, s in enumerate(steps_seen) if i == 0 or steps_seen[i - 1] != s] == list(TRAINING_STEPS)
    with_fit = [sn.progress for sn in snaps if sn.progress.fit is not None]
    assert with_fit and all(x.step in MODEL_TRAINING_STEPS for x in with_fit)
    assert {x.step for x in with_fit} >= {TrainingStep.MULE, TrainingStep.FRAUD, TrainingStep.SCAM_TYPE}
    assert any(x.eta_seconds is not None for x in with_fit)
    assert all(sn.progress.eta_seconds is None for sn in snaps if sn.progress.step not in MODEL_TRAINING_STEPS)
    assert all(x.fit.iterations == FAST.iterations for x in with_fit if x.fit.phase == "fit")


def test_failed_training_names_step_and_short_error(committed: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **kw: Any) -> None:
        raise ValueError("broken at CY17002001280000001200527600")

    monkeypatch.setattr(training, "train_fraud", boom)
    with pytest.raises(ValueError):
        pipeline.run_training("ds_0001", committed, params=FAST)
    run = pipeline.read_training_run("tr_0001", committed)
    assert run.status == TrainingRunStatus.FAILED and run.failed_step == TrainingStep.FRAUD
    assert run.error and "CY17002001280000001200527600" not in run.error and run.error.startswith("ValueError")
    assert [d.step for d in run.progress.steps_done] == list(TRAINING_STEPS[:4])
    assert run.progress.step is None


# ---------------------------------------------------------------------------
# GET /v1/training/runs and GET /v1/status
# ---------------------------------------------------------------------------


def _save_runs(s: Settings) -> None:
    store = pipeline.storage(s).training_runs
    for i, status in ((1, TrainingRunStatus.FAILED), (2, TrainingRunStatus.SUCCEEDED), (3, TrainingRunStatus.RUNNING)):
        r = TrainingRun(run_id=f"tr_{i:04d}", status=status, dataset_id="ds_0001", created_at=T0 + timedelta(hours=i))
        if status == TrainingRunStatus.RUNNING:  # run by this process: not aborted
            r.progress.step, r.progress.step_number, r.progress.eta_seconds = TrainingStep.FRAUD, 5, 42.0
            r.owner, r.heartbeat_at = progress.owner(), datetime.now(timezone.utc)
        else:
            r.finished_at = T0 + timedelta(hours=i, minutes=5)
        store.save(r)


def test_training_runs_list_newest_first_paged(committed: Settings) -> None:
    _save_runs(committed)
    with _app(committed) as c:
        r = c.get("/v1/training/runs?limit=2", headers=READ)
        assert r.status_code == 200
        body = r.json()
        assert [x["run_id"] for x in body["items"]] == ["tr_0003", "tr_0002"] and body["next_cursor"]
        nxt = c.get(f"/v1/training/runs?limit=2&cursor={body['next_cursor']}", headers=READ).json()
        assert [x["run_id"] for x in nxt["items"]] == ["tr_0001"] and nxt["next_cursor"] is None
        one = c.get("/v1/training/runs/tr_0003", headers=READ).json()
        assert one["progress"]["step"] == "FRAUD" and one["progress"]["eta_seconds"] == 42.0
        assert c.get("/v1/training/runs?limit=0", headers=READ).status_code == 422
        assert c.get("/v1/training/runs").status_code == 401


def test_status_summary(committed: Settings) -> None:
    with _app(committed) as c:
        empty = c.get("/v1/status", headers=READ).json()
        assert empty["running"] == {"commits": [], "training": []} and empty["last_training_run"] is None
        _save_runs(committed)
        st = c.get("/v1/status", headers=READ)
        assert st.status_code == 200
        b = st.json()
        assert [r["run_id"] for r in b["running"]["training"]] == ["tr_0003"]
        assert b["running"]["training"][0]["progress"]["step"] == "FRAUD"
        assert b["last_training_run"]["run_id"] == "tr_0002" and b["last_training_run"]["status"] == "SUCCEEDED"
        assert b["service_mode"]["mode"] == "SHADOW"
        assert b["models"]["ready"] is False and b["models"]["reason"]
        assert b["models"]["champions"] == {"fraud": None, "scam_type": None, "mule": None}
        assert b["last_dataset"]["dataset_id"] == "ds_0001" and b["last_dataset"]["rows"]["payments"] > 0
        assert c.get("/v1/status", headers=DATA).status_code == 200
        assert c.get("/v1/status").status_code == 401


def _stuck(s: Settings, run_id: str, status: TrainingRunStatus, owner: str | None,
           at: datetime | None) -> None:
    r = TrainingRun(run_id=run_id, status=status, dataset_id="ds_0001", created_at=T0, started_at=T0,
                    owner=owner, heartbeat_at=at)
    r.progress.step, r.progress.step_number = TrainingStep.MULE, 3
    pipeline.storage(s).training_runs.save(r)


@pytest.mark.parametrize("owner", ["dead_pid", "same_pid_new_process", "other_host_stale", "no_owner"])
def test_training_interrupted_by_restart_is_failed(committed: Settings, owner: str) -> None:
    now = datetime.now(timezone.utc)
    who, at = {
        "dead_pid": (f"{progress.HOST}:{_dead_pid()}:abc", now),
        "same_pid_new_process": (f"{progress.HOST}:{os.getpid()}:previous", now),
        "other_host_stale": ("other-host:1:x", now - timedelta(seconds=progress.STALE_AFTER_S + 5)),
        "no_owner": (None, None),  # record from before 1.3 (like tr_0002 on the test bench)
    }[owner]
    _stuck(committed, "tr_0001", TrainingRunStatus.RUNNING, who, at)
    with _app(committed) as c:  # new service start
        raw = pipeline.storage(committed).training_runs.get("tr_0001")  # rewritten at start
        assert raw.status == TrainingRunStatus.FAILED and raw.failed_step == TrainingStep.MULE
        assert raw.error == progress.TRAINING_INTERRUPTED and raw.finished_at and raw.finished_at >= now
        b = c.get("/v1/status", headers=READ).json()
        assert b["running"]["training"] == []
        last = b["last_training_run"]
        assert last["run_id"] == "tr_0001" and last["status"] == "FAILED" and last["failed_step"] == "MULE"
        assert "restarted" in last["error"]


def test_live_training_of_other_host_is_not_failed(committed: Settings) -> None:
    _stuck(committed, "tr_0001", TrainingRunStatus.RUNNING, "other-host:1:x", datetime.now(timezone.utc))
    _stuck(committed, "tr_0002", TrainingRunStatus.QUEUED, "other-host:1:x", datetime.now(timezone.utc))
    with _app(committed) as c:
        b = c.get("/v1/status", headers=READ).json()
        assert [r["run_id"] for r in b["running"]["training"]] == ["tr_0002", "tr_0001"]
        assert c.get("/v1/training/runs/tr_0001", headers=READ).json()["status"] == "RUNNING"
        assert pipeline.storage(committed).training_runs.get("tr_0002").status == TrainingRunStatus.QUEUED


def test_training_of_other_replica_failed_lazily_on_read(committed: Settings) -> None:
    """A replica stopped after our start: the run is set to FAILED on read, without a restart."""
    stale = datetime.now(timezone.utc) - timedelta(seconds=progress.STALE_AFTER_S + 5)
    with _app(committed) as c:
        for rid in ("tr_0001", "tr_0002", "tr_0003"):
            _stuck(committed, rid, TrainingRunStatus.RUNNING, "other-host:1:x", stale)
        assert c.get("/v1/training/runs/tr_0001", headers=READ).json()["status"] == "FAILED"
        items = c.get("/v1/training/runs", headers=READ).json()["items"]
        assert {x["run_id"]: x["status"] for x in items} == {"tr_0001": "FAILED", "tr_0002": "FAILED",
                                                              "tr_0003": "FAILED"}
        b = c.get("/v1/status", headers=READ).json()
        assert b["running"]["training"] == [] and b["last_training_run"]["run_id"] == "tr_0003"
        assert all(r.status == TrainingRunStatus.FAILED for r in pipeline.storage(committed).training_runs.list())
        # a record without an owner is not touched on read (only at start)
        _stuck(committed, "tr_0004", TrainingRunStatus.RUNNING, None, None)
        assert c.get("/v1/training/runs/tr_0004", headers=READ).json()["status"] == "RUNNING"


def test_new_training_not_blocked_by_interrupted_run(committed: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    _stuck(committed, "tr_0001", TrainingRunStatus.RUNNING, None, None)
    started: list[str] = []
    monkeypatch.setattr(pipeline, "run_training", lambda ds, s, **kw: started.append(kw["run_id"]))
    with _app(committed) as c:
        r = c.post("/v1/training/runs", json={}, headers=ADMIN)
        assert r.status_code == 202 and r.json()["run_id"] == "tr_0002"
        run = pipeline.storage(committed).training_runs.get("tr_0002")
        assert run.owner == progress.owner() and run.heartbeat_at is not None
        c.app.state.service.wait_training(5)
    assert started == ["tr_0002"]


def test_run_progress_heartbeat_while_step_is_silent() -> None:
    saved: list[TrainingRun] = []
    rp = progress.RunProgress(_run(), lambda r: saved.append(r.model_copy(deep=True)))
    assert rp.run.owner == progress.owner()
    rp.save()
    rp.start_heartbeat(interval=0.05)
    with rp.step(TrainingStep.ACCOUNT_FEATURES):
        n = len(saved)
        time.sleep(0.4)  # step without iterations: the heartbeat still writes
        assert len(saved) - n >= 3
        assert saved[-1].heartbeat_at and saved[-1].heartbeat_at > saved[n - 1].heartbeat_at
    rp.finish()
    n = len(saved)
    time.sleep(0.15)
    assert len(saved) == n  # no heartbeat after the end


def test_status_with_release(ready_client: TestClient) -> None:
    b = ready_client.get("/v1/status", headers=ADMIN).json()
    assert b["models"]["ready"] is True and b["models"]["reason"] is None
    assert all(b["models"]["champions"].values()) and b["models"]["decision_config_version"]


def test_status_is_read_only(committed: Settings) -> None:
    root = Path(committed.data_root)
    with _app(committed) as c:
        c.get("/v1/status", headers=READ)
        before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
        time.sleep(0.01)
        c.get("/v1/status", headers=READ)
        after = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert before == after
