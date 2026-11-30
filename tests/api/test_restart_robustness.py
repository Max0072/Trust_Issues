"""Restart and corrupt records: atomic writes of training runs, a corrupt file does not bring down /v1/status or sweep,
TI_SINGLE_INSTANCE - a run interrupted by another process is marked FAILED right at startup."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from ti.api import pipeline, progress
from ti.api.pipeline import Settings
from ti.api.routes import monitoring as R
from ti.contracts import DatasetCommitState, DatasetCommitStatus, TrainingRun, TrainingRunStatus, paths
from ti.storage.files import FileTrainingRuns

from .conftest import DATA
from .test_progress_api import READ, T0, _app, _stuck, _upload, committed  # noqa: F401 - fixture


def _run(run_id: str, status: TrainingRunStatus = TrainingRunStatus.SUCCEEDED) -> TrainingRun:
    return TrainingRun(run_id=run_id, status=status, dataset_id="ds_0001", created_at=T0)


def test_training_run_write_is_atomic(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = FileTrainingRuns(tmp_path)
    store.save(_run("tr_0001"))
    target = paths.training_run_path("tr_0001", store.root)
    before = target.read_text()

    def boom(*a, **k):  # type: ignore[no-untyped-def]
        raise OSError("disk full")

    monkeypatch.setattr("ti.storage._common.os.replace", boom)
    with pytest.raises(OSError):
        store.save(_run("tr_0001", TrainingRunStatus.FAILED))
    assert target.read_text() == before  # the previous record is intact, not empty or half-written
    assert [p.name for p in store.dir.iterdir() if p.name.endswith(".tmp")] == []


def test_corrupt_run_file_skipped_in_list_and_page(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    store = FileTrainingRuns(tmp_path)
    store.save(_run("tr_0001"))
    store.save(_run("tr_0003"))
    paths.training_run_path("tr_0002", store.root).write_text("")  # killed in the middle of the old non-atomic write
    paths.training_run_path("tr_0004", store.root).write_text('{"schema_version": "1.')
    assert [r.run_id for r in store.list()] == ["tr_0001", "tr_0003"]
    page = store.page(descending=True, limit=2)
    assert [r.run_id for r in page.items] == ["tr_0003"] and page.next_cursor == "2"
    assert [r.run_id for r in store.page(descending=True, cursor="2", limit=2).items] == ["tr_0001"]
    assert "tr_0002" in caplog.text and "tr_0004" in caplog.text
    with pytest.raises(json.JSONDecodeError):
        store.get("tr_0002")


def test_status_and_sweep_survive_corrupt_run_file(committed: Settings) -> None:  # noqa: F811
    _stuck(committed, "tr_0001", TrainingRunStatus.RUNNING, None, None)
    bad = paths.training_run_path("tr_0002", committed.data_root)
    bad.write_text("")
    with _app(committed) as c:  # sweep at startup does not fail on the corrupt file
        assert pipeline.storage(committed).training_runs.get("tr_0001").status == TrainingRunStatus.FAILED
        st = c.get("/v1/status", headers=READ)
        assert st.status_code == 200 and st.json()["last_training_run"]["run_id"] == "tr_0001"
        assert c.get("/v1/training/runs", headers=READ).status_code == 200


def test_quality_trigger_not_allowed_when_run_unreadable(committed: Settings) -> None:  # noqa: F811
    with _app(committed) as c:
        svc = c.app.state.service
        now = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
        lt = {"champion": "fraud-0001", "run_id": "tr_0042", "at": now.isoformat()}
        assert R._quality_allowed(svc, lt, "fraud-0001", now) is True  # no run -> did not happen
        bad = paths.training_run_path("tr_0042", committed.data_root)
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text("")
        assert R._quality_allowed(svc, lt, "fraud-0001", now) is False  # unreadable -> do not start


# ---------------------------------------------------------------------------
# TI_SINGLE_INSTANCE
# ---------------------------------------------------------------------------

LIVE_OTHER = "old-container:1:x"  # another hostname, fresh heartbeat - without the setting we would wait STALE_AFTER_S


@pytest.mark.parametrize("single", [False, True])
def test_single_instance_fails_fresh_foreign_work_at_start(committed: Settings, single: bool,  # noqa: F811
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    if single:
        monkeypatch.setenv(progress.SINGLE_INSTANCE_ENV, "1")
    else:
        monkeypatch.delenv(progress.SINGLE_INSTANCE_ENV, raising=False)
    now = datetime.now(timezone.utc)
    _stuck(committed, "tr_0001", TrainingRunStatus.RUNNING, LIVE_OTHER, now)
    with _app(committed) as c:
        up = _upload(c)
    st = DatasetCommitState(upload_id=up, status=DatasetCommitStatus.COMMITTING, started_at=now, updated_at=now,
                            owner=LIVE_OTHER)
    pipeline.storage(committed).state.set(progress.commit_key(up), st.model_dump(mode="json"))

    with _app(committed) as c:  # new container
        run = pipeline.storage(committed).training_runs.get("tr_0001")
        commit = c.get(f"/v1/training/datasets/{up}", headers=READ).json()
        code = c.post(f"/v1/training/datasets/{up}/commit", headers=DATA).status_code
    if single:
        assert run.status == TrainingRunStatus.FAILED and run.error == progress.TRAINING_INTERRUPTED
        assert commit["status"] == "FAILED" and "interrupted" in commit["error"]
        assert code != 409
    else:
        assert run.status == TrainingRunStatus.RUNNING
        assert commit["status"] == "COMMITTING" and code == 409


def test_single_instance_sweep_keeps_own_work() -> None:
    class Mem:
        def __init__(self, runs: list[TrainingRun]) -> None:
            self.runs = {r.run_id: r for r in runs}

        def list(self) -> list[TrainingRun]:
            return list(self.runs.values())

        def save(self, r: TrainingRun) -> None:
            self.runs[r.run_id] = r

    mine = _run("tr_0001", TrainingRunStatus.RUNNING).model_copy(update={"owner": progress.owner()})
    other = _run("tr_0002", TrainingRunStatus.QUEUED).model_copy(update={"owner": LIVE_OTHER,
                                                                         "heartbeat_at": datetime.now(timezone.utc)})
    done = _run("tr_0003").model_copy(update={"owner": LIVE_OTHER})
    store = Mem([mine, other, done])
    assert progress.sweep_interrupted_runs(store, single=False) == []  # type: ignore[arg-type]
    assert progress.sweep_interrupted_runs(store, single=True) == ["tr_0002"]  # type: ignore[arg-type]
    assert store.runs["tr_0001"].status == TrainingRunStatus.RUNNING
    assert store.runs["tr_0003"].status == TrainingRunStatus.SUCCEEDED


@pytest.mark.parametrize("value,expected", [("", False), ("0", False), ("1", True), ("true", True)])
def test_single_instance_env(monkeypatch: pytest.MonkeyPatch, value: str, expected: bool) -> None:
    monkeypatch.setenv(progress.SINGLE_INSTANCE_ENV, value)
    assert progress.single_instance() is expected
