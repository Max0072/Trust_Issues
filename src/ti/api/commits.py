"""Dataset commit from the API: in the background (202) or synchronously (``?wait=true``), and upload status.

Commit state lives in the service state store (key ``dataset_commit:<upload_id>``, files or Postgres),
so it survives a restart; COMMITTING left by a stopped process is shown and, at startup, rewritten
as FAILED (ti.api.progress). The CLI (`ti datasets commit`, `ti bootstrap`) bypasses this and takes the
old synchronous path; the outcome of its commit is visible in the upload's report.json.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

from ti import datasets
from ti.api import pipeline
from ti.api.pipeline import Settings
from ti.api.progress import (
    CommitBusy,
    CommitTracker,
    list_commit_states,
    read_commit_state,
    sweep_interrupted_commits,
)
from ti.contracts import (
    DatasetCommitState,
    DatasetCommitStatus,
    DatasetStatus,
    DatasetUploadStatus,
    ValidationReport,
    paths,
)

log = logging.getLogger("ti.api")

__all__ = ["CommitBusy", "commit", "running_commits", "sweep", "upload_status"]

_THREADS: dict[str, threading.Thread] = {}


def _state_store(s: Settings):  # type: ignore[no-untyped-def]
    return pipeline.storage(s).state


OnCommitted = Callable[[ValidationReport], None]
"""After the version is written, before status COMMITTED: Service rebuilds the engine for a SERVING version."""


def _run(tracker: CommitTracker, upload_id: str, s: Settings, source: str | None,
         on_committed: OnCommitted | None = None) -> ValidationReport:
    tracker.start_heartbeat()
    try:
        report = pipeline.upload_commit(upload_id, s, source=source, progress=tracker.on_progress)
    except datasets.DatasetRejected as exc:
        tracker.rejected(exc.report)
        raise
    except BaseException as exc:
        tracker.failed(exc)
        raise
    if on_committed is not None:
        try:
            on_committed(report)  # version already written; a failure here does not undo the commit
        except Exception:  # noqa: BLE001
            log.exception("post-commit processing %s failed", upload_id)
    tracker.succeeded(report)
    return report


def commit(upload_id: str, s: Settings, *, source: str | None = None,
           wait: bool = False, on_committed: OnCommitted | None = None) -> ValidationReport | DatasetCommitState:
    """``wait``: synchronous, the old response (report; rejection → DatasetRejected). Otherwise a background
    thread and state COMMITTING. A commit of this upload already running → CommitBusy (409); no such upload →
    FileNotFoundError. ``on_committed`` is called after the version is written and before status COMMITTED
    (SERVING: the engine already has the new history by the time the status becomes COMMITTED)."""
    pipeline._existing_upload(upload_id, s)
    tracker = CommitTracker(_state_store(s), upload_id)
    state = tracker.begin()
    if wait:
        return _run(tracker, upload_id, s, source, on_committed)

    def work() -> None:
        try:
            _run(tracker, upload_id, s, source, on_committed)
            log.info("commit %s finished", upload_id)
        except datasets.DatasetRejected:
            log.info("commit %s: data rejected by checks", upload_id)
        except Exception as exc:  # noqa: BLE001 - the outcome is already written to state
            log.warning("commit %s failed: %s", upload_id, type(exc).__name__)

    th = threading.Thread(target=work, name=f"commit-{upload_id}", daemon=True)
    _THREADS[upload_id] = th
    th.start()
    return state


def wait(upload_id: str, timeout: float | None = None) -> None:
    """Wait for this process's background commit (tests)."""
    th = _THREADS.get(upload_id)
    if th is not None:
        th.join(timeout)


def upload_status(upload_id: str, s: Settings) -> DatasetUploadStatus:
    """GET /v1/training/datasets/{upload_id} and /v1/serving/datasets/{upload_id}: state, files, check progress, outcome."""
    d = pipeline._existing_upload(upload_id, s)
    st = read_commit_state(_state_store(s), upload_id)
    report = datasets.read_upload_report(d)
    times: dict = {"started_at": st.started_at, "finished_at": st.finished_at} if st is not None else {}
    times["purpose"] = datasets.upload_purpose(d)
    if st is not None and st.status == DatasetCommitStatus.COMMITTING:
        return DatasetUploadStatus(upload_id=upload_id, status=st.status, files=datasets.upload_files(d),
                                   progress=st.progress, **times)
    if report is not None:  # the check outcome on disk is the source of truth for a finished commit
        if report.status == DatasetStatus.COMMITTED and report.dataset_id:
            ds_dir = paths.dataset_dir(report.dataset_id, s.data_root)
            files = datasets.dataset_files(ds_dir) if ds_dir.is_dir() else {}
            return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.COMMITTED, files=files,
                                       dataset_id=report.dataset_id, report=report, **times)
        return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.FAILED,
                                   files=datasets.upload_files(d), report=report,
                                   error=(st.error if st is not None and st.error else
                                          "data rejected by checks: errors are in report"), **times)
    if st is not None:  # FAILED without a report: interrupted or internal error
        return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.FAILED,
                                   files=datasets.upload_files(d), error=st.error, **times)
    return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.UPLOADING,
                               files=datasets.upload_files(d), purpose=times["purpose"])


def running_commits(s: Settings) -> list[DatasetCommitState]:
    return [c for c in list_commit_states(_state_store(s)) if c.status == DatasetCommitStatus.COMMITTING]


def sweep(s: Settings) -> list[str]:
    """At service startup: interrupted COMMITTING → FAILED. A failure does not block startup."""
    try:
        fixed = sweep_interrupted_commits(_state_store(s))
    except Exception:  # noqa: BLE001
        log.exception("dataset commit states not checked")
        return []
    if fixed:
        log.warning("interrupted commits marked FAILED: %s", ", ".join(fixed))
    return fixed
