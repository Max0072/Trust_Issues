"""Фиксация датасета из API: в фоне (202) или синхронно (``?wait=true``), и статус загрузки.

Состояние фиксации — в хранилище состояния сервиса (ключ ``dataset_commit:<upload_id>``, файлы или Postgres),
поэтому переживает перезапуск; COMMITTING остановившегося процесса показывается и при старте
переписывается как FAILED (ti.api.progress). CLI (`ti datasets commit`, `ti bootstrap`) идёт мимо — прежним
синхронным путём; итог его commit виден по report.json загрузки.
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
"""После записи версии, до статуса COMMITTED: Service пересобирает движок для SERVING-версии."""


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
            on_committed(report)  # версия уже записана; сбой здесь commit не отменяет
        except Exception:  # noqa: BLE001
            log.exception("обработка после commit %s не выполнена", upload_id)
    tracker.succeeded(report)
    return report


def commit(upload_id: str, s: Settings, *, source: str | None = None,
           wait: bool = False, on_committed: OnCommitted | None = None) -> ValidationReport | DatasetCommitState:
    """``wait`` — синхронно, прежний ответ (отчёт; отказ → DatasetRejected). Иначе — фоновый поток и
    состояние COMMITTING. Commit этой загрузки уже идёт → CommitBusy (409); загрузки нет → FileNotFoundError.
    ``on_committed`` вызывается после записи версии и до статуса COMMITTED (SERVING: движок уже с новой
    историей, когда статус стал COMMITTED)."""
    pipeline._existing_upload(upload_id, s)
    tracker = CommitTracker(_state_store(s), upload_id)
    state = tracker.begin()
    if wait:
        return _run(tracker, upload_id, s, source, on_committed)

    def work() -> None:
        try:
            _run(tracker, upload_id, s, source, on_committed)
            log.info("commit %s завершён", upload_id)
        except datasets.DatasetRejected:
            log.info("commit %s: данные отклонены проверками", upload_id)
        except Exception as exc:  # noqa: BLE001 - итог уже записан в состояние
            log.warning("commit %s не выполнен: %s", upload_id, type(exc).__name__)

    th = threading.Thread(target=work, name=f"commit-{upload_id}", daemon=True)
    _THREADS[upload_id] = th
    th.start()
    return state


def wait(upload_id: str, timeout: float | None = None) -> None:
    """Дождаться фонового commit этого процесса (тесты)."""
    th = _THREADS.get(upload_id)
    if th is not None:
        th.join(timeout)


def upload_status(upload_id: str, s: Settings) -> DatasetUploadStatus:
    """GET /v1/training/datasets/{upload_id} и /v1/serving/datasets/{upload_id}: состояние, файлы, ход проверки, итог."""
    d = pipeline._existing_upload(upload_id, s)
    st = read_commit_state(_state_store(s), upload_id)
    report = datasets.read_upload_report(d)
    times: dict = {"started_at": st.started_at, "finished_at": st.finished_at} if st is not None else {}
    times["purpose"] = datasets.upload_purpose(d)
    if st is not None and st.status == DatasetCommitStatus.COMMITTING:
        return DatasetUploadStatus(upload_id=upload_id, status=st.status, files=datasets.upload_files(d),
                                   progress=st.progress, **times)
    if report is not None:  # итог проверки на диске — источник истины для завершённого commit
        if report.status == DatasetStatus.COMMITTED and report.dataset_id:
            ds_dir = paths.dataset_dir(report.dataset_id, s.data_root)
            files = datasets.dataset_files(ds_dir) if ds_dir.is_dir() else {}
            return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.COMMITTED, files=files,
                                       dataset_id=report.dataset_id, report=report, **times)
        return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.FAILED,
                                   files=datasets.upload_files(d), report=report,
                                   error=(st.error if st is not None and st.error else
                                          "данные отклонены проверками: ошибки — в report"), **times)
    if st is not None:  # FAILED без отчёта: прерван или внутренняя ошибка
        return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.FAILED,
                                   files=datasets.upload_files(d), error=st.error, **times)
    return DatasetUploadStatus(upload_id=upload_id, status=DatasetCommitStatus.UPLOADING,
                               files=datasets.upload_files(d), purpose=times["purpose"])


def running_commits(s: Settings) -> list[DatasetCommitState]:
    return [c for c in list_commit_states(_state_store(s)) if c.status == DatasetCommitStatus.COMMITTING]


def sweep(s: Settings) -> list[str]:
    """При старте сервиса: прерванные COMMITTING → FAILED. Сбой не мешает старту."""
    try:
        fixed = sweep_interrupted_commits(_state_store(s))
    except Exception:  # noqa: BLE001
        log.exception("состояния фиксации датасетов не проверены")
        return []
    if fixed:
        log.warning("прерванные commit отмечены FAILED: %s", ", ".join(fixed))
    return fixed
