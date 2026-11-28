"""Ход долгих операций для API: шаги и итерации запуска обучения, состояние фиксации датасета.

Модули (ti.training, ti.datasets) сообщают ход через обратные вызовы из ti.contracts и сами ничего не
пишут; здесь он собирается и пишется в хранилища слоя сборки (запуски обучения, состояние сервиса) —
не чаще раза в :data:`MIN_SAVE_INTERVAL_S` на итерациях, чтобы не замедлять обучение и проверку.
Работает одинаково на файлах и на Postgres: только через протоколы ``ti.contracts.storage``.
"""

from __future__ import annotations

import os
import re
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator

from ti.contracts import (
    MODEL_TRAINING_STEPS,
    TRAINING_STEPS,
    CommitProgress,
    DatasetCommitState,
    DatasetCommitStatus,
    ModelFitProgress,
    ServiceStateStore,
    TrainingRun,
    TrainingStep,
    TrainingStepTiming,
    ValidationReport,
)

MIN_SAVE_INTERVAL_S = 2.0
"""Запись хода итераций (CatBoost, проверка сущностей) в хранилище — не чаще."""
ETA_MIN_ITERATIONS = 3
"""ETA считается, когда пройдено столько итераций текущего обучения (раньше скорость не известна)."""

TIMING_KEYS: dict[TrainingStep, str] = {
    TrainingStep.ACCOUNT_FEATURES: "features",
    TrainingStep.PAYMENT_FEATURES: "features",
    TrainingStep.MULE: "mule",
    TrainingStep.MULE_SCORES: "mule_oof",
    TrainingStep.FRAUD: "fraud",
    TrainingStep.SCAM_TYPE: "scam_type",
    TrainingStep.THRESHOLDS: "thresholds",
    TrainingStep.CONTROL_CASES: "control_cases",
    TrainingStep.REPORT: "report",
}
"""Шаг → ключ ``TrainingRun.timings_s`` (прежние имена; признаки счетов и платежей — вместе)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Краткая ошибка без персональных данных и секретов
# ---------------------------------------------------------------------------

_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}\b")
_URL_CREDS = re.compile(r"(\b[a-z][a-z0-9+.\-]*://)[^\s/@]+@")
_SECRET_KV = re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key)\s*[=:]\s*\S+")
MAX_ERROR_CHARS = 300


def short_error(exc: BaseException) -> str:
    """``Тип: сообщение`` в одну строку, не длиннее MAX_ERROR_CHARS; IBAN, учётные данные в URL и
    значения вида ``password=…`` вырезаны."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    text = _IBAN.sub("[IBAN]", text)
    text = _URL_CREDS.sub(r"\1***@", text)
    text = _SECRET_KV.sub(lambda m: f"{m.group(1)}=***", text)
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 1] + "…"


# ---------------------------------------------------------------------------
# Запуск обучения: шаги, итерации CatBoost, ETA
# ---------------------------------------------------------------------------


class RunProgress:
    """Ход запуска обучения поверх ``save`` (``TrainingRunStore.save``). Все записи запуска идут через
    :meth:`save`; :meth:`fit` — callback итераций CatBoost (ti.contracts.FitProgressCallback), пишет не
    чаще MIN_SAVE_INTERVAL_S."""

    def __init__(self, run: TrainingRun, save: Callable[[TrainingRun], None], *,
                 clock: Callable[[], float] = time.monotonic, now: Callable[[], datetime] = _now) -> None:
        self.run, self._save, self._clock, self._now = run, save, clock, now
        self._lock = threading.Lock()
        self._last_save = float("-inf")
        self._fit_key: tuple[str, int] | None = None
        self._fit_t0 = 0.0
        self._fit_i0 = 0

    def save(self) -> None:
        with self._lock:
            self.run.progress.updated_at = self._now()
            self._save(self.run)
            self._last_save = self._clock()

    @contextmanager
    def step(self, step: TrainingStep) -> Iterator[None]:
        p = self.run.progress
        started, t0 = self._now(), self._clock()
        p.step, p.step_number, p.step_started_at = step, TRAINING_STEPS.index(step) + 1, started
        p.fit, p.eta_seconds, self._fit_key = None, None, None
        self.save()
        try:
            yield
        except BaseException:
            self.run.failed_step = step
            raise
        else:
            dur = round(self._clock() - t0, 3)
            p.steps_done.append(TrainingStepTiming(step=step, started_at=started, finished_at=self._now(),
                                                   duration_s=dur))
            key = TIMING_KEYS[step]
            self.run.timings_s[key] = round(self.run.timings_s.get(key, 0.0) + dur, 3)
        finally:
            p.fit, p.eta_seconds = None, None

    def finish(self) -> None:
        """Запуск закончился (успех или сбой): текущего шага больше нет."""
        p = self.run.progress
        p.step, p.step_number, p.step_started_at, p.fit, p.eta_seconds = None, None, None, None, None

    def fit(self, phase: str, iteration: int, iterations: int) -> None:
        """Итерация CatBoost. ETA — по скорости итераций текущего обучения, только на шагах обучения моделей."""
        p = self.run.progress
        now_m = self._clock()
        key = (phase, iterations)
        if self._fit_key != key or p.fit is None or iteration < p.fit.iteration:
            self._fit_key, self._fit_t0, self._fit_i0 = key, now_m, iteration
            p.fit = ModelFitProgress(phase=phase, iteration=iteration, iterations=iterations, started_at=self._now())
        else:
            p.fit.iteration = iteration
        done = iteration - self._fit_i0
        if p.step in MODEL_TRAINING_STEPS and done >= ETA_MIN_ITERATIONS and now_m > self._fit_t0:
            rate = (now_m - self._fit_t0) / done
            p.eta_seconds = round(max(iterations - iteration, 0) * rate, 1)
        else:
            p.eta_seconds = None
        if now_m - self._last_save >= MIN_SAVE_INTERVAL_S:
            try:
                self.save()
            except Exception:  # noqa: BLE001 - ход не должен ронять обучение; следующая запись повторит
                pass


# ---------------------------------------------------------------------------
# Фиксация датасета: состояние в хранилище состояния сервиса
# ---------------------------------------------------------------------------

COMMIT_KEY_PREFIX = "dataset_commit:"
HOST = socket.gethostname()[:64]
INSTANCE = uuid.uuid4().hex[:12]
STALE_AFTER_S = 120.0
"""COMMITTING без пульса дольше — процесс, который вёл commit, считается остановившимся."""
HEARTBEAT_S = 10.0
INTERRUPTED = ("commit прерван: процесс сервиса остановился во время проверки (перезапуск или сбой); "
               "загрузка не изменена — повторите POST /v1/datasets/{upload_id}/commit")


def owner() -> str:
    return f"{HOST}:{os.getpid()}:{INSTANCE}"


def commit_key(upload_id: str) -> str:
    return COMMIT_KEY_PREFIX + upload_id


class CommitBusy(Exception):
    """Commit этой загрузки уже идёт (HTTP 409)."""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def owner_gone(st: DatasetCommitState, now: datetime | None = None) -> bool:
    """COMMITTING, но процесса-владельца нет: на этом хосте — процесс не жив (или это новый процесс с тем же
    pid); иначе — нет пульса дольше STALE_AFTER_S."""
    if st.status != DatasetCommitStatus.COMMITTING:
        return False
    host, _, rest = st.owner.partition(":")
    pid_s, _, inst = rest.partition(":")
    if host == HOST and pid_s.isdigit():
        if inst == INSTANCE:
            return False
        if int(pid_s) == os.getpid() or not _pid_alive(int(pid_s)):
            return True
    return ((now or _now()) - st.updated_at).total_seconds() > STALE_AFTER_S


def _interrupted(st: DatasetCommitState) -> DatasetCommitState:
    t = _now()
    return st.model_copy(update={"status": DatasetCommitStatus.FAILED, "finished_at": t, "updated_at": t,
                                 "progress": None, "error": INTERRUPTED.format(upload_id=st.upload_id)})


def read_commit_state(store: ServiceStateStore, upload_id: str) -> DatasetCommitState | None:
    """Состояние фиксации; COMMITTING умершего процесса показывается как FAILED (запись не меняется)."""
    raw = store.get(commit_key(upload_id))
    if raw is None:
        return None
    st = DatasetCommitState.model_validate(raw)
    return _interrupted(st) if owner_gone(st) else st


def list_commit_states(store: ServiceStateStore) -> list[DatasetCommitState]:
    out = []
    for key, raw in store.items().items():
        if key.startswith(COMMIT_KEY_PREFIX):
            st = DatasetCommitState.model_validate(raw)
            out.append(_interrupted(st) if owner_gone(st) else st)
    return sorted(out, key=lambda s: s.upload_id)


def sweep_interrupted_commits(store: ServiceStateStore) -> list[str]:
    """При старте: COMMITTING остановившихся процессов → FAILED с понятной причиной."""
    fixed = []
    for key, raw in store.items().items():
        if not key.startswith(COMMIT_KEY_PREFIX):
            continue
        st = DatasetCommitState.model_validate(raw)
        if owner_gone(st):
            store.set(key, _interrupted(st).model_dump(mode="json"))
            fixed.append(st.upload_id)
    return fixed


_COMMIT_LOCK = threading.Lock()


class CommitTracker:
    """Состояние одной фиксации: COMMITTING → COMMITTED | FAILED, ход проверки и пульс."""

    def __init__(self, store: ServiceStateStore, upload_id: str, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store, self.upload_id, self._clock = store, upload_id, clock
        self._lock = threading.Lock()
        self._last_save = float("-inf")
        self._stop = threading.Event()
        self._beat: threading.Thread | None = None
        self.state: DatasetCommitState | None = None

    def begin(self) -> DatasetCommitState:
        """COMMITTING; уже идёт (живой процесс) → CommitBusy."""
        with _COMMIT_LOCK:
            cur = read_commit_state(self.store, self.upload_id)
            if cur is not None and cur.status == DatasetCommitStatus.COMMITTING:
                raise CommitBusy(f"commit загрузки {self.upload_id} уже идёт (с {cur.started_at.isoformat()})")
            t = _now()
            self.state = DatasetCommitState(upload_id=self.upload_id, status=DatasetCommitStatus.COMMITTING,
                                            started_at=t, updated_at=t, owner=owner())
            self._write()
        return self.state

    def start_heartbeat(self) -> None:
        def beat() -> None:
            while not self._stop.wait(HEARTBEAT_S):
                try:
                    self.save()
                except Exception:  # noqa: BLE001 - пульс повторится
                    pass

        self._beat = threading.Thread(target=beat, name=f"commit-beat-{self.upload_id}", daemon=True)
        self._beat.start()

    def _write(self) -> None:
        assert self.state is not None
        self.store.set(commit_key(self.upload_id), self.state.model_dump(mode="json"))
        self._last_save = self._clock()

    def save(self) -> None:
        with self._lock:
            if self.state is None or self.state.status != DatasetCommitStatus.COMMITTING:
                return
            self.state.updated_at = _now()
            self._write()

    def on_progress(self, progress: CommitProgress) -> None:
        """ti.contracts.CommitProgressCallback: смена фазы или сущности (их единицы) пишется сразу, прочее —
        не чаще MIN_SAVE_INTERVAL_S."""
        assert self.state is not None
        prev = self.state.progress
        self.state.progress = progress
        changed = prev is None or (prev.phase, prev.entity) != (progress.phase, progress.entity)
        if changed or self._clock() - self._last_save >= MIN_SAVE_INTERVAL_S:
            self.save()

    def _finish(self, **update: Any) -> DatasetCommitState:
        self._stop.set()
        with self._lock:
            assert self.state is not None
            t = _now()
            self.state = self.state.model_copy(update={"finished_at": t, "updated_at": t, "progress": None, **update})
            self._write()
        if self._beat is not None and self._beat is not threading.current_thread():
            self._beat.join(1.0)
        return self.state

    def succeeded(self, report: ValidationReport) -> DatasetCommitState:
        return self._finish(status=DatasetCommitStatus.COMMITTED, dataset_id=report.dataset_id, report=report)

    def rejected(self, report: ValidationReport) -> DatasetCommitState:
        return self._finish(status=DatasetCommitStatus.FAILED, report=report,
                            error="данные отклонены проверками: ошибки — в report")

    def failed(self, exc: BaseException) -> DatasetCommitState:
        return self._finish(status=DatasetCommitStatus.FAILED, error=short_error(exc))
