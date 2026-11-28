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
    TrainingRunStatus,
    TrainingRunStore,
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
        self._beat: Heartbeat | None = None
        run.owner = owner()

    def save(self) -> None:
        with self._lock:
            t = self._now()
            self.run.progress.updated_at = self.run.heartbeat_at = t
            self._save(self.run)
            self._last_save = self._clock()

    def start_heartbeat(self, interval: float | None = None) -> None:
        """Пульс владельца: запись запуска не реже раза в ``interval``, пока он не закончился (:meth:`finish`) —
        иначе долгий шаг без итераций (признаки, пороги) выглядел бы как остановившийся процесс."""
        interval = HEARTBEAT_S if interval is None else interval

        def beat() -> None:
            if self._clock() - self._last_save >= interval * 0.9:
                self.save()

        self._beat = Heartbeat(beat, f"train-beat-{self.run.run_id}", interval).start()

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
        """Запуск закончился (успех или сбой): текущего шага больше нет, пульс остановлен."""
        if self._beat is not None:
            self._beat.stop()
            self._beat = None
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
               "загрузка не изменена — повторите commit по адресу её контура: "
               "POST /v1/training/datasets/{upload_id}/commit или /v1/serving/datasets/{upload_id}/commit")


SINGLE_INSTANCE_ENV = "TI_SINGLE_INSTANCE"
"""``1`` — сервис всегда один процесс на TI_DATA_DIR / TI_DATABASE_URL (один контейнер, один воркер): sweep при
старте сразу помечает FAILED всё активное чужого владельца, не дожидаясь STALE_AFTER_S (после пересоздания
контейнера hostname новый, и правило «pid не жив» не применимо). С несколькими процессами не включать."""


def single_instance() -> bool:
    return os.environ.get(SINGLE_INSTANCE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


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
    return process_gone(st.owner, st.updated_at, now)


def process_gone(owner_id: str, updated_at: datetime | None, now: datetime | None = None) -> bool:
    """Процесса ``owner_id`` (host:pid:instance) нет: на этом хосте — pid не жив (или это новый процесс с тем же
    pid); иначе — последней записи ``updated_at`` больше STALE_AFTER_S."""
    host, _, rest = owner_id.partition(":")
    pid_s, _, inst = rest.partition(":")
    if host == HOST and pid_s.isdigit():
        if inst == INSTANCE:
            return False
        if int(pid_s) == os.getpid() or not _pid_alive(int(pid_s)):
            return True
    if updated_at is None:
        return True
    return ((now or _now()) - updated_at).total_seconds() > STALE_AFTER_S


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


def sweep_interrupted_commits(store: ServiceStateStore, *, single: bool | None = None) -> list[str]:
    """При старте: COMMITTING остановившихся процессов → FAILED с понятной причиной. При ``single``
    (по умолчанию — :func:`single_instance`) — всякий COMMITTING не этого процесса."""
    single = single_instance() if single is None else single
    me = owner()
    fixed = []
    for key, raw in store.items().items():
        if not key.startswith(COMMIT_KEY_PREFIX):
            continue
        st = DatasetCommitState.model_validate(raw)
        stale = st.status == DatasetCommitStatus.COMMITTING and st.owner != me if single else owner_gone(st)
        if stale:
            store.set(key, _interrupted(st).model_dump(mode="json"))
            fixed.append(st.upload_id)
    return fixed


# ---------------------------------------------------------------------------
# Запуск обучения: владелец и пульс, оборванные запуски
# ---------------------------------------------------------------------------

TRAINING_INTERRUPTED = "сервис перезапущен во время обучения: процесс, который вёл запуск, остановился"
"""error оборванного запуска; шаг, на котором оборвалось, — в failed_step."""


def _run_active(run: TrainingRun) -> bool:
    return run.status in (TrainingRunStatus.QUEUED, TrainingRunStatus.RUNNING)


def run_owner_gone(run: TrainingRun, now: datetime | None = None, *, ownerless: bool = False) -> bool:
    """QUEUED/RUNNING, но процесса-владельца нет (правило :func:`process_gone`). Запись без владельца (до 1.3)
    считается оборванной только при ``ownerless`` (sweep при старте): при чтении её не трогаем."""
    if not _run_active(run):
        return False
    if run.owner is None:
        return ownerless
    return process_gone(run.owner, run.heartbeat_at or run.progress.updated_at, now)


def interrupted_run(run: TrainingRun) -> TrainingRun:
    """Копия оборванного запуска в FAILED: причина, шаг (``failed_step``), ``finished_at`` — время обнаружения."""
    p = run.progress
    step = run.failed_step or p.step
    progress = p.model_copy(update={"step": None, "step_number": None, "step_started_at": None, "fit": None,
                                    "eta_seconds": None})
    return run.model_copy(update={"status": TrainingRunStatus.FAILED, "finished_at": _now(), "failed_step": step,
                                  "error": TRAINING_INTERRUPTED, "progress": progress})


def resolve_run(store: TrainingRunStore, run: TrainingRun) -> TrainingRun:
    """Ленивое правило при чтении: запуск без живого владельца переписывается FAILED (сбой записи — всё равно
    показывается FAILED; запишет следующий читатель или sweep при старте)."""
    if not run_owner_gone(run):
        return run
    failed = interrupted_run(run)
    try:
        store.save(failed)
    except Exception:  # noqa: BLE001 - чтение не должно падать из-за записи
        pass
    return failed


def sweep_interrupted_runs(store: TrainingRunStore, *, single: bool | None = None) -> list[str]:
    """При старте: QUEUED/RUNNING без живого владельца и записи без владельца → FAILED. При ``single``
    (по умолчанию — :func:`single_instance`) — всякий QUEUED/RUNNING не этого процесса."""
    single = single_instance() if single is None else single
    me = owner()
    fixed = []
    for run in store.list():
        stale = _run_active(run) and run.owner != me if single else run_owner_gone(run, ownerless=True)
        if stale:
            store.save(interrupted_run(run))
            fixed.append(run.run_id)
    return fixed


class Heartbeat:
    """Фоновый пульс: ``beat()`` раз в HEARTBEAT_S, пока не остановлен."""

    def __init__(self, beat: Callable[[], None], name: str, interval: float = HEARTBEAT_S) -> None:
        self._beat, self._interval = beat, interval
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name=name, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._beat()
            except Exception:  # noqa: BLE001 - пульс повторится
                pass

    def start(self) -> Heartbeat:
        self._th.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._th.is_alive() and self._th is not threading.current_thread():
            self._th.join(1.0)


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
