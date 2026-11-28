"""Состояние процесса HTTP-сервиса: ключи доступа, текущий DecisionEngine, фоновое обучение."""

from __future__ import annotations

import hmac
import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from ti import watchlist as watchlist_pkg
from ti.api import pipeline
from ti.api.pipeline import (
    DecisionEngine,
    DecisionMemory,
    OutcomeKind,
    OutcomeLog,
    OutcomeResult,
    ReleaseChange,
    Settings,
)
from ti.contracts import DecisionMode, ModelName, ServiceModeState, TrainingParams, TrainingRun, paths
from ti.storage import Storage

log = logging.getLogger("ti.api")

READ_KEY_ENV = "TI_READ_KEY"
DATA_KEY_ENV = "TI_DATA_KEY"
ADMIN_KEY_ENV = "TI_ADMIN_KEY"
ALLOW_NO_AUTH_ENV = "TI_ALLOW_NO_AUTH"

Scope = Literal["read", "data", "admin"]
SCOPE_RANK: dict[str, int] = {"read": 0, "data": 1, "admin": 2}
"""Права по возрастанию: ключ администратора может всё, что ключ данных; оба — всё, что ключ чтения."""


@dataclass(frozen=True)
class AuthConfig:
    """Ключи X-API-Key. TI_READ_KEY — только чтение (дашборды); TI_DATA_KEY — данные и
    /v1/decision (и чтение); TI_ADMIN_KEY — всё."""

    data_key: str | None = None
    admin_key: str | None = None
    allow_no_auth: bool = False
    read_key: str | None = None

    def __repr__(self) -> str:  # ключи не попадают в логи и трассировки
        def mark(k: str | None) -> str | None:
            return "set" if k else None

        return (f"AuthConfig(read_key={mark(self.read_key)}, data_key={mark(self.data_key)}, "
                f"admin_key={mark(self.admin_key)}, allow_no_auth={self.allow_no_auth})")

    @classmethod
    def from_env(cls) -> "AuthConfig":
        return cls(
            data_key=os.environ.get(DATA_KEY_ENV) or None,
            admin_key=os.environ.get(ADMIN_KEY_ENV) or None,
            allow_no_auth=os.environ.get(ALLOW_NO_AUTH_ENV, "") == "1",
            read_key=os.environ.get(READ_KEY_ENV) or None,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.data_key or self.admin_key or self.read_key)

    def validate(self) -> None:
        if not self.enabled and not self.allow_no_auth:
            raise RuntimeError(
                f"не заданы {READ_KEY_ENV} / {DATA_KEY_ENV} / {ADMIN_KEY_ENV}: сервис без авторизации стартует только с "
                f"{ALLOW_NO_AUTH_ENV}=1"
            )

    def scope_of(self, key: str | None) -> Scope | None:
        """Права ключа. Сравнение постоянного времени (hmac.compare_digest), проверяются все ключи."""
        if not key:
            return None
        given = key.encode()
        is_admin = bool(self.admin_key) and hmac.compare_digest(given, (self.admin_key or "").encode())
        is_data = bool(self.data_key) and hmac.compare_digest(given, (self.data_key or "").encode())
        is_read = bool(self.read_key) and hmac.compare_digest(given, (self.read_key or "").encode())
        if is_admin:
            return "admin"
        if is_data:
            return "data"
        if is_read:
            return "read"
        return None

    def allows(self, key: str | None, scope: Scope) -> bool | None:
        """None — ключ неверный (401); False — прав мало (403); True — можно."""
        granted = self.scope_of(key)
        if granted is None:
            return None
        return SCOPE_RANK[granted] >= SCOPE_RANK[scope]


class TrainingBusy(Exception):
    """Обучение уже идёт: одновременно — один запуск."""


class Service:
    """Один на процесс. Решения идут через ``engine``; promote/rollback/PUT конфигурации
    вызывают :meth:`reload` — новый движок собирается и подменяет старый без рестарта."""

    def __init__(self, settings: Settings, auth: AuthConfig) -> None:
        self.settings = settings
        self.auth = auth
        self._engine: DecisionEngine | None = None
        self._reload_lock = threading.Lock()
        self._train_lock = threading.Lock()
        self._train_thread: threading.Thread | None = None
        self.training_run_id: str | None = None
        self.storage: Storage = pipeline.storage(settings)
        """Хранилища процесса (файлы или Postgres по TI_DATABASE_URL); маршруты берут их отсюда."""
        self._mode_lock = threading.Lock()
        self._mode: ServiceModeState | None = None
        self.memory = DecisionMemory(self.storage.decisions, limit=DecisionEngine.RECENT_LIMIT)
        """Недавние решения: общие для всех движков процесса и восстанавливаются из журнала."""
        self.outcomes = OutcomeLog(paths.events_dir(settings.data_root))
        self.watchlist = watchlist_pkg.WatchlistCache(self.storage.watchlist)
        """Действующие записи watchlist для правила watchlist; после записи — ``invalidate()``."""
        """Записанные исходы поручений (идемпотентность POST /v1/payments/{id}/outcome)."""

    @property
    def engine(self) -> DecisionEngine:
        if self._engine is None:
            self.reload("first use")
        assert self._engine is not None
        return self._engine

    def _set_engine(self, engine: DecisionEngine) -> None:
        engine.service_mode = self._current_mode
        engine.watchlist = self.watchlist.index
        self._engine = engine

    # --- режим сервиса SHADOW / LIVE ----------------------------------------
    def _current_mode(self) -> DecisionMode:
        return self.mode.mode

    @property
    def mode(self) -> ServiceModeState:
        """Режим сервиса (в памяти процесса; источник — хранилище состояния)."""
        if self._mode is None:
            with self._mode_lock:
                if self._mode is None:
                    self._mode = pipeline.current_service_mode(self.settings, persist=True)
        return self._mode

    def set_mode(self, mode: DecisionMode, *, actor: str, reason: str = "") -> ServiceModeState:
        """LIVE без выпуска или в режиме деградации → ModeConflict (HTTP 409)."""
        with self._mode_lock:
            new = pipeline.set_service_mode(self.settings, mode, actor=actor, reason=reason, engine=self.engine)
            self._mode = new
            return new

    def live_blockers(self) -> list[str]:
        return pipeline.live_blockers(self.settings, self.engine)

    def start(self) -> None:
        self.auth.validate()
        self.settings.validate()  # пустой TI_IBAN_HASH_KEY — только с TI_ALLOW_EMPTY_IBAN_KEY=1
        if not self.settings.iban_hash_key:
            log.warning("TI_IBAN_HASH_KEY пуст (разрешено TI_ALLOW_EMPTY_IBAN_KEY=1): только для разработки")
        self.settings.data_root.mkdir(parents=True, exist_ok=True)
        log.info("данные: %s; хранилище: %s; авторизация: %s", self.settings.data_root, self.storage.kind,
                 "по ключам" if self.auth.enabled else "ОТКЛЮЧЕНА (TI_ALLOW_NO_AUTH=1)")
        self.reload("startup")
        log.info("режим сервиса: %s", self.mode.mode.value)

    def stop(self) -> None:
        self.wait_training(timeout=5)
        pipeline.close_storage(self.settings)

    def reload(self, why: str) -> DecisionEngine:
        with self._reload_lock:
            engine = DecisionEngine.load(self.settings, memory=self.memory)
            self._set_engine(engine)
        log.info("движок решений перезагружен (%s): %s", why, engine.status.mode)
        return engine

    def promote(self, version: str, *, actor: str) -> ReleaseChange:
        """Выпуск целиком; не грузится в полном режиме → ReleaseNotLoadable, движок прежний."""
        with self._reload_lock:
            change = pipeline.run_promote(version, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._set_engine(change.engine)
        log.info("promote %s: %s", version, "выпуск заменён" if change.engine else "выпуск уже действует")
        return change

    def rollback(self, name: ModelName, *, actor: str) -> ReleaseChange:
        with self._reload_lock:
            change = pipeline.run_rollback(name, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._set_engine(change.engine)
        log.info("rollback %s: выпуск заменён", name.value)
        return change

    def record_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> OutcomeResult:
        """Исход поручения: хранилище событий + онлайн-хранилище текущего движка."""
        return self.engine.record_outcome(payment_id, outcome, occurred_at,
                                          events_dir=paths.events_dir(self.settings.data_root),
                                          outcomes=self.outcomes)

    # --- обучение в фоне -------------------------------------------------
    @property
    def training_active(self) -> bool:
        return self._train_thread is not None and self._train_thread.is_alive()

    def start_training(self, dataset_id: str | None, params: TrainingParams | None) -> TrainingRun:
        with self._train_lock:
            if self.training_active:
                raise TrainingBusy(f"уже идёт обучение {self.training_run_id}")
            ds = dataset_id or pipeline.current_dataset_id(self.settings)
            if ds is None:
                raise FileNotFoundError("нет версий датасета: сначала загрузите данные (POST /v1/datasets)")
            run = pipeline.new_training_run(ds, self.settings)
            self.training_run_id = run.run_id
            self._train_thread = threading.Thread(
                target=self._train, args=(run.run_id, ds, params), name=f"train-{run.run_id}", daemon=True
            )
            self._train_thread.start()
            return run

    def _train(self, run_id: str, dataset_id: str, params: TrainingParams | None) -> None:
        try:
            pipeline.run_training(dataset_id, self.settings, params=params, run_id=run_id)
            log.info("обучение %s завершено", run_id)
        except Exception as exc:  # noqa: BLE001 - статус FAILED уже записан в запуск
            log.warning("обучение %s не выполнено: %s: %s", run_id, type(exc).__name__, exc)

    def wait_training(self, timeout: float | None = None) -> None:
        t = self._train_thread
        if t is not None:
            t.join(timeout)
