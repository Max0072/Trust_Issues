"""Состояние процесса HTTP-сервиса: ключи доступа, текущий DecisionEngine, фоновое обучение."""

from __future__ import annotations

import hmac
import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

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
from ti.contracts import ModelName, TrainingParams, TrainingRun, paths

log = logging.getLogger("ti.api")

DATA_KEY_ENV = "TI_DATA_KEY"
ADMIN_KEY_ENV = "TI_ADMIN_KEY"
ALLOW_NO_AUTH_ENV = "TI_ALLOW_NO_AUTH"

Scope = Literal["data", "admin"]


@dataclass(frozen=True)
class AuthConfig:
    """Ключи X-API-Key. TI_DATA_KEY — данные и /v1/decision; TI_ADMIN_KEY — всё."""

    data_key: str | None = None
    admin_key: str | None = None
    allow_no_auth: bool = False

    def __repr__(self) -> str:  # ключи не попадают в логи и трассировки
        return f"AuthConfig(data_key={'set' if self.data_key else None}, admin_key={'set' if self.admin_key else None}, " \
               f"allow_no_auth={self.allow_no_auth})"

    @classmethod
    def from_env(cls) -> "AuthConfig":
        return cls(
            data_key=os.environ.get(DATA_KEY_ENV) or None,
            admin_key=os.environ.get(ADMIN_KEY_ENV) or None,
            allow_no_auth=os.environ.get(ALLOW_NO_AUTH_ENV, "") == "1",
        )

    @property
    def enabled(self) -> bool:
        return bool(self.data_key or self.admin_key)

    def validate(self) -> None:
        if not self.enabled and not self.allow_no_auth:
            raise RuntimeError(
                f"не заданы {DATA_KEY_ENV} / {ADMIN_KEY_ENV}: сервис без авторизации стартует только с "
                f"{ALLOW_NO_AUTH_ENV}=1"
            )

    def scope_of(self, key: str | None) -> Scope | None:
        """Права ключа. Сравнение постоянного времени (hmac.compare_digest), проверяются оба ключа."""
        if not key:
            return None
        given = key.encode()
        is_admin = bool(self.admin_key) and hmac.compare_digest(given, (self.admin_key or "").encode())
        is_data = bool(self.data_key) and hmac.compare_digest(given, (self.data_key or "").encode())
        if is_admin:
            return "admin"
        if is_data:
            return "data"
        return None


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
        self.memory = DecisionMemory(paths.decision_log_dir(settings.data_root), limit=DecisionEngine.RECENT_LIMIT)
        """Недавние решения: общие для всех движков процесса и восстанавливаются из журнала."""
        self.outcomes = OutcomeLog(paths.events_dir(settings.data_root))
        """Записанные исходы поручений (идемпотентность POST /v1/payments/{id}/outcome)."""

    @property
    def engine(self) -> DecisionEngine:
        if self._engine is None:
            self.reload("first use")
        assert self._engine is not None
        return self._engine

    def start(self) -> None:
        self.auth.validate()
        self.settings.validate()  # пустой TI_IBAN_HASH_KEY — только с TI_ALLOW_EMPTY_IBAN_KEY=1
        if not self.settings.iban_hash_key:
            log.warning("TI_IBAN_HASH_KEY пуст (разрешено TI_ALLOW_EMPTY_IBAN_KEY=1): только для разработки")
        self.settings.data_root.mkdir(parents=True, exist_ok=True)
        log.info("данные: %s; авторизация: %s", self.settings.data_root,
                 "по ключам" if self.auth.enabled else "ОТКЛЮЧЕНА (TI_ALLOW_NO_AUTH=1)")
        self.reload("startup")

    def reload(self, why: str) -> DecisionEngine:
        with self._reload_lock:
            engine = DecisionEngine.load(self.settings, memory=self.memory)
            self._engine = engine
        log.info("движок решений перезагружен (%s): %s", why, engine.status.mode)
        return engine

    def promote(self, version: str, *, actor: str) -> ReleaseChange:
        """Выпуск целиком; не грузится в полном режиме → ReleaseNotLoadable, движок прежний."""
        with self._reload_lock:
            change = pipeline.run_promote(version, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._engine = change.engine
        log.info("promote %s: %s", version, "выпуск заменён" if change.engine else "выпуск уже действует")
        return change

    def rollback(self, name: ModelName, *, actor: str) -> ReleaseChange:
        with self._reload_lock:
            change = pipeline.run_rollback(name, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._engine = change.engine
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
