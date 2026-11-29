"""Состояние процесса HTTP-сервиса: ключи доступа, текущий DecisionEngine, фоновое обучение."""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal, Sequence

from ti import audit as audit_pkg
from ti import registry
from ti import watchlist as watchlist_pkg
from ti.api import pipeline
from ti.api.pipeline import (
    DecisionEngine,
    DecisionMemory,
    NotReady,
    OutcomeKind,
    OutcomeLog,
    OutcomeResult,
    ReleaseChange,
    Settings,
)
from ti.contracts import (
    DatasetPurpose,
    DecisionMode,
    LabelRow,
    ModelName,
    ServiceModeState,
    TrainingParams,
    TrainingRun,
    ValidationReport,
    paths,
    read_dataset_manifest,
)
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
    /v1/serving/decisions (и чтение); TI_ADMIN_KEY — всё."""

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


ReleaseKey = tuple[Any, str | None, tuple[str, ...]]
"""(модели выпуска, конфигурация, SERVING-версии истории): сменилось что-то из этого — движок пересобирается."""


def _release_key(rel: Any, serving: Sequence[str] = ()) -> ReleaseKey:
    return (rel.models.as_dict() if rel.models is not None else None, rel.decision_config_version, tuple(serving))


class Service:
    """Один на процесс. Решения идут через ``engine``; promote/rollback/PUT конфигурации
    вызывают :meth:`reload` — новый движок собирается и подменяет старый без рестарта.

    Модели выпуска не загружены (нет CHAMPION, пакет не загрузился, несовместимая версия) — сервис
    «не готов»: ``engine`` бросает :class:`NotReady` (решения → 503), остальное работает.

    Состояние, которое может поменять другой экземпляр на том же хранилище (Postgres), живёт в памяти
    недолго: режим сервиса перечитывается не реже чем раз в :attr:`MODE_TTL_S`, выпуск в реестре
    сверяется не реже чем раз в :attr:`RELEASE_TTL_S` (сменился — движок пересобирается в фоне;
    решения до конца пересборки идут на прежнем). Не загрузившийся выпуск пробуется снова не чаще
    :attr:`RETRY_NOT_READY_S`."""

    MODE_TTL_S = 15.0
    RELEASE_TTL_S = 15.0
    RETRY_NOT_READY_S = 300.0

    def __init__(self, settings: Settings, auth: AuthConfig) -> None:
        self.settings = settings
        self.auth = auth
        self._engine: DecisionEngine | None = None
        self._not_ready: NotReady | None = None
        self._loaded_key: ReleaseKey | None = None
        """Выпуск, который загружен (или пробовали загрузить) — для сверки с реестром."""
        self._release_checked_at = 0.0
        self._load_attempt_at: float | None = None
        self._bg_reload: threading.Thread | None = None
        self._bg_lock = threading.Lock()
        self._reload_lock = threading.Lock()
        self._train_lock = threading.Lock()
        self._train_thread: threading.Thread | None = None
        self.training_run_id: str | None = None
        self.storage: Storage = pipeline.storage(settings)
        """Хранилища процесса (файлы или Postgres по TI_DATABASE_URL); маршруты берут их отсюда."""
        self._mode_lock = threading.Lock()
        self._mode: ServiceModeState | None = None
        self._mode_at = 0.0
        self.memory = DecisionMemory(self.storage.decisions, limit=DecisionEngine.RECENT_LIMIT)
        """Недавние решения: общие для всех движков процесса и восстанавливаются из журнала."""
        self.outcomes = OutcomeLog(paths.events_dir(settings.data_root))
        """Записанные исходы поручений (идемпотентность POST /v1/serving/payments/{id}/outcome)."""
        self.watchlist = watchlist_pkg.WatchlistCache(self.storage.watchlist,
                                                      alias=audit_pkg.Pseudonymizer(settings.iban_hash_key))
        """Действующие записи watchlist для правила watchlist; после записи — ``invalidate()``. Ищет и по
        псевдониму (записи удалённых субъектов продолжают срабатывать)."""
        self.after_erase: list[Callable[[], None]] = []
        """Что сбросить после удаления субъекта (кэши маршрутов: таблица признаков мониторинга)."""

    # --- готовность и движок --------------------------------------------------
    @property
    def ready(self) -> bool:
        self._maybe_follow_release()
        return self._engine is not None

    @property
    def not_ready(self) -> NotReady | None:
        """Почему решения не принимаются (None — принимаются)."""
        if self._engine is None and self._not_ready is None and self._load_attempt_at is None:
            self.reload("first use")
        return None if self._engine is not None else self._not_ready

    @property
    def engine(self) -> DecisionEngine:
        """Движок решений; модели не загружены → :class:`NotReady` (HTTP 503 ``not_ready``)."""
        if self._engine is None and self._load_attempt_at is None:
            self.reload("first use")
        self._maybe_follow_release()
        engine = self._engine
        if engine is None:
            raise self._not_ready or NotReady(NotReady.NO_RELEASE)
        return engine

    def _set_engine(self, engine: DecisionEngine) -> None:
        engine.service_mode = self._current_mode
        engine.watchlist = self.watchlist.index
        self._engine = engine
        self._not_ready = None
        self._loaded_key = (engine.status.models.as_dict() if engine.status.models else None,
                            engine.status.decision_config_version, tuple(engine.serving_key))
        self._release_checked_at = time.monotonic()

    def _set_not_ready(self, exc: NotReady, key: ReleaseKey | None) -> None:
        self._engine = None
        self._not_ready = exc
        self._loaded_key = key
        self._release_checked_at = time.monotonic()

    def _maybe_follow_release(self) -> None:
        """Выпуск в реестре сменил другой экземпляр (или CLI) → пересборка в фоне; не загружался —
        повтор не чаще RETRY_NOT_READY_S. Решения не ждут."""
        now = time.monotonic()
        if now - self._release_checked_at < self.RELEASE_TTL_S or self._load_attempt_at is None:
            return
        self._release_checked_at = now
        try:
            key = _release_key(registry.active_release(self.storage.registry),
                               pipeline.serving_dataset_ids(self.settings))
        except Exception:  # noqa: BLE001 - реестр недоступен: работаем на загруженном
            log.exception("реестр не прочитан при сверке выпуска")
            return
        retry = (self._engine is None and self._not_ready is not None
                 and self._not_ready.reason != NotReady.NO_RELEASE
                 and now - (self._load_attempt_at or 0.0) >= self.RETRY_NOT_READY_S)
        if key != self._loaded_key or retry:
            why = "повтор загрузки выпуска"
            if key != self._loaded_key:
                why = ("выпуск в реестре изменился" if self._loaded_key is None or key[:2] != self._loaded_key[:2]
                       else "новая SERVING-версия истории")
            self._reload_in_background(why)

    def _reload_in_background(self, why: str) -> None:
        with self._bg_lock:
            if self._bg_reload is not None and self._bg_reload.is_alive():
                return
            self._bg_reload = threading.Thread(target=self._bg_reload_run, args=(why,), name="engine-reload",
                                               daemon=True)
            self._bg_reload.start()

    def _bg_reload_run(self, why: str) -> None:
        try:
            self.reload(why)
        except Exception:  # noqa: BLE001
            log.exception("фоновая перезагрузка движка не удалась")

    def wait_reload(self, timeout: float | None = None) -> None:
        """Дождаться фоновой перезагрузки движка, если она идёт (тесты, остановка)."""
        th = self._bg_reload
        if th is not None:
            th.join(timeout)

    def status_view(self) -> dict[str, Any]:
        """Что принимает решения — для ответов маршрутов (``engine``)."""
        nr = self.not_ready
        if self._engine is None:
            return {"ready": False, "reason": nr.reason if nr else NotReady.NO_RELEASE,
                    "detail": nr.detail if nr else None}
        return {"ready": True, **pipeline.dump(self._engine.status)}

    # --- режим сервиса SHADOW / LIVE ----------------------------------------
    def _current_mode(self) -> DecisionMode:
        return self.mode.mode

    @property
    def mode(self) -> ServiceModeState:
        """Режим сервиса: источник — хранилище состояния; в памяти не дольше MODE_TTL_S (смену на другом
        экземпляре этот увидит через столько секунд)."""
        now = time.monotonic()
        cached = self._mode
        if cached is not None and now - self._mode_at <= self.MODE_TTL_S:
            return cached
        with self._mode_lock:
            if self._mode is None or time.monotonic() - self._mode_at > self.MODE_TTL_S:
                self._mode = pipeline.current_service_mode(self.settings, persist=True,
                                                           ready=self._engine is not None)
                self._mode_at = time.monotonic()
            return self._mode

    def set_mode(self, mode: DecisionMode, *, actor: str, reason: str = "") -> ServiceModeState:
        """LIVE без выпуска или без загруженных моделей → ModeConflict (HTTP 409)."""
        nr = self.not_ready
        with self._mode_lock:
            new = pipeline.set_service_mode(self.settings, mode, actor=actor, reason=reason, not_ready=nr)
            self._mode, self._mode_at = new, time.monotonic()
            return new

    def live_blockers(self) -> list[str]:
        return pipeline.live_blockers(self.settings, self.not_ready)

    def start(self) -> None:
        self.auth.validate()
        self.settings.validate()  # пустой TI_IBAN_HASH_KEY — только с TI_ALLOW_EMPTY_IBAN_KEY=1
        if not self.settings.iban_hash_key:
            log.warning("TI_IBAN_HASH_KEY пуст (разрешено TI_ALLOW_EMPTY_IBAN_KEY=1): только для разработки")
        self.settings.data_root.mkdir(parents=True, exist_ok=True)
        log.info("данные: %s; хранилище: %s; авторизация: %s", self.settings.data_root, self.storage.kind,
                 "по ключам" if self.auth.enabled else "ОТКЛЮЧЕНА (TI_ALLOW_NO_AUTH=1)")
        from ti.api import commits  # прерванные commit датасетов (процесс упал в COMMITTING) → FAILED
        commits.sweep(self.settings)
        pipeline.sweep_training_runs(self.settings)  # оборванные запуски обучения (QUEUED/RUNNING) → FAILED
        self.reload("startup")
        log.info("режим сервиса: %s; решения %s", self.mode.mode.value,
                 "принимаются" if self._engine is not None else f"не принимаются ({self._not_ready})")
        self._record_readiness()

    def stop(self) -> None:
        self.wait_training(timeout=5)
        self.wait_reload(timeout=5)
        pipeline.close_storage(self.settings)

    def _record_readiness(self) -> None:
        try:
            pipeline.record_readiness(self.settings, None if self._engine is not None else self._not_ready)
        except Exception:  # noqa: BLE001 - след готовности не мешает работе
            log.exception("готовность не записана")

    def _load(self) -> tuple[DecisionEngine | None, NotReady | None, ReleaseKey | None]:
        self._load_attempt_at = time.monotonic()
        try:
            key: ReleaseKey | None = _release_key(registry.active_release(self.storage.registry),
                                                  pipeline.serving_dataset_ids(self.settings))
        except Exception:  # noqa: BLE001
            key = None
        try:
            return DecisionEngine.load(self.settings, memory=self.memory), None, key
        except NotReady as exc:
            return None, exc, key
        except Exception as exc:  # noqa: BLE001 - сервис должен стартовать и без моделей
            log.exception("движок решений не собран")
            return None, NotReady(NotReady.LOAD_FAILED, f"{type(exc).__name__}: {exc}"), key

    def reload(self, why: str) -> DecisionEngine | None:
        """Пересобрать движок текущего выпуска. Не собрался → сервис не готов (решения 503), None."""
        with self._reload_lock:
            engine, exc, key = self._load()
            was_ready = self._engine is not None
            if engine is not None:
                self._set_engine(engine)
            else:
                assert exc is not None
                self._set_not_ready(exc, key)
        if engine is not None:
            log.info("движок решений перезагружен (%s)", why)
        else:
            log.warning("движок решений не загружен (%s): %s", why, exc)
        if why != "startup" and (was_ready != (engine is not None) or engine is None):
            self._record_readiness()
        return engine

    def after_commit(self, report: ValidationReport) -> None:
        """Зафиксирована SERVING-версия → движок пересобирается сразу (история новых клиентов, их получатели,
        устройства и оценки модели 3 — без переобучения и рестарта). Сбой пересборки commit не отменяет:
        решения идут на прежнем движке, повтор — при сверке выпуска (RELEASE_TTL_S)."""
        if not report.dataset_id or self._load_attempt_at is None:
            return  # движок ещё не собирался: соберётся при первом решении уже с новой историей
        try:
            m = read_dataset_manifest(paths.dataset_dir(report.dataset_id, self.settings.data_root))
            if m.purpose == DatasetPurpose.SERVING:
                self.reload(f"SERVING-версия {report.dataset_id}")
        except Exception:  # noqa: BLE001
            log.exception("движок не пересобран после commit %s", report.dataset_id)

    def promote(self, version: str, *, actor: str) -> ReleaseChange:
        """Выпуск целиком; не грузится → ReleaseNotLoadable, движок прежний."""
        with self._reload_lock:
            was_ready = self._engine is not None
            change = pipeline.run_promote(version, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._set_engine(change.engine)
        log.info("promote %s: %s", version, "выпуск заменён" if change.engine else "выпуск уже действует")
        if change.engine is not None and not was_ready:
            self._record_readiness()
        return change

    def rollback(self, name: ModelName, *, actor: str) -> ReleaseChange:
        with self._reload_lock:
            change = pipeline.run_rollback(name, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._set_engine(change.engine)
        log.info("rollback %s: выпуск заменён", name.value)
        return change

    # --- аудит и удаление по запросу субъекта ---------------------------------
    @property
    def audit(self) -> audit_pkg.AuditLog:
        """Журнал аудита поверх ``storage.audit`` (цепочка хешей)."""
        return pipeline.audit_log(self.settings)

    def _forget_after_erase(self) -> None:
        self.memory.forget_all()
        self.outcomes.reset()
        self.watchlist.invalidate()
        for fn in self.after_erase:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("сброс после удаления субъекта не выполнен")

    def erase_subject(self, customer_id: str, *, actor: str, dry_run: bool = False) -> audit_pkg.ErasureReport:
        """Удалить субъекта у всех владельцев данных; затем память решений и исходов процесса
        сбрасывается, движок пересобирается — онлайн-хранилище забывает клиента. Во время обучения
        нельзя (новые таблицы признаков могли бы снова содержать клиента) → TrainingBusy (409).

        Решения по платежам на время переписывания файлов не останавливаются: новый движок собирается
        заранее, а под короткой блокировкой решений только дочищается журнал (записи, сделанные за время
        удаления), сбрасывается память и подменяется движок."""
        if dry_run:
            return pipeline.run_erase(self.settings, customer_id, actor=actor, dry_run=True)
        swapped = False

        def finalize(rerun_journal: Callable[[], Any]) -> None:
            nonlocal swapped
            engine, exc, key = self._load()  # долго (признаки, оценки счетов) — без блокировки решений
            with self._reload_lock, self.memory.lock:
                rerun_journal()
                self._forget_after_erase()
                if engine is not None:
                    self._set_engine(engine)
                else:
                    assert exc is not None
                    self._set_not_ready(exc, key)
                swapped = True

        with self._train_lock:
            if self.training_active:
                raise TrainingBusy(f"идёт обучение {self.training_run_id}: удаление после его окончания")
            try:
                report = pipeline.run_erase(self.settings, customer_id, actor=actor, dry_run=False, finalize=finalize)
            except BaseException:
                if not swapped:  # часть данных могла измениться: память и движок не должны помнить клиента
                    with self.memory.lock:
                        self._forget_after_erase()
                    self.reload("erase interrupted")
                raise
        if report.changed and not report.already_erased:
            log.info("субъект %s удалён (%s); движок решений перезагружен", report.subject, report.erasure_id)
        return report

    # --- сброс демо-истории ----------------------------------------------------
    def demo_reset(self) -> dict[str, int]:
        """Стереть следы демонстрации: журнал решений, watchlist, файлы меток и событий; затем память
        процесса (недавние решения, исходы, watchlist, кэши маршрутов) сбрасывается и движок
        пересобирается — как после рестарта. Датасеты, модели, конфигурации и аудит не трогаются.
        Цепочка аудита не ломается: она не ссылается на строки журнала решений."""
        import shutil

        from ti.api.demo_reset import wipe_tables

        with self._train_lock:
            if self.training_active:
                raise TrainingBusy(f"идёт обучение {self.training_run_id}: сброс после его окончания")
            with self._reload_lock, self.memory.lock:
                counts = wipe_tables(self.storage)
                root = self.settings.data_root
                for name, d in (("label_files", paths.labels_dir(root)), ("event_files", paths.events_dir(root)),
                                ("decision_files", paths.decision_log_dir(root))):
                    n = sum(1 for p in d.rglob("*") if p.is_file()) if d.is_dir() else 0
                    if d.is_dir():
                        shutil.rmtree(d)
                    counts[name] = n
                for store in (self.storage.decisions, self.storage.watchlist):
                    inner = getattr(store, "inner", store)
                    if hasattr(inner, "_by_payment"):  # индекс файлового журнала решений
                        inner._by_payment = None
                        inner._file_of = {}
                self._forget_after_erase()
            self.reload("demo reset")
        log.info("демо-история сброшена: %s", counts)
        return counts

    def record_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> OutcomeResult:
        """Исход поручения: хранилище событий + онлайн-хранилище текущего движка. Модели не загружены —
        исход всё равно записывается (в события: актуальный датасет и следующее обучение его увидят)."""
        events = paths.events_dir(self.settings.data_root)
        try:
            engine = self.engine
        except NotReady:
            return pipeline.record_outcome(payment_id, outcome, occurred_at, memory=self.memory, store=None,
                                           iban_hash_key=self.settings.iban_hash_key, events_dir=events,
                                           outcomes=self.outcomes)
        return engine.record_outcome(payment_id, outcome, occurred_at, events_dir=events, outcomes=self.outcomes)

    def add_labels(self, rows: Sequence[LabelRow]) -> None:
        """Метки → онлайн-хранилище текущего движка (если модели загружены; в хранилище меток они уже есть)."""
        engine = self._engine
        if engine is not None:
            engine.add_labels(rows)

    # --- обучение в фоне -------------------------------------------------
    @property
    def training_active(self) -> bool:
        return self._train_thread is not None and self._train_thread.is_alive()

    def start_training(self, dataset_id: str | None, params: TrainingParams | None, *,
                       trigger: str | None = None) -> TrainingRun:
        with self._train_lock:
            if self.training_active:
                raise TrainingBusy(f"уже идёт обучение {self.training_run_id}")
            ds = dataset_id or pipeline.current_dataset_id(self.settings)
            if ds is None:
                raise FileNotFoundError("нет TRAINING-версий датасета: сначала загрузите обучающие данные "
                                        "(POST /v1/training/datasets)")
            run = pipeline.new_training_run(ds, self.settings, trigger=trigger)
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
