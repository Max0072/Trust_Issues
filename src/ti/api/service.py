"""State of the HTTP service process: access keys, the current DecisionEngine, background training."""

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
API_DOCS_ENV = "TI_API_DOCS"


def api_docs_enabled() -> bool:
    """Interactive API docs (/docs, /redoc, /openapi.json): on by default; ``TI_API_DOCS=0`` turns them off."""
    return os.environ.get(API_DOCS_ENV, "1").strip().lower() not in ("0", "false", "no", "off")

Scope = Literal["read", "data", "admin"]
SCOPE_RANK: dict[str, int] = {"read": 0, "data": 1, "admin": 2}
"""Permissions in ascending order: the admin key can do everything the data key can; both can do all the read key can."""


@dataclass(frozen=True)
class AuthConfig:
    """X-API-Key keys. TI_READ_KEY: read only (dashboards); TI_DATA_KEY: data and
    /v1/serving/decisions (and reads); TI_ADMIN_KEY: everything."""

    data_key: str | None = None
    admin_key: str | None = None
    allow_no_auth: bool = False
    read_key: str | None = None

    def __repr__(self) -> str:  # keys do not end up in logs or tracebacks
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
                f"{READ_KEY_ENV} / {DATA_KEY_ENV} / {ADMIN_KEY_ENV} not set: the service starts without auth only with "
                f"{ALLOW_NO_AUTH_ENV}=1"
            )

    def scope_of(self, key: str | None) -> Scope | None:
        """Permissions of a key. Constant-time comparison (hmac.compare_digest); all keys are checked."""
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
        """None: wrong key (401); False: insufficient permissions (403); True: allowed."""
        granted = self.scope_of(key)
        if granted is None:
            return None
        return SCOPE_RANK[granted] >= SCOPE_RANK[scope]


class TrainingBusy(Exception):
    """Training is already running: one run at a time."""


ReleaseKey = tuple[Any, str | None, tuple[str, ...]]
"""(release models, configuration, SERVING history versions): if any of these changes, the engine is rebuilt."""


def _release_key(rel: Any, serving: Sequence[str] = ()) -> ReleaseKey:
    return (rel.models.as_dict() if rel.models is not None else None, rel.decision_config_version, tuple(serving))


class Service:
    """One per process. Decisions go through ``engine``; promote/rollback/PUT of the configuration
    call :meth:`reload`: a new engine is built and replaces the old one without a restart.

    If the release models are not loaded (no CHAMPION, the package failed to load, incompatible version), the
    service is "not ready": ``engine`` raises :class:`NotReady` (decisions → 503), everything else works.

    State that another instance on the same storage (Postgres) may change lives in memory only
    briefly: the service mode is re-read at least once per :attr:`MODE_TTL_S`, the release in the registry
    is checked at least once per :attr:`RELEASE_TTL_S` (if it changed, the engine is rebuilt in the background;
    until the rebuild finishes, decisions run on the old one). A release that failed to load is retried at most once per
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
        """The release that is loaded (or that loading was attempted for), for checking against the registry."""
        self._release_checked_at = 0.0
        self._load_attempt_at: float | None = None
        self._bg_reload: threading.Thread | None = None
        self._bg_lock = threading.Lock()
        self._reload_lock = threading.Lock()
        self._train_lock = threading.Lock()
        self._train_thread: threading.Thread | None = None
        self.training_run_id: str | None = None
        self.storage: Storage = pipeline.storage(settings)
        """The process's stores (files or Postgres via TI_DATABASE_URL); routes take them from here."""
        self._mode_lock = threading.Lock()
        self._mode: ServiceModeState | None = None
        self._mode_at = 0.0
        self.memory = DecisionMemory(self.storage.decisions, limit=DecisionEngine.RECENT_LIMIT)
        """Recent decisions: shared by all engines of the process and restored from the log."""
        self.outcomes = OutcomeLog(paths.events_dir(settings.data_root))
        """Recorded payment order outcomes (idempotency of POST /v1/serving/payments/{id}/outcome)."""
        self.watchlist = watchlist_pkg.WatchlistCache(self.storage.watchlist,
                                                      alias=audit_pkg.Pseudonymizer(settings.iban_hash_key))
        """Active watchlist entries for the watchlist rule; after a write, call ``invalidate()``. Also searches by
        pseudonym (entries of erased subjects keep firing)."""
        self.after_erase: list[Callable[[], None]] = []
        """What to reset after a subject is erased (route caches: the monitoring feature table)."""

    # --- readiness and engine --------------------------------------------------
    @property
    def ready(self) -> bool:
        self._maybe_follow_release()
        return self._engine is not None

    @property
    def not_ready(self) -> NotReady | None:
        """Why decisions are not being made (None: they are)."""
        if self._engine is None and self._not_ready is None and self._load_attempt_at is None:
            self.reload("first use")
        return None if self._engine is not None else self._not_ready

    @property
    def engine(self) -> DecisionEngine:
        """Decision engine; models not loaded → :class:`NotReady` (HTTP 503 ``not_ready``)."""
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
        """Another instance (or the CLI) changed the release in the registry → rebuild in the background; if it did not
        load, retry no more often than RETRY_NOT_READY_S. Decisions do not wait."""
        now = time.monotonic()
        if now - self._release_checked_at < self.RELEASE_TTL_S or self._load_attempt_at is None:
            return
        self._release_checked_at = now
        try:
            key = _release_key(registry.active_release(self.storage.registry),
                               pipeline.serving_dataset_ids(self.settings))
        except Exception:  # noqa: BLE001 - registry unavailable: keep running on the loaded one
            log.exception("registry not read while reconciling the release")
            return
        retry = (self._engine is None and self._not_ready is not None
                 and self._not_ready.reason != NotReady.NO_RELEASE
                 and now - (self._load_attempt_at or 0.0) >= self.RETRY_NOT_READY_S)
        if key != self._loaded_key or retry:
            why = "release reload"
            if key != self._loaded_key:
                why = ("release changed in the registry" if self._loaded_key is None or key[:2] != self._loaded_key[:2]
                       else "new SERVING history version")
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
            log.exception("background engine reload failed")

    def wait_reload(self, timeout: float | None = None) -> None:
        """Wait for the background engine reload, if one is running (tests, shutdown)."""
        th = self._bg_reload
        if th is not None:
            th.join(timeout)

    def status_view(self) -> dict[str, Any]:
        """What makes the decisions, for route responses (``engine``)."""
        nr = self.not_ready
        if self._engine is None:
            return {"ready": False, "reason": nr.reason if nr else NotReady.NO_RELEASE,
                    "detail": nr.detail if nr else None}
        return {"ready": True, **pipeline.dump(self._engine.status)}

    # --- service mode SHADOW / LIVE ----------------------------------------
    def _current_mode(self) -> DecisionMode:
        return self.mode.mode

    @property
    def mode(self) -> ServiceModeState:
        """Service mode: the source is the state store; kept in memory no longer than MODE_TTL_S (a change made on
        another instance is seen by this one within that many seconds)."""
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
        """LIVE without a release or without loaded models → ModeConflict (HTTP 409)."""
        nr = self.not_ready
        with self._mode_lock:
            new = pipeline.set_service_mode(self.settings, mode, actor=actor, reason=reason, not_ready=nr)
            self._mode, self._mode_at = new, time.monotonic()
            return new

    def live_blockers(self) -> list[str]:
        return pipeline.live_blockers(self.settings, self.not_ready)

    def start(self) -> None:
        self.auth.validate()
        self.settings.validate()  # an empty TI_IBAN_HASH_KEY only with TI_ALLOW_EMPTY_IBAN_KEY=1
        if not self.settings.iban_hash_key:
            log.warning("TI_IBAN_HASH_KEY is empty (allowed by TI_ALLOW_EMPTY_IBAN_KEY=1): development only")
        self.settings.data_root.mkdir(parents=True, exist_ok=True)
        log.info("data: %s; storage: %s; auth: %s", self.settings.data_root, self.storage.kind,
                 "by keys" if self.auth.enabled else "DISABLED (TI_ALLOW_NO_AUTH=1)")
        from ti.api import commits  # interrupted dataset commits (process died in COMMITTING) → FAILED
        commits.sweep(self.settings)
        pipeline.sweep_training_runs(self.settings)  # interrupted training runs (QUEUED/RUNNING) → FAILED
        self.reload("startup")
        log.info("service mode: %s; decisions %s", self.mode.mode.value,
                 "accepted" if self._engine is not None else f"not accepted ({self._not_ready})")
        if (notice := pipeline.mode_notice(self.mode)) is not None:
            log.warning("%s", notice)
        self._record_readiness()

    def stop(self) -> None:
        self.wait_training(timeout=5)
        self.wait_reload(timeout=5)
        pipeline.close_storage(self.settings)

    def _record_readiness(self) -> None:
        try:
            pipeline.record_readiness(self.settings, None if self._engine is not None else self._not_ready)
        except Exception:  # noqa: BLE001 - the readiness trace does not interfere with operation
            log.exception("readiness not recorded")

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
        except Exception as exc:  # noqa: BLE001 - the service must start even without models
            log.exception("decision engine not built")
            return None, NotReady(NotReady.LOAD_FAILED, f"{type(exc).__name__}: {exc}"), key

    def reload(self, why: str) -> DecisionEngine | None:
        """Rebuild the engine for the current release. If it fails to build → the service is not ready (decisions 503), None."""
        with self._reload_lock:
            engine, exc, key = self._load()
            was_ready = self._engine is not None
            if engine is not None:
                self._set_engine(engine)
            else:
                assert exc is not None
                self._set_not_ready(exc, key)
        if engine is not None:
            log.info("decision engine reloaded (%s)", why)
        else:
            log.warning("decision engine not loaded (%s): %s", why, exc)
        if why != "startup" and (was_ready != (engine is not None) or engine is None):
            self._record_readiness()
        return engine

    def after_commit(self, report: ValidationReport) -> None:
        """A SERVING version was committed → the engine is rebuilt immediately (history of new customers, their payees,
        devices and model 3 scores, without retraining or a restart). A failed rebuild does not undo the commit:
        decisions run on the previous engine, retried at the release check (RELEASE_TTL_S)."""
        if not report.dataset_id or self._load_attempt_at is None:
            return  # the engine has not been built yet: it will be built at the first decision, already with the new history
        try:
            m = read_dataset_manifest(paths.dataset_dir(report.dataset_id, self.settings.data_root))
            if m.purpose == DatasetPurpose.SERVING:
                self.reload(f"SERVING version {report.dataset_id}")
        except Exception:  # noqa: BLE001
            log.exception("engine not rebuilt after commit %s", report.dataset_id)

    def promote(self, version: str, *, actor: str) -> ReleaseChange:
        """The whole release; if it does not load → ReleaseNotLoadable, the engine stays as it was."""
        with self._reload_lock:
            was_ready = self._engine is not None
            change = pipeline.run_promote(version, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._set_engine(change.engine)
        log.info("promote %s: %s", version, "release replaced" if change.engine else "release already active")
        if change.engine is not None and not was_ready:
            self._record_readiness()
        return change

    def rollback(self, name: ModelName, *, actor: str) -> ReleaseChange:
        with self._reload_lock:
            change = pipeline.run_rollback(name, self.settings, actor=actor, memory=self.memory)
            if change.engine is not None:
                self._set_engine(change.engine)
        log.info("rollback %s: release replaced", name.value)
        return change

    # --- audit and erasure at the subject's request ---------------------------------
    @property
    def audit(self) -> audit_pkg.AuditLog:
        """Audit log on top of ``storage.audit`` (hash chain)."""
        return pipeline.audit_log(self.settings)

    def _forget_after_erase(self) -> None:
        self.memory.forget_all()
        self.outcomes.reset()
        self.watchlist.invalidate()
        for fn in self.after_erase:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("reset after subject erasure failed")

    def erase_subject(self, customer_id: str, *, actor: str, dry_run: bool = False) -> audit_pkg.ErasureReport:
        """Erase the subject from all data owners; then the process's memory of decisions and outcomes
        is reset and the engine is rebuilt, so the online store forgets the customer. Not allowed during
        training (new feature tables could contain the customer again) → TrainingBusy (409).

        Payment decisions are not stopped while the files are rewritten: the new engine is built
        in advance, and only under a short decision lock is the log cleaned up (records made while the
        erasure ran), the memory reset and the engine swapped."""
        if dry_run:
            return pipeline.run_erase(self.settings, customer_id, actor=actor, dry_run=True)
        swapped = False

        def finalize(rerun_journal: Callable[[], Any]) -> None:
            nonlocal swapped
            engine, exc, key = self._load()  # slow (features, account scores), without the decision lock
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
                raise TrainingBusy(f"training {self.training_run_id} in progress: erasure after it finishes")
            try:
                report = pipeline.run_erase(self.settings, customer_id, actor=actor, dry_run=False, finalize=finalize)
            except BaseException:
                if not swapped:  # part of the data may have changed: memory and the engine must not remember the customer
                    with self.memory.lock:
                        self._forget_after_erase()
                    self.reload("erase interrupted")
                raise
        if report.changed and not report.already_erased:
            log.info("subject %s erased (%s); decision engine reloaded", report.subject, report.erasure_id)
        return report

    def record_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> OutcomeResult:
        """Payment order outcome: event store + the current engine's online store. If models are not loaded,
        the outcome is still recorded (in events: the current dataset and the next training will see it)."""
        events = paths.events_dir(self.settings.data_root)
        try:
            engine = self.engine
        except NotReady:
            return pipeline.record_outcome(payment_id, outcome, occurred_at, memory=self.memory, store=None,
                                           iban_hash_key=self.settings.iban_hash_key, events_dir=events,
                                           outcomes=self.outcomes)
        return engine.record_outcome(payment_id, outcome, occurred_at, events_dir=events, outcomes=self.outcomes)

    def add_labels(self, rows: Sequence[LabelRow]) -> None:
        """Labels → the current engine's online store (if models are loaded; they are already in the label store)."""
        engine = self._engine
        if engine is not None:
            engine.add_labels(rows)

    # --- background training -------------------------------------------------
    @property
    def training_active(self) -> bool:
        return self._train_thread is not None and self._train_thread.is_alive()

    def start_training(self, dataset_id: str | None, params: TrainingParams | None, *,
                       trigger: str | None = None) -> TrainingRun:
        with self._train_lock:
            if self.training_active:
                raise TrainingBusy(f"training {self.training_run_id} already in progress")
            ds = dataset_id or pipeline.current_dataset_id(self.settings)
            if ds is None:
                raise FileNotFoundError("no TRAINING dataset versions: upload training data first "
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
            log.info("training %s finished", run_id)
        except Exception as exc:  # noqa: BLE001 - status FAILED is already recorded in the run
            log.warning("training %s failed: %s: %s", run_id, type(exc).__name__, exc)

    def wait_training(self, timeout: float | None = None) -> None:
        t = self._train_thread
        if t is not None:
            t.join(timeout)
