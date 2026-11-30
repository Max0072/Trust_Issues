"""Assembly layer: wires the modules into the BUILD.md chains. Shared by ti.cli and ti.api.

Only here (and in ti.cli / ti.api) is it allowed to import several modules at once.
Modules receive artifact paths and loaded objects as arguments.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from ti import datasets, decision, features, models, monitoring, mule, registry, storage as storage_pkg, training
from ti import watchlist as watchlist_pkg
from ti import audit as audit_pkg
from ti.contracts import (
    CONTROL_CASES_FILE,
    ActiveRelease,
    ChallengeAnswer,
    ControlCaseResult,
    ControlCaseSet,
    DatasetPurpose,
    Decision,
    DecisionConfig,
    DecisionLogStore,
    DecisionMode,
    DecisionRecord,
    LabelRow,
    ModelEntry,
    ModelName,
    ModelRunner,
    ModelVersions,
    MonitoringSummary,
    OnlineStore,
    PaymentAction,
    PaymentOutcome,
    PaymentRequest,
    SERVICE_MODE_KEY,
    ServiceModeState,
    SubjectType,
    ThresholdFitReport,
    TrainingParams,
    TrainingRun,
    TrainingRunStatus,
    TrainingStep,
    ValidationReport,
    StorageConflict,
    arrow_schema,
    check_config_models,
    dataset_entity_path,
    iban_key_fingerprint,
    paths,
    read_control_cases,
    read_dataset_manifest,
    read_labels,
    LABELS_FILE,
    MuleAlert,
    MuleAlertStatus,
    AccountPolicy,
    hash_iban,
    OnlineSnapshot,
    read_model_manifest,
    read_training_report,
    redact_decision_record,
    redact_payment_request,
    with_mode,
    write_training_report,
)
from ti.contracts.versions import ContractMismatch
from ti.api import progress as progress_pkg
from ti.storage import Storage

log = logging.getLogger("ti")

_ID_LOCK = threading.Lock()
ALLOW_EMPTY_IBAN_KEY_ENV = "TI_ALLOW_EMPTY_IBAN_KEY"
MAX_UPLOAD_MB_ENV = "TI_MAX_UPLOAD_MB"
DATABASE_URL_ENV = "TI_DATABASE_URL"
DEFAULT_MAX_UPLOAD_MB = 200


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Settings:
    """Process settings. Secrets are taken only from the environment and are not logged."""

    data_root: Path
    iban_hash_key: bytes
    allow_empty_iban_key: bool = False
    """An empty TI_IBAN_HASH_KEY is allowed only explicitly (development): TI_ALLOW_EMPTY_IBAN_KEY=1."""
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    """Size limit of a single upload file (TI_MAX_UPLOAD_MB, default 200)."""
    database_url: str | None = field(default=None, repr=False)
    """TI_DATABASE_URL: if set, the registry, configurations, decision log, training runs, service
    state, watchlist and audit are in Postgres; otherwise files in data_root. Not included in repr (password)."""

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.environ.get(paths.IBAN_KEY_ENV, "")
        try:
            max_mb = float(os.environ.get(MAX_UPLOAD_MB_ENV, "") or DEFAULT_MAX_UPLOAD_MB)
        except ValueError:
            raise RuntimeError(f"{MAX_UPLOAD_MB_ENV}: expected a number of megabytes") from None
        return cls(
            data_root=paths.data_dir(),
            iban_hash_key=key.encode(),
            allow_empty_iban_key=os.environ.get(ALLOW_EMPTY_IBAN_KEY_ENV, "") == "1",
            max_upload_bytes=int(max_mb * 1024 * 1024),
            database_url=os.environ.get(DATABASE_URL_ENV) or None,
        )

    def validate(self) -> None:
        """Check before the service starts: there is no IBAN pseudonymisation without the HMAC key."""
        if not self.iban_hash_key and not self.allow_empty_iban_key:
            raise RuntimeError(
                f"{paths.IBAN_KEY_ENV} not set: without a key anyone can recompute the IBAN hash. "
                f"For development with an empty key set {ALLOW_EMPTY_IBAN_KEY_ENV}=1"
            )

    @property
    def registry(self) -> Path:
        """Path of registry.json in the file implementation (for tests and the CLI on files); the assembly
        layer works with the registry through :func:`storage` (``storage(s).registry``)."""
        return paths.registry_path(self.data_root)


_STORAGES: dict[tuple[str, str | None], Storage] = {}
_STORAGES_LOCK = threading.Lock()


def storage(s: Settings) -> Storage:
    """Process stores for settings ``s`` (one set per (data_root, database_url)):
    TI_DATABASE_URL set → Postgres (migrations on first open), otherwise files."""
    key = _storage_key(s)
    with _STORAGES_LOCK:
        st = _STORAGES.get(key)
        if st is None:
            st = _STORAGES[key] = _with_audit(storage_pkg.open_storage(s.data_root, s.database_url), key)
            log.info("storage: %s", st.kind)
        return st


def close_storage(s: Settings) -> None:
    key = _storage_key(s)
    with _STORAGES_LOCK:
        st = _STORAGES.pop(key, None)
        _AUDITS.pop(key, None)
    if st is not None:
        st.close()


def _storage_key(s: Settings) -> tuple[str, str | None]:
    return (str(Path(s.data_root).absolute()), s.database_url)


# ---------------------------------------------------------------------------
# Audit (ti.audit): one write function for the whole assembly layer
# ---------------------------------------------------------------------------

_AUDITS: dict[tuple[str, str | None], audit_pkg.AuditLog] = {}

AUDITED_STATE_KEYS: dict[str, str] = {monitoring.POLICY_KEY: "retraining_policy"}
"""Service state keys whose writes are audit events (before the write)."""


def _emit(audit_log_: audit_pkg.AuditLog, action: str, *, actor: str | None = None, subject: str | None = None,
          detail: dict[str, Any] | None = None, strict: bool = True, role: str | None = None) -> Any:
    try:
        return audit_log_.record(action, actor=audit_pkg.actor_string(action, actor, role), subject=subject,
                                 detail=detail)
    except audit_pkg.AuditUnavailable as exc:
        if strict:
            log.error("audit: %s not written, action rejected: %s", action, exc)
            raise
        log.error("audit: %s %s not written (action performed): %s", action, subject or "", exc)
        return None


def _with_audit(st: Storage, key: tuple[str, str | None]) -> Storage:
    """Stores whose changes are written to the audit: the registry (in the same transaction), watchlist,
    the retraining policy in service state, the decision log. The audit itself is the original ``st.audit``."""
    audit_log_ = _AUDITS[key] = audit_pkg.AuditLog(st.audit)

    def emit(action: str, **kw: Any) -> Any:
        return _emit(audit_log_, action, **kw)

    return dataclasses.replace(
        st,
        registry=audit_pkg.AuditedRegistryStore(st.registry, emit),
        decisions=audit_pkg.AuditedDecisionLog(st.decisions, emit),
        watchlist=audit_pkg.AuditedWatchlistStore(st.watchlist, emit),
        state=audit_pkg.AuditedStateStore(st.state, emit, AUDITED_STATE_KEYS),
    )


def audit_log(s: Settings) -> audit_pkg.AuditLog:
    """The process's audit log (on top of ``storage(s).audit``)."""
    storage(s)
    return _AUDITS[_storage_key(s)]


def audit_event(s: Settings, action: str, *, actor: str | None = None, subject: str | None = None,
                detail: dict[str, Any] | None = None, strict: bool = True, role: str | None = None) -> Any:
    """Write an audit event. ``strict`` (administrative actions): failure → AuditUnavailable
    (HTTP 503), the action is rejected; otherwise a failure goes only to the process log (payment decision)."""
    return _emit(audit_log(s), action, actor=actor, subject=subject, detail=detail, strict=strict, role=role)


def _reg(s: Settings):  # type: ignore[no-untyped-def]
    return storage(s).registry


@contextmanager
def _timed(timings: dict[str, float], step: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = round(time.perf_counter() - t0, 3)


# ---------------------------------------------------------------------------
# Data: uploads, commit, labels, the current dataset
# ---------------------------------------------------------------------------


def run_commit(src_dir: Path, s: Settings, *, source: str | None = None,
               purpose: DatasetPurpose | str = DatasetPurpose.TRAINING) -> ValidationReport:
    """`ti datasets commit <dir> --purpose training|serving`: directory files → upload → validation → dataset version.
    The version contains only the directory's files: operational labels (POST /v1/serving/labels) are not mixed in."""
    return _audited_commit(s, None, lambda: datasets.commit_directory(
        src_dir,
        paths.uploads_root(s.data_root),
        paths.datasets_root(s.data_root),
        iban_hash_key=s.iban_hash_key,
        source=source,
        purpose=purpose,
    ))


def _audited_commit(s: Settings, upload_id: str | None, commit: Callable[[], ValidationReport]) -> ValidationReport:
    """Commit with audit: audit unavailable → the commit is not performed; the outcome (version or refusal) goes to audit."""
    audit_log(s).ready()
    try:
        with _ERASE_LOCK:  # no dataset version is created while a subject is being erased
            report = commit()
    except datasets.DatasetRejected as exc:
        audit_event(s, "commit", subject=upload_id, strict=False,
                    detail={"upload_id": upload_id, "status": "REJECTED",
                            "errors": sum(len(e.errors) for e in exc.report.entities.values())})
        raise
    audit_event(s, "commit", subject=report.dataset_id, detail={
        "upload_id": report.upload_id or upload_id, "status": str(getattr(report.status, "value", report.status)),
        "rows": {e: r.rows for e, r in report.entities.items()}})
    return report


def upload_create(s: Settings, purpose: DatasetPurpose | str = DatasetPurpose.TRAINING) -> str:
    purpose = DatasetPurpose(purpose)
    upload_id = datasets.create_upload(paths.uploads_root(s.data_root), purpose)
    audit_event(s, "upload", subject=upload_id, detail={"op": "create", "purpose": purpose.value})
    return upload_id


def _existing_upload(upload_id: str, s: Settings) -> Path:
    d = paths.upload_dir(upload_id, s.data_root)
    if not d.is_dir():
        raise FileNotFoundError(f"upload {upload_id} not found")
    return d


def upload_put(
    upload_id: str, entity: str, data: bytes | Path, s: Settings, *, fmt: Literal["parquet", "csv"] | None = None
) -> Path:
    d = _existing_upload(upload_id, s)
    size = len(data) if isinstance(data, (bytes, bytearray)) else (Path(data).stat().st_size if Path(data).exists() else None)
    audit_event(s, "upload", subject=upload_id, detail={"op": "put", "entity": entity, "bytes": size, "format": fmt})
    if entity in ("control_cases", CONTROL_CASES_FILE):
        return datasets.put_control_cases(d, data)
    return datasets.put_entity_file(d, entity, data, fmt=fmt)


def upload_commit(upload_id: str, s: Settings, *, source: str | None = None,
                  progress: Callable[[Any], None] | None = None) -> ValidationReport:
    """Commit of an upload; ``progress`` is the validation progress (ti.contracts.CommitProgressCallback).
    The version contains only the upload's files: operational labels (POST /v1/serving/labels) are not mixed in."""
    d = _existing_upload(upload_id, s)
    return _audited_commit(s, upload_id, lambda: datasets.commit_upload(
        d,
        paths.datasets_root(s.data_root),
        iban_hash_key=s.iban_hash_key,
        source=source,
        progress=progress,
    ))


def run_append_labels(rows: Sequence[LabelRow], s: Settings) -> Path:
    counts: dict[str, int] = {}
    for r in rows:
        k = f"{getattr(r.subject_type, 'value', r.subject_type)}:{getattr(r.label, 'value', r.label)}"
        counts[k] = counts.get(k, 0) + 1
    audit_event(s, "labels", detail={"rows": len(rows), "by_label": counts})
    with _ERASE_LOCK:  # labels are not appended while a subject is being erased
        return datasets.append_labels(paths.labels_dir(s.data_root), rows)


def current_dataset_id(s: Settings) -> str | None:
    """The "current dataset" for training: TRAINING versions only (their labels and the deltas between them,
    datasets.current_dataset). The operational label and event stores (POST /v1/serving/labels, operator decisions,
    outcomes, payments) and SERVING versions are not included: nothing flows from operations into training automatically;
    the transfer is `ti datasets export-serving` → human review → commit as TRAINING. If the merge
    fails, the latest TRAINING version is used, with a warning in the process log."""
    root = paths.datasets_root(s.data_root)
    try:
        m = datasets.current_dataset(root, iban_hash_key=s.iban_hash_key)
    except Exception as exc:  # noqa: BLE001 - degradation: take the latest version
        log.warning("current dataset not built (%s: %s); using the latest version", type(exc).__name__, exc)
        bases = datasets.base_datasets(root, [DatasetPurpose.TRAINING])
        m = bases[-1] if bases else None
    return m.dataset_id if m is not None else None


BANK_SOURCE_PREFIX = "bank:"
"""``source`` of SERVING versions from the bank database (``ti.api.routes.sources_bank``): each next such version
replaces the previous one (the bank database is complete, not an append). Other SERVING versions (BoC, uploads via the API)
are appended, as before."""
REPLACING_SERVING_SOURCES = (BANK_SOURCE_PREFIX,)


def serving_bases(s: Settings) -> list[datasets.DatasetManifest]:
    """SERVING versions the history is built from (ascending): of the bank database versions, only the latest."""
    return datasets.latest_per_source(
        datasets.base_datasets(paths.datasets_root(s.data_root), [DatasetPurpose.SERVING]), REPLACING_SERVING_SOURCES)


def serving_dataset_ids(s: Settings) -> list[str]:
    """SERVING versions of the history (ascending, :func:`serving_bases`): the engine uses them to decide whether to rebuild."""
    return [m.dataset_id for m in serving_bases(s)]


def serving_dataset_id(s: Settings) -> str | None:
    """History of the decision engine: SERVING versions only + the label and event stores. TRAINING versions are
    not included (the two circuits are independent). No SERVING versions → None: the history is empty, decisions are made
    as for customers without history. If the merge fails, the latest SERVING version, with a warning."""
    ids = serving_dataset_ids(s)
    if not ids:
        return None
    try:
        m = datasets.current_dataset(paths.datasets_root(s.data_root), labels_store_dir=paths.labels_dir(s.data_root),
                                     events_store_dir=paths.events_dir(s.data_root), iban_hash_key=s.iban_hash_key,
                                     purposes=(DatasetPurpose.SERVING,), replacing_sources=REPLACING_SERVING_SOURCES)
    except Exception as exc:  # noqa: BLE001 - degradation: the latest SERVING version
        log.warning("decision history not built (%s: %s); using the latest SERVING version %s",
                    type(exc).__name__, exc, ids[-1])
        return ids[-1]
    return m.dataset_id if m is not None else None


def history_customers(dataset_id: str | None, s: Settings) -> set[str]:
    """customer_id values of the engine history ``dataset_id`` (None: empty history)."""
    if dataset_id is None:
        return set()
    f = dataset_entity_path(paths.dataset_dir(dataset_id, s.data_root), "customers")
    if not f.exists():
        return set()
    return {v for v in pq.read_table(f, columns=["customer_id"]).column("customer_id").to_pylist() if v is not None}


def run_features(dataset_id: str, subject: SubjectType, s: Settings):
    return features.build_feature_table(
        paths.dataset_dir(dataset_id, s.data_root), subject, paths.feature_tables_root(s.data_root)
    )


# ---------------------------------------------------------------------------
# train: 3 → 1 → 2, thresholds, control cases
# ---------------------------------------------------------------------------


def _champion_dir(s: Settings, name: ModelName) -> Path | None:
    entry = registry.champion(_reg(s), name)
    return paths.model_package_dir(entry.version, s.data_root) if entry is not None else None


def new_training_run(dataset_id: str, s: Settings, *, trigger: str | None = None) -> TrainingRun:
    """Issue a run_id and record the run with status QUEUED (for background training).

    The number is taken by a conditional write (``TrainingRunStore.create``): if another process (the CLI, a second
    replica) took the same number, the next one is taken, so another's run is not overwritten. ``trigger`` is who
    started it (``monitoring``: an automatic start by policy); it is written to the audit."""
    if not (paths.dataset_dir(dataset_id, s.data_root) / "manifest.json").exists():
        raise FileNotFoundError(f"dataset version {dataset_id} not found")
    purpose = read_dataset_manifest(paths.dataset_dir(dataset_id, s.data_root)).purpose
    if purpose != DatasetPurpose.TRAINING:
        raise ValueError(f"{dataset_id}: purpose {purpose.value} is decision history only, cannot train on it; "
                         "use a TRAINING version or omit dataset_id (current training dataset)")
    runs = storage(s).training_runs
    detail: dict[str, Any] = {"dataset_id": dataset_id}
    if trigger:
        detail["trigger"] = trigger
    with _ID_LOCK:
        for _ in range(20):
            run_id = runs.next_id()
            t = _now()
            run = TrainingRun(run_id=run_id, status=TrainingRunStatus.QUEUED, dataset_id=dataset_id, created_at=t,
                              owner=progress_pkg.owner(), heartbeat_at=t)
            try:
                runs.get(run_id)
            except FileNotFoundError:
                pass
            else:
                continue
            audit_event(s, "training_run", subject=run_id, detail=detail)  # failure → no run
            try:
                runs.create(run)
            except StorageConflict:  # another process took the number between the check and the write
                continue
            return run
    raise StorageConflict("could not reserve a training run number: concurrent runs in progress")


def read_training_run(run_id: str, s: Settings) -> TrainingRun:
    """The run (missing → NotFound); QUEUED/RUNNING without a live owner is rewritten as FAILED (ti.api.progress)."""
    store = storage(s).training_runs
    return progress_pkg.resolve_run(store, store.get(run_id))


def list_training_runs(s: Settings, *, cursor: str | None = None, limit: int = 100):  # type: ignore[no-untyped-def]
    """A page of training runs, newest first (GET /v1/training/runs); interrupted ones are FAILED, as in
    :func:`read_training_run`."""
    store = storage(s).training_runs
    page = store.page(descending=True, cursor=cursor, limit=limit)
    page.items = [progress_pkg.resolve_run(store, r) for r in page.items]
    return page


def sweep_training_runs(s: Settings) -> list[str]:
    """At service startup: interrupted training runs (the process stopped in QUEUED/RUNNING, records without an
    owner) → FAILED. A failure does not prevent startup."""
    try:
        fixed = progress_pkg.sweep_interrupted_runs(storage(s).training_runs)
    except Exception:  # noqa: BLE001
        log.exception("training runs not checked for interrupted ones")
        return []
    if fixed:
        log.warning("interrupted training runs marked FAILED: %s", ", ".join(fixed))
    return fixed


def _report_warnings(version: str, s: Settings) -> list[str]:
    rep = read_training_report(paths.model_package_dir(version, s.data_root))
    out = [f"{version}: {n}" for n in rep.notes]
    for c in rep.checks:
        if not c.passed:
            kind = "blocking check" if c.blocking else "check"
            out.append(f"{version}: {kind} {c.check_id} failed (value={c.value}, threshold={c.threshold})")
    return out


def run_training(
    dataset_id: str,
    s: Settings,
    *,
    params: TrainingParams | None = None,
    run_id: str | None = None,
) -> TrainingRun:
    """Full training run. Writes the TrainingRun to data/training_runs/<run_id>.json as it goes:
    current step (TrainingStep), completed steps, CatBoost iterations and ETA (``progress``, ti.api.progress).

    On error the run gets status=FAILED, ``failed_step`` and a short ``error`` (without IBANs or
    secrets); the exception is re-raised (the CLI prints it without a traceback).
    """
    params = params or TrainingParams()
    root = s.data_root
    if run_id is None:
        run = new_training_run(dataset_id, s)
    else:
        run = read_training_run(run_id, s)
    run.status, run.started_at = TrainingRunStatus.RUNNING, _now()
    prog = progress_pkg.RunProgress(run, storage(s).training_runs.save)
    save_run, step, fit_cb = prog.save, prog.step, prog.fit
    save_run()
    prog.start_heartbeat()
    try:
        ds_dir = paths.dataset_dir(dataset_id, root)
        ds_report = read_dataset_manifest(ds_dir).report
        n_ds_warn = sum(len(e.warnings) for e in ds_report.entities.values())
        if n_ds_warn:
            run.warnings.append(f"{dataset_id}: {n_ds_warn} data check warnings (see manifest.json)")
        ft_root = paths.feature_tables_root(root)

        with step(TrainingStep.ACCOUNT_FEATURES):
            acct = features.build_feature_table(ds_dir, SubjectType.ACCOUNT, ft_root)
        run.feature_tables.update(accounts=acct.feature_table_id)
        with step(TrainingStep.PAYMENT_FEATURES):
            pay = features.build_feature_table(ds_dir, SubjectType.PAYMENT, ft_root)
        run.feature_tables.update(payments=pay.feature_table_id)
        save_run()

        # Model 3
        mule_v = registry.next_model_version(_reg(s), paths.models_root(root), ModelName.MULE)
        with step(TrainingStep.MULE):
            training.train_mule(
                paths.feature_table_dir(acct.feature_table_id, root),
                paths.model_package_dir(mule_v, root),
                version=mule_v,
                training_run_id=run.run_id,
                params=params,
                champion_package_dir=_champion_dir(s, ModelName.MULE),
                progress=fit_cb,
            )
        registry.register(_reg(s), paths.model_package_dir(mule_v, root), data_root=root)
        run.models[ModelName.MULE] = mule_v
        save_run()

        # mule_score without leakage → payments table
        with step(TrainingStep.MULE_SCORES):
            oof = training.mule_oof_scores(paths.feature_table_dir(acct.feature_table_id, root), ft_root,
                                           params=params, progress=fit_cb)
            pay_mule = features.attach_mule_scores(
                paths.feature_table_dir(pay.feature_table_id, root),
                paths.feature_table_dir(oof.feature_table_id, root),
                ft_root,
            )
        run.feature_tables.update(accounts_scored=oof.feature_table_id, payments_with_mule=pay_mule.feature_table_id)
        pay_dir = paths.feature_table_dir(pay_mule.feature_table_id, root)

        # Model 1, then 2
        for name, fn, st in ((ModelName.FRAUD, training.train_fraud, TrainingStep.FRAUD),
                             (ModelName.SCAM_TYPE, training.train_scam_type, TrainingStep.SCAM_TYPE)):
            v = registry.next_model_version(_reg(s), paths.models_root(root), name)
            with step(st):
                fn(
                    pay_dir,
                    paths.model_package_dir(v, root),
                    version=v,
                    training_run_id=run.run_id,
                    params=params,
                    champion_package_dir=_champion_dir(s, name),
                    progress=fit_cb,
                )
            registry.register(_reg(s), paths.model_package_dir(v, root), data_root=root)
            run.models[name] = v
            save_run()

        mv = ModelVersions(fraud=run.models[ModelName.FRAUD], scam_type=run.models[ModelName.SCAM_TYPE], mule=mule_v)
        with step(TrainingStep.THRESHOLDS):
            cfg = run_fit_thresholds(mv.fraud, s, models=mv)
        run.decision_config_version = cfg.version
        if cfg.fit_report is not None:
            run.warnings += [f"threshold draft {cfg.version}: {w}" for w in cfg.fit_report.warnings]

        with step(TrainingStep.CONTROL_CASES):
            skipped_cases: list[str] = []
            results = run_control_cases(dataset_id, mv, cfg, s, skipped=skipped_cases)
            run.warnings += skipped_cases
        with step(TrainingStep.REPORT):
            for v in mv.as_dict().values():
                pkg = paths.model_package_dir(v, root)
                rep = read_training_report(pkg)
                rep.control_cases = results
                rep.decision_config_version = cfg.version
                write_training_report(pkg, rep)
                run.warnings += _report_warnings(v, s)
        if not results and not skipped_cases:
            run.warnings.append(f"{dataset_id}: no control_cases.json, control cases not checked")
        for r in results:
            if not r.passed:
                run.warnings.append(f"control case {r.case_id} failed: {r.detail}")
        run.control_cases_passed = all(r.passed for r in results) if results else None
        run.status = TrainingRunStatus.SUCCEEDED
    except Exception as exc:  # noqa: BLE001 - the run records any error in its status
        run.status = TrainingRunStatus.FAILED
        run.error = progress_pkg.short_error(exc)
        if isinstance(exc, training.TrainingDataError):
            run.warnings.append("not enough labeled data for training: " + str(exc))
        raise
    finally:
        run.finished_at = _now()
        prog.finish()
        save_run()
    return run


def _fraud_scores(fraud_version: str, s: Settings) -> tuple[Path, pd.DataFrame]:
    """The feature table the fraud model was trained on, and its scores on that table."""
    pkg = paths.model_package_dir(fraud_version, s.data_root)
    runner = models_load(pkg)
    table_dir = paths.feature_table_dir(read_model_manifest(pkg).feature_table_id, s.data_root)
    return table_dir, models_score(runner, table_dir)


def run_fit_thresholds(fraud_version: str, s: Settings, *, models: ModelVersions | None = None) -> DecisionConfig:
    """`ti thresholds fit --model <version>`: a draft of thresholds for the model, linked in the registry."""
    if models is None:
        entry = registry.get_entry(_reg(s), fraud_version)
        if entry.training_run_id is None:
            raise ContractMismatch(f"{fraud_version}: no training_run_id, cannot find the run's model versions")
        models = registry.release_versions(_reg(s), entry.training_run_id)
    table_dir, scores = _fraud_scores(models.fraud, s)

    configs = storage(s).decision_configs
    with _ID_LOCK:
        version = configs.next_version()
        rel = registry.active_release(_reg(s))
        if rel.decision_config_version:
            base = configs.get(rel.decision_config_version)
        else:
            base = decision.default_config(models, version=version)
        cfg = decision.fit_thresholds(table_dir, scores, base, models=models, version=version)
        configs.add(cfg)
    for v in models.as_dict().values():
        registry.attach_decision_config(_reg(s), v, cfg.version)
    return cfg


def models_load(package_dir: Path) -> ModelRunner:
    return models.load_model(package_dir)


def models_score(runner: ModelRunner, table_dir: Path) -> pd.DataFrame:
    return models.score_feature_table(runner, table_dir)


def control_case_sets(s: Settings, dataset_id: str | None = None) -> list[ControlCaseSet]:
    """Control cases of all uploaded versions (TRAINING and SERVING), grouped by as_of; a case
    with the same case_id from a later version replaces the earlier one. If there are none, the cases of ``dataset_id``."""
    root = s.data_root
    files = [paths.dataset_dir(m.dataset_id, root) / m.control_cases_file
             for m in datasets.base_datasets(paths.datasets_root(root)) if m.control_cases_file]
    files = [f for f in files if f.exists()]
    if not files and dataset_id is not None and (paths.dataset_dir(dataset_id, root) / CONTROL_CASES_FILE).exists():
        files = [paths.dataset_dir(dataset_id, root) / CONTROL_CASES_FILE]
    latest: dict[str, tuple[datetime, Any]] = {}
    for f in files:
        cs = read_control_cases(f)
        for c in cs.cases:
            latest.pop(c.case_id, None)  # order is by last appearance
            latest[c.case_id] = (cs.as_of, c)
    groups: dict[datetime, list[Any]] = {}
    for as_of, c in latest.values():
        groups.setdefault(as_of, []).append(c)
    return [ControlCaseSet(as_of=a, cases=cs) for a, cs in groups.items()]


def run_control_cases(dataset_id: str, mv: ModelVersions, cfg: DecisionConfig, s: Settings, *,
                      skipped: list[str] | None = None) -> list[ControlCaseResult]:
    """Control cases of all versions (TRAINING and SERVING, :func:`control_case_sets`) on models ``mv`` with
    configuration ``cfg`` (the log is not written). The history is the same as the decision engine's: SERVING only
    (:func:`serving_dataset_id`). A case whose customer is not in this history is not evaluated: it is skipped,
    with a warning in ``skipped`` and in the process log. ``dataset_id`` is the training version (its cases
    are taken if there are no others)."""
    sets = control_case_sets(s, dataset_id)
    if not sets:
        return []
    history = serving_dataset_id(s)
    if history is not None:
        try:
            _check_fingerprint(history, s)
        except ContractMismatch as exc:
            log.warning("control cases: history %s unusable (%s); treating it as empty", history, exc)
            history = None
    known = history_customers(history, s)
    out: list[ControlCaseResult] = []
    for cases in sets:
        todo = [c for c in cases.cases if c.request.customer_id in known]
        for c in cases.cases:
            if c.request.customer_id not in known:
                msg = (f"control case {c.case_id} skipped: customer {c.request.customer_id} not in engine history "
                       f"({history or 'no SERVING versions'}); upload their data with purpose=SERVING")
                log.warning("%s", msg)
                if skipped is not None:
                    skipped.append(msg)
        if not todo:
            continue
        engine = DecisionEngine.build(s, models_versions=mv, config=cfg, dataset_id=history, as_of=cases.as_of,
                                      log=False)
        out += [decision.check_control_case(c, engine.decide_record(c.request), cfg) for c in todo]
    return out


def refresh_release_draft(version: str, s: Settings) -> DecisionConfig | None:
    """The threshold draft of training run ``version`` inherits the active settings. If the active settings
    changed after training (the draft was not built from them), a new draft is built
    from the active ones (thresholds refit for the run's models, :func:`run_fit_thresholds`) and the control
    cases are recomputed on it in the reports of all three models of the run. Returns the new draft
    (None: the draft is already based on the active settings, or there are no active settings)."""
    active = active_decision_config(s)
    entry = registry.get_entry(_reg(s), version)
    if active is None or entry.training_run_id is None:
        return None
    report = read_training_report(paths.model_package_dir(version, s.data_root))
    if report.decision_config_version is None:
        return None
    draft = storage(s).decision_configs.get(report.decision_config_version)
    if active.version in (draft.version, draft.based_on):
        return None
    models = registry.release_versions(_reg(s), entry.training_run_id)
    cfg = run_fit_thresholds(models.fraud, s, models=models)
    try:
        dataset_id = read_training_run(entry.training_run_id, s).dataset_id
    except Exception:  # noqa: BLE001 - the run cannot be read: cases of all versions are taken anyway
        dataset_id = None
    results = run_control_cases(dataset_id, models, cfg, s)  # type: ignore[arg-type]
    for v in models.as_dict().values():
        pkg = paths.model_package_dir(v, s.data_root)
        rep = read_training_report(pkg)
        rep.control_cases = results
        rep.decision_config_version = cfg.version
        write_training_report(pkg, rep)
    log.warning("threshold draft %s built from %s, active is %s: new draft %s, control cases "
                "re-evaluated (%d of %d pass)", draft.version, draft.based_on, active.version, cfg.version,
                sum(r.passed for r in results), len(results))
    return cfg


def run_approve(version: str, s: Settings, *, actor: str, force: bool = False, reason: str = "") -> ModelEntry:
    """CANDIDATE → CHALLENGER. Failed checks and control cases block approval;
    ``force`` approves despite them, and this is recorded in the registry (forced_approval, history).
    If the active settings changed after training, the threshold draft and control cases are first
    recomputed from them (:func:`refresh_release_draft`)."""
    entry = registry.get_entry(_reg(s), version)  # no such version → RegistryError before reading files
    if entry.status.value == "CANDIDATE":
        refresh_release_draft(version, s)
    report = read_training_report(paths.model_package_dir(version, s.data_root))
    entry = registry.approve(_reg(s), version, report, actor=actor, force=force, reason=reason)
    if entry.forced_approval:
        log.warning("%s approved with force (%s): %s", version, actor, ", ".join(entry.forced_approval))
    return entry


class ReleaseNotLoadable(registry.RegistryError):
    """The new release does not load (the models do not build into an engine): the registry is unchanged, the running engine is not replaced."""


@dataclass
class ReleaseChange:
    """Result of promote/rollback: the registry entry and the verified engine of the new release
    (None: the release was already active, nothing changed)."""

    entry: ModelEntry
    engine: "DecisionEngine | None"


def _full_mode_check(s: Settings, memory: "DecisionMemory | None", out: list["DecisionEngine"]):  # type: ignore[no-untyped-def]
    """registry check: build the release's engine before writing the registry; if it fails → ReleaseNotLoadable."""

    def check(rel: ActiveRelease) -> None:
        try:
            engine = DecisionEngine.from_release(s, rel, memory=memory)
        except Exception as exc:  # noqa: BLE001 - any cause cancels the release
            what = (f"{format_release(rel)}" if rel.models is not None else "release")
            raise ReleaseNotLoadable(
                f"{what} does not load ({type(exc).__name__}: {exc}); registry unchanged"
            ) from exc
        out.append(engine)

    return check


def format_release(rel: ActiveRelease) -> str:
    m = rel.models
    return f"{m.fraud}+{m.scam_type}+{m.mule}@{rel.decision_config_version}" if m else f"@{rel.decision_config_version}"


def run_promote(version: str, s: Settings, *, actor: str, memory: "DecisionMemory | None" = None) -> ReleaseChange:
    """The whole release ``version`` (the run's three models + configuration) → CHAMPION in one transaction.
    Before the registry is written, the new release's engine is built; if it fails →
    ReleaseNotLoadable (HTTP 409, CLI exit code 1), the registry is not changed."""
    built: list[DecisionEngine] = []
    current_service_mode(s, persist=True)  # before the first release: a new installation stays in SHADOW
    entry = registry.promote(_reg(s), version, actor=actor, check=_full_mode_check(s, memory, built))
    return ReleaseChange(entry=entry, engine=built[0] if built else None)


def run_rollback(name: ModelName, s: Settings, *, actor: str, memory: "DecisionMemory | None" = None) -> ReleaseChange:
    """Roll the whole release back to the previous one; the full-mode check is as in :func:`run_promote`."""
    built: list[DecisionEngine] = []
    entry = registry.rollback(_reg(s), name, actor=actor, check=_full_mode_check(s, memory, built))
    return ReleaseChange(entry=entry, engine=built[0] if built else None)


def active_decision_config(s: Settings) -> DecisionConfig | None:
    rel = registry.active_release(_reg(s))
    if rel.decision_config_version is None:
        return None
    return storage(s).decision_configs.get(rel.decision_config_version)


class ConfigVersionConflict(StorageConflict):
    """The active configuration is no longer the one the edit was based on (HTTP 409 ``version_conflict``)."""

    def __init__(self, expected: str | None, active: str | None) -> None:
        super().__init__(f"edit was based on {expected}, active is {active}")
        self.expected, self.active = expected, active


def run_put_decision_config(
    cfg: DecisionConfig, s: Settings, *, actor: str, base_version: str | None = None, audit_detail: str = ""
) -> DecisionConfig:
    """PUT/PATCH /v1/settings/decision-config: a new configuration version for the current CHAMPIONs, active immediately.

    The version is issued by the service (the next dc-NNNN), based_on = the previous active one. The configuration's
    models must match the CHAMPIONs (otherwise ContractMismatch).

    ``base_version`` is a conditional write: this version must be the active one. The check and the switch of the active
    version are one registry transaction (files: flock, Postgres: ``SELECT … FOR UPDATE``), so even across
    several processes one of the concurrent edits gets :class:`ConfigVersionConflict` (409)
    instead of being silently lost. On a conflict the new version stays in the version list as inactive.
    ``audit_detail`` goes to the registry and audit event (a change despite control cases, ti.api.config_guard).
    """
    rel = registry.active_release(_reg(s))
    if rel.models is None:
        raise registry.RegistryError("no CHAMPION for all three models: nothing to bind the configuration to")
    check_config_models(cfg, rel.models)
    if base_version is not None and rel.decision_config_version != base_version:
        raise ConfigVersionConflict(base_version, rel.decision_config_version)
    configs = storage(s).decision_configs
    with _ID_LOCK:
        version = configs.next_version()
        new = cfg.model_copy(
            update={"version": version, "created_at": _now(), "based_on": rel.decision_config_version or cfg.based_on}
        )
        configs.add(new)  # version already taken by another process → StorageConflict (409)
    reg = _reg(s)
    with reg.transaction() as state:
        if base_version is not None and state.active_decision_config != base_version:
            raise ConfigVersionConflict(base_version, state.active_decision_config)
        registry.set_active_decision_config(reg, version, actor=actor, detail=audit_detail)  # same transaction
    return new


def run_simulate(config: DecisionConfig | None, s: Settings) -> ThresholdFitReport:
    """POST /v1/settings/decision-config/simulate: a configuration (the active one by default) on the fraud model's history."""
    rel = registry.active_release(_reg(s))
    if rel.models is None:
        raise registry.RegistryError("no CHAMPION: nothing to simulate on")
    cfg = config or active_decision_config(s)
    if cfg is None:
        raise registry.RegistryError("no active decision configuration")
    check_config_models(cfg, rel.models)
    table_dir, scores = _fraud_scores(rel.models.fraud, s)
    return decision.simulate(table_dir, scores, cfg)


# ---------------------------------------------------------------------------
# Decision path
# ---------------------------------------------------------------------------


ScoredHook = Callable[[Path], None]
"""Called with the directory of the scored accounts table (while it exists): mule alerts."""


def _compute_mule_scores(
    dataset_dir: Path, mule_runner: ModelRunner, grid: datetime, on_scored: ScoredHook | None = None
) -> dict[str, float]:
    """Account feature snapshot at grid time ``grid`` → model 3 → account_id → mule_score."""
    with tempfile.TemporaryDirectory() as tmp:
        snap = features.build_feature_table(
            dataset_dir, SubjectType.ACCOUNT, Path(tmp), as_of=grid, with_labels=False
        )
        scored = mule.score_accounts(Path(tmp) / snap.feature_table_id, mule_runner, Path(tmp))
        scored_dir = Path(tmp) / scored.feature_table_id
        if on_scored is not None:
            try:
                on_scored(scored_dir)
            except Exception:  # noqa: BLE001 - alerts do not interfere with scores and decisions
                log.exception("mule alerts not built")
        return dict(mule.latest_scores(scored_dir))


def _load_mule_scores(
    store: OnlineStore, dataset_dir: Path, mule_runner: ModelRunner, as_of: datetime | None,
    on_scored: ScoredHook | None = None,
) -> datetime:
    """Model 3 scores at grid time (midnight UTC ≤ as_of) → the online store with that timestamp
    (the same grid as the offline accounts table). Returns the grid time."""
    grid = features.mule_grid_moment(as_of or _now())
    scores = (_compute_mule_scores(dataset_dir, mule_runner, grid, on_scored) if on_scored is not None
              else _compute_mule_scores(dataset_dir, mule_runner, grid))
    store.load_mule_scores(scores, as_of=grid)
    return grid


# ---------------------------------------------------------------------------
# Labels, mule alerts, watchlist
# ---------------------------------------------------------------------------

_ALERTS_LOCK = threading.Lock()


def all_labels(s: Settings, dataset_id: str | None = None) -> list[LabelRow]:
    """Labels of the engine history (SERVING, or ``dataset_id``) and of the POST /v1/serving/labels store (duplicates do no
    harm: the consumer picks the effective label by known_at)."""
    out: list[LabelRow] = []
    ds = dataset_id or serving_dataset_id(s)
    if ds is not None:
        f = paths.dataset_dir(ds, s.data_root) / LABELS_FILE
        if f.exists():
            out.extend(read_labels(f))
    store_dir = paths.labels_dir(s.data_root)
    if store_dir.exists():
        out.extend(read_labels(store_dir))
    return out


def run_mule_alerts(
    s: Settings, scored_dir: Path, runner: ModelRunner, policy: AccountPolicy, *,
    dataset_id: str | None = None, now: datetime | None = None,
) -> list[MuleAlert]:
    """New alerts from the scored accounts table → ``mule/alerts.jsonl``. A NOT_MULE label on an account
    (like a dismissed alert) suppresses alerts for ``policy.dismissed_suppress_days`` days:
    the account is not above MONITOR until there is a new complaint (mule.build_alerts)."""
    path = paths.mule_alerts_path(s.data_root)
    with _ALERTS_LOCK:
        existing = effective_alerts(mule.read_alerts(path), all_labels(s, dataset_id))
        new = mule.build_alerts(scored_dir, policy, model=runner, existing=existing,
                                labels=all_labels(s, dataset_id), now=now)
        if new:
            path.parent.mkdir(parents=True, exist_ok=True)
            mule.append_alerts(path, new)
    if new:
        log.info("mule alerts: %d new", len(new))
    return new


def effective_alerts(alerts: Sequence[MuleAlert], labels: Sequence[LabelRow]) -> list[MuleAlert]:
    """Alert status taking into account labels after its creation: OPEN + account label NOT_MULE → DISMISSED,
    MULE → CONFIRMED (the case outcome arrives as a label; the alerts file is only appended to)."""
    latest: dict[str, LabelRow] = {}
    for row in labels:
        if row.subject_type != SubjectType.ACCOUNT:
            continue
        prev = latest.get(row.subject_id)
        if prev is None or to_aware(row.known_at) >= to_aware(prev.known_at):
            latest[row.subject_id] = row
    out: list[MuleAlert] = []
    for a in alerts:
        lab = latest.get(a.account_id)
        if a.status == MuleAlertStatus.OPEN and lab is not None and to_aware(lab.known_at) >= to_aware(a.created_at):
            status = MuleAlertStatus.DISMISSED if lab.label == "NOT_MULE" else (
                MuleAlertStatus.CONFIRMED if lab.label == "MULE" else a.status)
            a = a.model_copy(update={"status": status})
        out.append(a)
    return out


def apply_watchlist(
    snap: OnlineSnapshot, request: PaymentRequest, index: "watchlist_pkg.WatchlistIndex", iban_hash_key: bytes
) -> OnlineSnapshot:
    """Watchlist entries (POST /v1/serving/watchlist) → the ``payee_on_watchlist`` fact for the decision layer's
    watchlist rule. The online store's MULE label works as before. The payee's age for a
    watchlist entry is unknown (no first payment time), so it is treated as recent: HOLD."""
    facts = snap.facts
    if facts.is_own_account or facts.payee_on_watchlist:
        return snap
    ih = getattr(request, "creditor_iban_hash", None)
    if not ih and request.creditor_iban:
        ih = hash_iban(request.creditor_iban, iban_hash_key)
    hit = index.match(iban_hash=ih, account_id=facts.payee_account_id, remittance_info=request.remittance_info)
    if hit is None:
        return snap
    new = facts.model_copy(update={"payee_on_watchlist": True, "payee_established": False})
    return snap.model_copy(update={"facts": new})


def _check_fingerprint(dataset_id: str, s: Settings) -> None:
    if read_dataset_manifest(paths.dataset_dir(dataset_id, s.data_root)).iban_key_fingerprint != iban_key_fingerprint(
        s.iban_hash_key
    ):
        raise ContractMismatch(f"{dataset_id}: IBAN hashed with a different key ({paths.IBAN_KEY_ENV})")


class NotReady(Exception):
    """Decisions are not being made (HTTP 503 ``not_ready``): the released models are not loaded (no CHAMPION,
    the package failed to load, incompatible version), or a model crashed on this request. Nothing is written
    to the decision log. ``reason`` is a short reason without details (visible even without a key),
    ``detail`` is the error text (only with a key)."""

    NO_RELEASE = "no released models (CHAMPION)"
    LOAD_FAILED = "released models failed to load"
    MODEL_FAILED = "model did not respond on this request"

    def __init__(self, reason: str, detail: str | None = None) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class EngineStatus(BaseModel):
    """What is making decisions right now (for /healthz and the process log). There is no engine without models."""

    models: ModelVersions | None = None
    decision_config_version: str | None = None
    dataset_id: str | None = None
    loaded_at: datetime
    load_seconds: float | None = None
    mule_scores_as_of: datetime | None = None
    """Grid time (midnight UTC) for which model 3 scores are loaded."""
    serving_datasets: list[str] = Field(default_factory=list)
    """SERVING versions in the engine history; when a new one appears, the engine is rebuilt without retraining."""
    history_empty: bool = True
    """The engine history is empty (no SERVING versions): decisions are made as for customers without history."""
    history_customers: int = 0
    history_accounts: int = 0
    """Customers and accounts in the engine history (``dataset_id``)."""


class DecisionMemory:
    """The process's decisions by decision_id and payment_id. One per Service: survives an engine
    reload (promote, rollback, configuration PUT). Anything not in memory is looked up in the decision log
    (``journal``, DecisionLogStore), so answers to questions and repeated /v1/serving/decisions work even
    after a process restart. Memory holds the last ``limit`` records.
    """

    def __init__(self, journal: DecisionLogStore | None, *, limit: int = 1_000) -> None:
        self.journal = journal
        self.limit = limit
        self.lock = threading.RLock()
        self._records: OrderedDict[str, DecisionRecord] = OrderedDict()
        self._by_payment: dict[str, str] = {}

    def get(self, decision_id: str) -> DecisionRecord | None:
        with self.lock:
            rec = self._records.get(decision_id)
            if rec is None and self.journal is not None:
                rec = self.journal.get(decision_id)
            return rec

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        with self.lock:
            decision_id = self._by_payment.get(payment_id)
            if decision_id is not None:
                return self.get(decision_id)
            if self.journal is None:
                return None
            rec = self.journal.by_payment(payment_id)
            if rec is not None:
                self._by_payment[payment_id] = rec.decision_id
            return rec

    def remember(self, record: DecisionRecord) -> None:
        with self.lock:
            self._by_payment.setdefault(record.payment_id, record.decision_id)
            self._records[record.decision_id] = record
            self._records.move_to_end(record.decision_id)
            while len(self._records) > self.limit:
                self._records.popitem(last=False)

    def forget_all(self) -> None:
        """After a subject is erased: the in-memory records are stale (the log is anonymised); re-read from the log."""
        with self.lock:
            self._records.clear()
            self._by_payment.clear()


class DecisionEngine:
    """Online features → predict → decision layer → log. One per process; calls are serialised.

    Always with the release models: there is no "decisions without models" mode. If it does not build, :class:`NotReady`
    (the service answers 503 to decisions, everything else works)."""

    RECENT_LIMIT = 1_000
    """Decisions kept in process memory (~26 KB each: features and the request). Older ones come from the decision log: lookup
    there is by index (files: line offset; Postgres: index on decision_id / payment_id), not by scan."""
    MULE_RETRY_SECONDS = 600
    """Recomputing model 3 scores failed: the next attempt for the same midnight is no sooner than this."""

    def __init__(
        self,
        store: OnlineStore,
        runners: dict[ModelName, ModelRunner],
        config: DecisionConfig,
        journal: DecisionLogStore | None,
        *,
        dataset_id: str | None = None,
        memory: DecisionMemory | None = None,
        iban_hash_key: bytes = b"",
    ) -> None:
        loaded = ModelVersions(
            fraud=runners[ModelName.FRAUD].version,
            scam_type=runners[ModelName.SCAM_TYPE].version,
            mule=runners[ModelName.MULE].version,
        )
        check_config_models(config, loaded)
        for r in runners.values():
            if r.feature_set_version != store.feature_set_version:
                raise ContractMismatch(
                    f"{r.version}: feature_set_version {r.feature_set_version} ≠ online {store.feature_set_version}"
                )
        self.store = store
        self.runners = runners
        self.config = config
        self.journal = journal
        """Decision log; None: decisions are not written (control cases)."""
        self.status = EngineStatus(
            models=config.models,
            decision_config_version=config.version,
            dataset_id=dataset_id,
            loaded_at=_now(),
        )
        self._lock = threading.Lock()
        self.memory = memory if memory is not None else DecisionMemory(journal, limit=self.RECENT_LIMIT)
        self.service_mode: Callable[[], DecisionMode] | None = None
        """Service mode (SHADOW/LIVE) at decision time; None: not taken into account (control cases)."""
        self.iban_hash_key = iban_hash_key
        self.clock = _now
        """Current time for the model 3 score day rollover (substituted in tests)."""
        self._mule_source: tuple[Path, ModelRunner] | None = None
        self._mule_grid: datetime | None = None
        self._mule_lock = threading.Lock()
        self._mule_thread: threading.Thread | None = None
        self._mule_failed: tuple[datetime, datetime] | None = None
        self._on_scored: ScoredHook | None = None
        """Live engine: after the accounts are scored, mule alerts are built (run_mule_alerts)."""
        self.watchlist: Callable[[], watchlist_pkg.WatchlistIndex] | None = None
        """Active watchlist entries (store); None: only the online store's MULE labels."""
        self.serving_key: tuple[str, ...] = ()
        """SERVING versions present at build time (Service checks them and rebuilds the engine)."""

    @classmethod
    def build(
        cls,
        s: Settings,
        *,
        models_versions: ModelVersions,
        config: DecisionConfig,
        dataset_id: str | None,
        as_of: datetime | None = None,
        log: bool = True,
        memory: DecisionMemory | None = None,
    ) -> "DecisionEngine":
        """``dataset_id`` is the engine history (SERVING); None: empty history: an online store without
        customers, no model 3 scores, decisions as for customers without history."""
        root = s.data_root
        runners = {ModelName(n): models_load(paths.model_package_dir(v, root)) for n, v in models_versions.as_dict().items()}
        if dataset_id is None:
            store: OnlineStore = features.empty_online_store(iban_hash_key=s.iban_hash_key, as_of=as_of)
            engine = cls(store, runners, config, storage(s).decisions if log else None, dataset_id=None,
                         memory=memory, iban_hash_key=s.iban_hash_key)
            return engine
        ds_dir = paths.dataset_dir(dataset_id, root)
        _check_fingerprint(dataset_id, s)
        store = features.build_online_store(ds_dir, iban_hash_key=s.iban_hash_key, as_of=as_of)
        on_scored: ScoredHook | None = None
        if as_of is None and log:  # live engine: mule alerts at every grid midnight
            mule_runner, policy = runners[ModelName.MULE], config.account_policy

            def on_scored(scored_dir: Path) -> None:
                run_mule_alerts(s, scored_dir, mule_runner, policy, dataset_id=dataset_id)
        grid = _load_mule_scores(store, ds_dir, runners[ModelName.MULE], as_of, on_scored)
        engine = cls(store, runners, config, storage(s).decisions if log else None, dataset_id=dataset_id,
                     memory=memory, iban_hash_key=s.iban_hash_key)
        engine._mule_grid = grid
        engine._on_scored = on_scored
        engine.status.mule_scores_as_of = grid
        rows = read_dataset_manifest(ds_dir).entities
        engine.status.history_empty = False
        engine.status.history_customers = rows["customers"].rows if "customers" in rows else 0
        engine.status.history_accounts = rows["accounts"].rows if "accounts" in rows else 0
        if as_of is None:  # live engine: scores are recomputed at the day rollover
            engine._mule_source = (ds_dir, runners[ModelName.MULE])
        return engine

    @classmethod
    def from_registry(cls, s: Settings, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Current release: CHAMPION of all three models + the active configuration + the engine history (SERVING
        versions only; if there are none or they were hashed with a different key, the history is empty)."""
        return cls.from_release(s, registry.active_release(_reg(s)), memory=memory)

    @classmethod
    def from_release(cls, s: Settings, rel: ActiveRelease, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Engine of release ``rel`` (does not read the registry: this is how promote checks a release
        before writing). If it does not build → exception."""
        if rel.models is None or rel.decision_config_version is None:
            raise RuntimeError("no released model: run `ti bootstrap <directory>` or approve/promote")
        root = s.data_root
        cfg = storage(s).decision_configs.get(rel.decision_config_version)
        check_config_models(cfg, rel.models)
        serving = serving_dataset_ids(s)
        dataset_id = serving_dataset_id(s)  # history: SERVING only; None means empty
        if dataset_id is None:
            log.warning("engine history is empty: no SERVING versions; decisions as for customers without history "
                        "(upload customer data: POST /v1/serving/datasets)")
        else:
            try:
                _check_fingerprint(dataset_id, s)
            except ContractMismatch as exc:
                log.error("engine history %s unusable (%s): working with empty history", dataset_id, exc)
                dataset_id = None
        engine = cls.build(s, models_versions=rel.models, config=cfg, dataset_id=dataset_id, memory=memory)
        engine.serving_key = tuple(serving)
        if dataset_id is not None:
            engine.status.serving_datasets = serving
        return engine

    @classmethod
    def load(
        cls, s: Settings, *, log_decisions: bool = True, memory: DecisionMemory | None = None
    ) -> "DecisionEngine":
        """Current release. No CHAMPION or the release failed to build → :class:`NotReady` (decisions are not
        made; the service answers 503, everything else works)."""
        t0 = time.perf_counter()
        rel = registry.active_release(_reg(s))
        if rel.models is None or rel.decision_config_version is None:
            raise NotReady(NotReady.NO_RELEASE, "run `ti bootstrap <directory>` or approve/promote")
        try:
            engine = cls.from_registry(s, memory=memory)
        except Exception as exc:  # noqa: BLE001 - any cause: decisions are not made
            log.exception("release %s failed to load: decisions not accepted", format_release(rel))
            raise NotReady(NotReady.LOAD_FAILED, f"{format_release(rel)}: {type(exc).__name__}: {exc}") from exc
        if not log_decisions:  # no log means no mule alerts either
            engine.journal = None
            engine._on_scored = None
        engine.status.load_seconds = round(time.perf_counter() - t0, 3)
        mode = current_service_mode(s).mode  # CLI: mode at startup; Service substitutes its own
        engine.service_mode = lambda: mode
        engine.watchlist = watchlist_pkg.WatchlistCache(  # Service substitutes the shared one
            storage(s).watchlist, alias=audit_pkg.Pseudonymizer(s.iban_hash_key)).index
        log.info("release loaded: %s @ %s", engine.status.models, engine.status.decision_config_version)
        return engine

    # ------------------------------------------------------------------ model 3 scores
    def _maybe_refresh_mule(self) -> None:
        """Lazy check at decision time: if the current grid midnight is newer than the loaded one, model 3
        scores are recomputed in a background thread (one at a time). Decisions do not wait: until the recompute ends
        the previous scores apply while they are within the 24 h window (otherwise payee/sender_mule_score = NaN)."""
        if self._mule_source is None:
            return
        now = self.clock()
        grid = features.mule_grid_moment(now)
        with self._mule_lock:
            if self._mule_grid is not None and grid <= self._mule_grid:
                return
            if self._mule_thread is not None and self._mule_thread.is_alive():
                return
            if (self._mule_failed is not None and self._mule_failed[0] == grid
                    and (now - self._mule_failed[1]).total_seconds() < self.MULE_RETRY_SECONDS):
                return
            self._mule_thread = threading.Thread(
                target=self._refresh_mule, args=(grid,), name=f"mule-{grid.date().isoformat()}", daemon=True
            )
            self._mule_thread.start()

    def _refresh_mule(self, grid: datetime) -> None:
        assert self._mule_source is not None
        dataset_dir, runner = self._mule_source
        t0 = time.perf_counter()
        try:
            hook = self._on_scored
            scores = (_compute_mule_scores(dataset_dir, runner, grid, hook) if hook is not None
                      else _compute_mule_scores(dataset_dir, runner, grid))
        except Exception:  # noqa: BLE001 - decisions continue on the previous scores
            log.exception("recomputing model 3 scores at %s failed", grid.isoformat())
            with self._mule_lock:
                self._mule_failed = (grid, self.clock())
            return
        with self._lock:  # a short store write between decisions
            self.store.load_mule_scores(scores, as_of=grid)
            drop = getattr(self.store, "drop_mule_scores_before", None)
            if drop is not None:  # scores older than the previous midnight no longer get into "now" snapshots
                drop(grid - timedelta(days=1))
        with self._mule_lock:
            self._mule_grid = max(self._mule_grid, grid) if self._mule_grid is not None else grid
            self.status.mule_scores_as_of = self._mule_grid
            self._mule_failed = None
        log.info("model 3 scores recomputed at %s: %d accounts in %.1f s", grid.isoformat(), len(scores),
                 time.perf_counter() - t0)

    def wait_mule_refresh(self, timeout: float | None = None) -> None:
        """Wait for the background recompute of model 3 scores, if one is running (tests, shutdown)."""
        th = self._mule_thread
        if th is not None:
            th.join(timeout)

    # ------------------------------------------------------------------ decisions
    def decide_record(self, request: PaymentRequest) -> DecisionRecord:
        """Decision on a request. Idempotent by payment_id: a repeat (including after an engine reload
        or a process restart) returns the earlier record and does not write to the log a second time.
        The request goes to the log and to memory without the plain IBAN (redact_decision_record).

        ``latency_ms`` of the response is the whole request time in the engine: waiting in the decision queue, the repeat check,
        features, models, decision layer, log and audit writes, history update. The log holds the
        time as of the write (without the write itself and the history update)."""
        t0 = time.perf_counter()
        self._maybe_refresh_mule()
        with self.memory.lock, self._lock:
            prev = self.memory.by_payment(request.payment_id)
            if prev is not None:
                log.info("repeat payment %s: previous decision %s", request.payment_id, prev.decision_id)
                return prev
            snap = self.store.snapshot(request)
            snap = self._with_watchlist(snap, request)
            fraud = scam = None
            if not snap.facts.is_own_account:
                try:
                    fraud = self.runners[ModelName.FRAUD].predict(snap.features)
                    scam = self.runners[ModelName.SCAM_TYPE].predict(snap.features)
                except Exception as exc:  # noqa: BLE001 - no silent ALLOW: no decision is made, the log is not written
                    log.exception("model did not respond on payment %s", request.payment_id)
                    raise NotReady(NotReady.MODEL_FAILED, f"{type(exc).__name__}: {exc}") from exc
            record = decision.decide(request, snap, fraud, scam, self.config)
            final = record.decision.mode
            if self.service_mode is not None and self.service_mode() == DecisionMode.SHADOW:
                final = DecisionMode.SHADOW  # SHADOW if it is in the service mode, the configuration or the request
            record.decision = with_mode(record.decision, final)
            record = redact_decision_record(record, self.iban_hash_key)
            record.decision.latency_ms = int((time.perf_counter() - t0) * 1000)
            if self.journal is not None:
                self.journal.append([record])
            # the customer's and payee's history follows what the bank applied: in SHADOW (applied_action =
            # ALLOW) the payment is executed immediately and enters the history as ALLOW; the log has both fields
            self.store.record_decision(request, applied_decision(record.decision))
            out = record.model_copy(update={"decision": record.decision.model_copy(
                update={"latency_ms": int((time.perf_counter() - t0) * 1000)})})
            self.memory.remember(out)  # a repeated payment gets the same answer as the first one
            return out

    def _with_watchlist(self, snap: OnlineSnapshot, request: PaymentRequest) -> OnlineSnapshot:
        if self.watchlist is None:
            return snap
        try:
            index = self.watchlist()
        except Exception:  # noqa: BLE001 - store unavailable: the online store's MULE labels remain
            log.exception("watchlist not read; decision without watchlist entries")
            return snap
        return apply_watchlist(snap, request, index, self.iban_hash_key)

    def decide(self, request: PaymentRequest) -> Decision:
        return self.decide_record(request).decision

    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> Decision:
        """The customer's answers to questions (they can only raise the decision); writes CHALLENGE_ANSWERED to the log."""
        with self.memory.lock, self._lock:
            rec = self.memory.get(decision_id)
            if rec is None:
                raise FileNotFoundError(f"decision {decision_id} not found in process memory or in the decision journal")
            new = redact_decision_record(decision.apply_challenge_answers(rec, answers, self.config), self.iban_hash_key)
            new.decision = with_mode(new.decision, rec.decision.mode)  # the mode is the one the decision was made in
            if self.journal is not None:
                self.journal.append([new])
            self.memory.remember(new)
            return new.decision

    def add_labels(self, rows: Sequence[LabelRow]) -> None:
        with self._lock:
            self.store.add_labels(rows)

    def record_outcome(
        self, payment_id: str, outcome: "OutcomeKind", occurred_at: datetime, *, events_dir: Path, outcomes: "OutcomeLog"
    ) -> "OutcomeResult":
        """Outcome of the payment order the engine decided on (see :func:`record_outcome`)."""
        with self.memory.lock, self._lock:  # same lock order as in decide_record
            return record_outcome(payment_id, outcome, occurred_at, memory=self.memory, store=self.store,
                                  iban_hash_key=self.iban_hash_key, events_dir=events_dir, outcomes=outcomes)


def applied_decision(d: Decision) -> Decision:
    """Decision for the online store: ``decision`` = ``applied_action`` (what the bank actually applied).
    In SHADOW a payment stopped by the service is executed immediately, so in the history it is ALLOW."""
    if d.decision == d.applied_action:
        return d
    return d.model_copy(update={"decision": d.applied_action})


def record_outcome(
    payment_id: str, outcome: "OutcomeKind", occurred_at: datetime, *, memory: DecisionMemory,
    store: OnlineStore | None, iban_hash_key: bytes, events_dir: Path, outcomes: "OutcomeLog",
) -> "OutcomeResult":
    """Payment order outcome (POST /v1/serving/payments/{id}/outcome).

    The payment order row with the outcome (and its session) is appended to the event store, so that the
    current dataset and the offline feature computation see it. The row's known_at is when the payment entered the history
    online. This is determined by ``applied_action`` (what the bank applied), not ``decision``: ALLOW / WARN, and in
    SHADOW any decision, → requested_at (entered immediately); stopped ones → ``occurred_at``.
    Then the online store (``store``; None: models not loaded, only events are written):
    EXECUTED → confirm_execution(known_at); CANCELLED / REJECTED → cancel_payment (offline such
    outcomes are excluded, EXCLUDED_OUTCOMES). Repeating the same outcome writes nothing; a different outcome for
    the same payment → OutcomeConflict.
    """
    stored_outcome = OUTCOME_TO_PAYMENT[outcome]
    with memory.lock:
        rec = memory.by_payment(payment_id)
        if rec is None:
            raise FileNotFoundError(f"no decision for payment {payment_id} in process memory or in the journal")
        request = redact_payment_request(rec.request, iban_hash_key)
        requested_at = to_aware(request.requested_at)
        occurred_at = to_aware(occurred_at)
        if occurred_at < requested_at:
            raise ValueError(f"occurred_at {occurred_at.isoformat()} is earlier than requested_at {requested_at.isoformat()}")
        action = PaymentAction(rec.decision.decision)
        stopped = PaymentAction(rec.decision.applied_action) not in features.RECORD_IMMEDIATELY
        prev = outcomes.get(payment_id)
        if prev is not None:
            if prev != stored_outcome.value:
                raise OutcomeConflict(f"outcome {prev} already recorded for payment {payment_id}")
            return OutcomeResult(payment_id=payment_id, decision_id=rec.decision_id, decision=action,
                                 outcome=outcome, occurred_at=occurred_at, history="unchanged", repeated=True)
        known_at = occurred_at if stopped else requested_at
        facts_eur = rec.facts.amount_eur if rec.facts is not None else None
        write_outcome_events(events_dir, request, stored_outcome, known_at=known_at,
                             amount_eur=facts_eur, iban_hash_key=iban_hash_key)
        outcomes.remember(payment_id, stored_outcome.value)
        history: Literal["added", "removed", "unchanged"] = "unchanged"
        if store is None:
            log.warning("outcome %s of payment %s: models not loaded, recorded in events only", outcome, payment_id)
        elif outcome == "EXECUTED":
            history = "added" if store.confirm_execution(payment_id, executed_at=known_at, request=request) \
                else "unchanged"
        else:  # a stopped payment was not in the history: only the pending state is removed
            removed = store.cancel_payment(payment_id)
            history = "removed" if removed and not stopped else "unchanged"
        log.info("outcome %s of payment %s (decision %s): history %s", outcome, payment_id, action.value, history)
        return OutcomeResult(payment_id=payment_id, decision_id=rec.decision_id, decision=action, outcome=outcome,
                             occurred_at=occurred_at, history=history, repeated=False)


# ---------------------------------------------------------------------------
# Payment order outcome (POST /v1/serving/payments/{payment_id}/outcome)
# ---------------------------------------------------------------------------

OutcomeKind = Literal["EXECUTED", "CANCELLED", "REJECTED"]
OUTCOME_TO_PAYMENT: dict[str, PaymentOutcome] = {
    "EXECUTED": PaymentOutcome.EXECUTED,
    "CANCELLED": PaymentOutcome.CANCELLED_BY_CUSTOMER,
    "REJECTED": PaymentOutcome.REJECTED,
}


class OutcomeConflict(Exception):
    """A different outcome has already been recorded for the payment (HTTP 409)."""


class OutcomeResult(BaseModel):
    payment_id: str
    decision_id: str
    decision: PaymentAction
    outcome: OutcomeKind
    occurred_at: datetime
    history: Literal["added", "removed", "unchanged"]
    """What happened to the customer's and payee's online history: added = the payment entered (execution
    of a stopped one confirmed), removed = excluded (non-executed outcome), unchanged = no changes."""
    repeated: bool = False
    """The same outcome was already recorded: nothing changed."""


def to_aware(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


class OutcomeLog:
    """Recorded outcomes: payment_id → PaymentOutcome. On first access it is restored from the
    event store (``events/payments/*.parquet``), so a repeat is idempotent even after a restart."""

    def __init__(self, events_dir: Path) -> None:
        self.events_dir = events_dir
        self._map: dict[str, str] | None = None
        self.lock = threading.Lock()

    def _load(self) -> dict[str, str]:
        if self._map is None:
            out: dict[str, str] = {}
            for f in paths.sort_numbered((self.events_dir / "payments").glob("*.parquet")):
                t = pq.read_table(f, columns=[c for c in ("payment_id", "outcome") if c in pq.read_schema(f).names])
                if "outcome" not in t.column_names:
                    continue
                for pid, oc in zip(t.column("payment_id").to_pylist(), t.column("outcome").to_pylist()):
                    if pid and oc:
                        out[pid] = oc
            self._map = out
        return self._map

    def get(self, payment_id: str) -> str | None:
        with self.lock:
            return self._load().get(payment_id)

    def remember(self, payment_id: str, outcome: str) -> None:
        with self.lock:
            self._load()[payment_id] = outcome

    def reset(self) -> None:
        """After a subject is erased: restore from the event store again."""
        with self.lock:
            self._map = None


def _parquet_bytes(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def write_outcome_events(
    events_dir: Path,
    request: PaymentRequest,
    outcome: PaymentOutcome,
    *,
    known_at: datetime,
    amount_eur: float | None,
    iban_hash_key: bytes,
) -> None:
    """The payment order row with the outcome and its session row → event store (stored form, without
    the plain IBAN). The session is needed for the payments.session_id reference in the current dataset; its
    known_at = requested_at, as for the online request session."""
    session_row, payment_row = payment_event_rows(request, outcome, known_at=known_at, amount_eur=amount_eur,
                                                  iban_hash_key=iban_hash_key)
    for entity, row in (("sessions", session_row), ("payments", payment_row)):
        schema = arrow_schema(entity, stored=True)
        table = pa.Table.from_pylist([{f.name: row.get(f.name) for f in schema}], schema=schema)
        datasets.append_events(events_dir, entity, _parquet_bytes(table), iban_hash_key=iban_hash_key,
                               fmt="parquet", now=max(_now(), to_aware(known_at)))


def payment_event_rows(
    request: PaymentRequest,
    outcome: PaymentOutcome | None,
    *,
    known_at: datetime,
    amount_eur: float | None,
    iban_hash_key: bytes,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(session row, payment order row) of a request in stored form; ``outcome`` None: no outcome reported."""
    req = redact_payment_request(request, iban_hash_key)
    t = to_aware(req.requested_at)
    if amount_eur is None:
        if req.currency.upper() != "EUR":
            raise ValueError(f"{req.payment_id}: no EUR amount for currency {req.currency}")
        amount_eur = float(req.amount)
    sess = req.session
    session_row = {
        "session_id": sess.session_id, "customer_id": req.customer_id, "device_id": req.device_id,
        "login_at": to_aware(sess.login_at), "payee_added_in_session": sess.payee_added_in_session,
        "iban_pasted": sess.iban_pasted, "limit_changed_in_session": sess.limit_changed_in_session,
        "password_reset_last_7d": sess.password_reset_last_7d, "on_active_call": sess.on_active_call,
        "remote_access_active": sess.remote_access_active, "screen_sharing_active": sess.screen_sharing_active,
        "ip_country": sess.ip_country, "vpn_or_proxy": sess.vpn_or_proxy,
        "session_duration_s": sess.session_duration_s, "amount_pasted": sess.amount_pasted,
        "event_time": to_aware(sess.login_at), "known_at": t,
    }
    payment_row = {
        "payment_id": req.payment_id, "customer_id": req.customer_id, "debtor_account_id": req.debtor_account_id,
        "amount": float(req.amount), "currency": req.currency, "amount_eur": float(amount_eur),
        "creditor_iban_hash": req.creditor_iban_hash, "creditor_country": req.creditor_country,
        "creditor_bank_code": req.creditor_bank_code, "creditor_name": req.creditor_name,
        "creditor_bic": req.creditor_bic, "remittance_info": req.remittance_info,
        "payment_type": req.payment_type.value, "vop_result": req.vop_result.value,
        "vop_overridden": req.vop_overridden, "channel": req.channel.value, "device_id": req.device_id,
        "session_id": sess.session_id, "requested_at": t, "mode": req.mode.value if req.mode else None,
        "bank_fraud_score": req.bank_fraud_score, "outcome": outcome.value if outcome is not None else None,
        "transaction_id": None,
        # supplier details are hashes only (as in the decision log): the offline supplier_* features see
        # the same supplier as online
        "supplier_id_hash": req.supplier_id_hash, "supplier_name_hash": req.supplier_name_hash,
        "event_time": t, "known_at": max(to_aware(known_at), t),
    }
    return session_row, payment_row


# ---------------------------------------------------------------------------
# Service mode SHADOW / LIVE (GET/PUT /v1/settings/mode)
# ---------------------------------------------------------------------------


class ModeConflict(Exception):
    """Switching to LIVE is not possible (HTTP 409): there are no released models or they are not loaded."""


def _initial_mode(s: Settings, ready: bool) -> ServiceModeState:
    """There is no mode in the store yet. A new installation (no CHAMPION): SHADOW. An installation where a release
    was already active before the service mode existed and loads (``ready``) keeps the previous
    behaviour: LIVE; a release exists but did not load (e.g. the registry was moved to Postgres, but the model
    packages are not in TI_DATA_DIR): SHADOW."""
    rel = registry.active_release(_reg(s))
    if rel.models is not None and ready:
        return ServiceModeState(mode=DecisionMode.LIVE, changed_at=_now(), changed_by="system",
                                reason="existing installation with a release: previous behavior (LIVE)")
    if rel.models is not None:
        return ServiceModeState(mode=DecisionMode.SHADOW, changed_at=_now(), changed_by="system",
                                reason="release exists but models failed to load: SHADOW until checked")
    return ServiceModeState(mode=DecisionMode.SHADOW, changed_at=_now(), changed_by="system",
                            reason="new installation")


SHADOW_MODE_NOTICE = ("SHADOW mode: decisions are computed and written to the journal, but applied_action is always ALLOW; "
                      "the service stops nothing. To apply decisions: PUT /v1/settings/mode "
                      "{\"mode\": \"LIVE\"} (admin key).")


def mode_notice(mode: DecisionMode | ServiceModeState) -> str | None:
    """A warning for people when the mode is SHADOW (None: LIVE)."""
    m = mode.mode if isinstance(mode, ServiceModeState) else DecisionMode(mode)
    return SHADOW_MODE_NOTICE if m == DecisionMode.SHADOW else None


def current_service_mode(s: Settings, *, persist: bool = False, ready: bool = True) -> ServiceModeState:
    """Mode from the state store; if absent, the initial one (:func:`_initial_mode`; ``ready``: whether the release
    models are loaded); with ``persist`` it is written."""
    st = storage(s).state
    raw = st.get(SERVICE_MODE_KEY)
    if raw is not None:
        return ServiceModeState.model_validate(raw)
    mode = _initial_mode(s, ready)
    if persist:
        st.set(SERVICE_MODE_KEY, mode.model_dump(mode="json"))
        log.info("service mode: %s (%s)", mode.mode.value, mode.reason)
    return mode


def live_blockers(s: Settings, not_ready: "NotReady | None" = None) -> list[str]:
    """Why LIVE is not allowed (empty: it is allowed). ``not_ready``: why the process's models are not loaded."""
    out: list[str] = []
    if registry.active_release(_reg(s)).models is None:
        out.append("no released models (CHAMPION): run approve/promote or `ti bootstrap`")
    elif not_ready is not None:
        out.append(f"models not loaded: {not_ready}")
    return out


def set_service_mode(
    s: Settings, mode: DecisionMode, *, actor: str, reason: str = "", not_ready: "NotReady | None" = None
) -> ServiceModeState:
    """Write the service mode. LIVE with :func:`live_blockers` → ModeConflict, the mode is not changed."""
    if mode == DecisionMode.LIVE:
        blockers = live_blockers(s, not_ready)
        if blockers:
            raise ModeConflict("; ".join(blockers))
    new = ServiceModeState(mode=mode, changed_at=_now(), changed_by=actor[:100], reason=reason[:500])
    before = current_service_mode(s).mode
    # audit before the write: audit failure → AuditUnavailable, the mode is not changed
    audit_event(s, "mode", actor=actor, subject=mode.value, detail={"from": before.value, "to": mode.value,
                                                                     "reason": new.reason})
    storage(s).state.set(SERVICE_MODE_KEY, new.model_dump(mode="json"))
    log.info("service mode → %s (%s)%s", mode.value, new.changed_by, f": {new.reason}" if new.reason else "")
    return new


READINESS_KEY = "service.readiness"
"""Service state: whether decisions are being made ({ready, reason, detail, mode, at, since}). Written by
:func:`record_readiness` on change; read by GET /v1/monitoring."""


def record_readiness(s: Settings, not_ready: "NotReady | None") -> dict[str, Any]:
    """Process readiness after the engine loads → service state and audit (event ``readiness``,
    role ``system``), only on change. If the service is in LIVE but the models did not load (after a restart,
    a broken package), the mode stays recorded, decisions answer 503, and this is the trace of it."""
    st = storage(s).state
    prev = st.get(READINESS_KEY) or {}
    mode = current_service_mode(s).mode.value
    now = _now().isoformat()
    cur = {"ready": not_ready is None, "reason": None if not_ready is None else not_ready.reason,
           "detail": None if not_ready is None else (not_ready.detail or "")[:500], "mode": mode}
    if all(prev.get(k) == v for k, v in cur.items()):
        return dict(prev)
    if prev.get("ready") != cur["ready"] or prev.get("reason") != cur["reason"]:
        cur["since"] = now
    else:
        cur["since"] = prev.get("since") or now
    cur["at"] = now
    if prev or not_ready is not None:  # the first "ready" record without prior history is not an event
        audit_event(s, "readiness", role="system", strict=False,
                    detail={"ready": cur["ready"], "reason": cur["reason"], "mode": mode,
                            "live_without_models": mode == DecisionMode.LIVE.value and not_ready is not None})
    if not_ready is not None and mode == DecisionMode.LIVE.value:
        log.error("service in LIVE but models not loaded (%s): decisions return 503", not_ready)
    try:
        st.set(READINESS_KEY, cur)
    except Exception:  # noqa: BLE001 - the readiness trace does not interfere with startup
        log.exception("readiness not written to service state")
    return cur


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------


def run_monitor(s: Settings) -> MonitoringSummary:
    root = s.data_root
    records: list[DecisionRecord] = []
    cursor: str | None = None
    while True:
        page = storage(s).decisions.query(cursor=cursor, limit=1000)
        records += page.items
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    labels: list[LabelRow] = []
    rel = registry.active_release(_reg(s))
    cfg = None
    if rel.models is not None and rel.decision_config_version:
        cfg = storage(s).decision_configs.get(rel.decision_config_version)
        dataset_id = read_model_manifest(paths.model_package_dir(rel.models.fraud, root)).dataset_id
        labels_path = paths.dataset_dir(dataset_id, root) / "labels.parquet"
        if labels_path.exists():
            labels = read_labels(labels_path)
    if paths.labels_dir(root).exists():
        labels += read_labels(paths.labels_dir(root))
    return monitoring.summarize(records, labels, cfg)


# ---------------------------------------------------------------------------
# bootstrap: upload directory → release in one command
# ---------------------------------------------------------------------------


class ApprovalResult(BaseModel):
    version: str
    approved: bool
    blocking_failures: list[str] = Field(default_factory=list)
    forced_approval: list[str] = Field(default_factory=list)


class BootstrapResult(BaseModel):
    """Result of `ti bootstrap`: what was done, how long it took, why it stopped."""

    dataset_id: str | None = None
    """TRAINING version of the directory (training runs on it)."""
    serving_dataset_id: str | None = None
    """SERVING version of the same directory (decision engine history)."""
    dataset_warnings: int = 0
    run: TrainingRun | None = None
    control_cases: list[ControlCaseResult] = Field(default_factory=list)
    approvals: list[ApprovalResult] = Field(default_factory=list)
    promoted: bool = False
    release: ActiveRelease | None = None
    stopped: str | None = None
    """Why the chain stopped before promote (None: it reached the end)."""
    service_mode: DecisionMode | None = None
    """Service mode after bootstrap (a new installation is SHADOW: decisions are not applied)."""
    reused: list[str] = Field(default_factory=list)
    """Versions that were already uploaded with the same content (a repeated bootstrap of the same directory):
    a second copy of the history is not created."""
    already_bootstrapped: bool = False
    """The directory is already uploaded and the active release was trained on it: nothing was done."""
    notes: list[str] = Field(default_factory=list)
    """Notes for a human (printed by `ti bootstrap`)."""
    timings_s: dict[str, float] = Field(default_factory=dict)


def run_bootstrap(
    src_dir: Path,
    s: Settings,
    *,
    actor: str,
    force: bool = False,
    params: TrainingParams | None = None,
    serving: bool = True,
) -> BootstrapResult:
    """datasets commit (twice: TRAINING and SERVING, since the circuits are independent and after bootstrap the service must
    decide right away on the directory's customers using their history) → features → training 3 → 1 → 2 (out-of-fold
    mule_score) → thresholds from budgets → control cases (on the SERVING history) → approve → promote.
    ``serving=False``: TRAINING only; the customers' history will come separately (bank database, ``ti sources bank init``);
    control cases without their customers' history are skipped.

    If any model has blocking failures (training checks, control cases),
    nothing is approved without ``force``: the result has ``stopped``. With ``force`` the approval
    is recorded in the registry as forced.
    """
    res = BootstrapResult()
    t = res.timings_s
    t_all = time.perf_counter()
    before = {m.dataset_id for m in datasets.base_datasets(paths.datasets_root(s.data_root))}
    with _timed(t, "commit"):
        report = run_commit(src_dir, s, source=f"bootstrap:{Path(src_dir).name}", purpose=DatasetPurpose.TRAINING)
    res.dataset_id = report.dataset_id
    res.dataset_warnings = sum(len(e.warnings) for e in report.entities.values())
    assert report.dataset_id is not None
    if serving:
        with _timed(t, "commit_serving"):
            sv = run_commit(src_dir, s, source=f"bootstrap:{Path(src_dir).name}", purpose=DatasetPurpose.SERVING)
        res.serving_dataset_id = sv.dataset_id
    new_ids = [d for d in (res.dataset_id, res.serving_dataset_id) if d is not None]
    res.reused = [d for d in new_ids if d in before]
    others = sorted(before - set(new_ids))
    if res.reused:
        res.notes.append(f"Directory already uploaded: {', '.join(res.reused)}; same content, no new versions "
                         "created (no second copy of the history needed).")
    if others and len(res.reused) < len(new_ids):
        res.notes.append(f"TI_DATA_DIR already had other versions ({', '.join(others)}): the new ones are merged with them "
                         "(training uses the new TRAINING version, engine history uses all SERVING ones). For a separate "
                         "installation use a new TI_DATA_DIR.")
    if len(res.reused) == len(new_ids) and _release_trained_on(s, res.dataset_id):
        res.already_bootstrapped = True
        res.promoted = True
        res.release = registry.active_release(_reg(s))
        res.service_mode = current_service_mode(s).mode
        res.notes.append("The active release is already trained on this data: bootstrap did nothing. "
                         "To retrain: POST /v1/training/runs or `ti train --dataset <id>`.")
        t["total"] = round(time.perf_counter() - t_all, 3)
        return res

    with _timed(t, "train"):
        run = run_training(report.dataset_id, s, params=params)
    res.run = run
    t.update({f"train.{k}": v for k, v in run.timings_s.items()})
    order = (ModelName.MULE, ModelName.FRAUD, ModelName.SCAM_TYPE)
    reports = {n: read_training_report(paths.model_package_dir(run.models[n], s.data_root)) for n in order}
    res.control_cases = reports[ModelName.FRAUD].control_cases
    failures = {n: reports[n].blocking_failures for n in order}
    if any(failures.values()) and not force:
        res.approvals = [ApprovalResult(version=run.models[n], approved=False, blocking_failures=failures[n]) for n in order]
        res.stopped = (
            "approve refused: blocking failures: "
            + "; ".join(f"{run.models[n]}: {', '.join(f)}" for n, f in failures.items() if f)
            + ". Retry with --force to approve despite them (recorded in the registry)."
        )
        t["total"] = round(time.perf_counter() - t_all, 3)
        return res

    with _timed(t, "approve_promote"):
        for n in order:
            v = run.models[n]
            entry = run_approve(v, s, actor=actor, force=force, reason="ti bootstrap --force" if force else "")
            res.approvals.append(ApprovalResult(version=v, approved=True, blocking_failures=failures[n],
                                                forced_approval=entry.forced_approval))
        for n in order:
            run_promote(run.models[n], s, actor=actor)
    res.promoted = True
    res.release = registry.active_release(_reg(s))
    res.service_mode = current_service_mode(s).mode
    t["total"] = round(time.perf_counter() - t_all, 3)
    return res


# ---------------------------------------------------------------------------
# Erasure at the subject's request (POST /v1/serving/subjects/{customer_id}/erase)
# ---------------------------------------------------------------------------

ERASURES_KEY = "audit.erasures"
"""Service state: subject pseudonym → [{erasure_id, at}] (repeated erasure is idempotent)."""
DATASET_ERASURES_KEY = "audit.dataset_erasures"
"""Service state: dataset_id → [erasure_id] (the mark is also in manifest.json: report, check=subject_erased)."""
RETRAIN_REQUIRED_KEY = "audit.retrain_required"
"""Service state: model version → {erasures, datasets, feature_tables, at}: "requires retraining"
(ModelEntry has no such field)."""
ERASE_PENDING_KEY = "audit.erase_pending"
"""Service state: subject pseudonym → {erasure_id, started_at, ids}: an erasure that was started and not finished.
The identifiers in plain text are needed for a retry; the record is removed on completion and is not
anonymised by the erasure itself."""
ERASED_CHECK = "subject_erased"

_DISCOVER_COLUMNS = ("customer_id", "account_id", "debtor_account_id", "payment_id", "session_id", "payee_id",
                     "transaction_id", "device_id", "iban_hash")
_COLLECT = {"account_id": "accounts", "debtor_account_id": "accounts", "payment_id": "payments",
            "session_id": "sessions", "payee_id": "payees", "transaction_id": "transactions"}
_ERASE_LOCK = threading.RLock()
"""Erasing a subject and writing data (commit, labels) do not run concurrently in one process."""


def _release_trained_on(s: Settings, dataset_id: str | None) -> bool:
    """There is an active release and all three models were trained on ``dataset_id``."""
    rel = registry.active_release(_reg(s))
    if rel.models is None or dataset_id is None:
        return False
    for v in rel.models.as_dict().values():
        entry = next((e for e in _reg(s).load().entries if e.version == v), None)
        if entry is None or entry.training_run_id is None:
            return False
        try:
            if read_training_run(entry.training_run_id, s).dataset_id != dataset_id:
                return False
        except Exception:  # noqa: BLE001 - no run or it cannot be read: assume it was not on this data
            return False
    return True


def _files_under(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in suffixes and not p.name.startswith("."))


def _write_parquet_atomic(path: Path, table: pa.Table) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _atomic_text(path: Path, text: str) -> None:
    from ti.storage._common import atomic_write_text

    atomic_write_text(path, text)


def _read_table(path: Path) -> pa.Table:
    if path.suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        return pa.Table.from_pandas(df, preserve_index=False)
    return pq.read_table(path)


def _write_table(path: Path, table: pa.Table) -> None:
    if path.suffix == ".csv":
        _atomic_text(path, table.to_pandas().to_csv(index=False))
    else:
        _write_parquet_atomic(path, table)


def _scrub_table_file(path: Path, ctx: "audit_pkg.ErasureContext", res: "audit_pkg.OwnerResult", *,
                      drop_owned: bool = True) -> tuple[int, int, int | None]:
    """An owner's table file: delete the subject's rows, replace its identifiers. → (deleted, replaced, rows after)."""
    table = _read_table(path)
    new, deleted, replaced = ctx.scrub.table(table, drop_owned=drop_owned)
    if deleted or replaced:
        res.files += 1
        res.rows_deleted += deleted
        res.values_pseudonymized += replaced
        if not ctx.dry_run:
            _write_table(path, new)
    return deleted, replaced, new.num_rows


def _scrub_json_file(path: Path, ctx: "audit_pkg.ErasureContext", res: "audit_pkg.OwnerResult", *,
                     drop_owned: bool = False) -> bool:
    """JSON / JSONL: the subject's items (drop_owned) are deleted, identifiers are replaced with pseudonyms."""
    text = path.read_text(encoding="utf-8")
    if not ctx.scrub.mentions(text):
        return False
    deleted = replaced = 0
    if path.suffix == ".jsonl":
        out = []
        for line in text.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if drop_owned and ctx.scrub.belongs(obj):
                deleted += 1
                continue
            new, d, r = ctx.scrub.json(obj, drop_owned=drop_owned)
            deleted, replaced = deleted + d, replaced + r
            out.append(json.dumps(new, ensure_ascii=False, separators=(",", ":")))
        new_text = "".join(line + "\n" for line in out)
    else:
        obj, deleted, replaced = ctx.scrub.json(json.loads(text), drop_owned=drop_owned)
        new_text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    if not (deleted or replaced):
        return False
    res.files += 1
    res.rows_deleted += deleted
    res.values_pseudonymized += replaced
    if not ctx.dry_run:
        _atomic_text(path, new_text)
    return True


def _raw_roots(s: Settings) -> list[Path]:
    root = s.data_root
    return [paths.uploads_root(root), paths.datasets_root(root), paths.labels_dir(root), paths.events_dir(root)]


def _discover_in_tables(files: Sequence[Path], ids: "audit_pkg.SubjectIds") -> dict[str, set[str]]:
    """The subject's rows (customer_id or its account) → its accounts, payments, sessions, payees, ledger entries,
    IBAN hashes of its accounts; devices only those that do not appear for other customers."""
    found: dict[str, set[str]] = {}
    mine_devices: set[str] = set()
    other_devices: set[str] = set()
    cid, accounts = ids.customer_id, ids.get("accounts")
    for f in files:
        try:
            names = pq.read_schema(f).names if f.suffix == ".parquet" else list(pd.read_csv(f, nrows=0).columns)
        except Exception:  # noqa: BLE001 - not a table
            continue
        cols = [c for c in _DISCOVER_COLUMNS if c in names]
        if not cols or not ({"customer_id", "account_id", "debtor_account_id"} & set(cols)):
            continue
        rows = (pq.read_table(f, columns=cols) if f.suffix == ".parquet"
                else pa.Table.from_pandas(pd.read_csv(f, dtype=str, usecols=cols), preserve_index=False)).to_pylist()
        for row in rows:
            by_customer = row.get("customer_id") == cid
            mine = by_customer or row.get("account_id") in accounts or row.get("debtor_account_id") in accounts
            if not mine:
                if row.get("customer_id") is not None and row.get("device_id"):
                    other_devices.add(row["device_id"])
                continue
            for col, cat in _COLLECT.items():
                v = row.get(col)
                if isinstance(v, str) and v:
                    if col == "account_id" and not by_customer:
                        continue  # a ledger entry on an account: the account is already known
                    found.setdefault(cat, set()).add(v)
            if by_customer and "account_id" in row and isinstance(row.get("iban_hash"), str):
                found.setdefault("iban_hashes", set()).add(row["iban_hash"])
            if isinstance(row.get("device_id"), str) and row["device_id"]:
                mine_devices.add(row["device_id"])
    if mine_devices - other_devices:
        found["devices"] = mine_devices - other_devices
    return found


def _eraser_datasets(s: Settings) -> "audit_pkg.Eraser":
    """Raw storage (uploads, labels, events) and dataset versions: the subject's rows are deleted;
    the manifest.json of an affected version gets the row count and the ``subject_erased`` mark."""

    def tables() -> list[Path]:
        return [f for r in _raw_roots(s) for f in _files_under(r, (".parquet", ".csv"))]

    def discover(ids: "audit_pkg.SubjectIds") -> dict[str, set[str]]:
        return _discover_in_tables(tables(), ids)

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="datasets")
        ds_root, up_root = paths.datasets_root(s.data_root), paths.uploads_root(s.data_root)
        per_dataset: dict[str, dict[str, tuple[int, int]]] = {}
        for f in tables():
            deleted, replaced, rows = _scrub_table_file(f, ctx, res)
            if not (deleted or replaced):
                continue
            if f.parent.parent == ds_root:
                per_dataset.setdefault(f.parent.name, {})[f.name] = (deleted, rows or 0)
            elif up_root in f.parents:
                res.affected.setdefault("uploads", []).append(f.relative_to(up_root).parts[0])
        for root in _raw_roots(s):
            for f in _files_under(root, (".json", ".jsonl")):
                if f.name == "manifest.json" and f.parent.parent == ds_root:
                    continue  # below, together with the mark
                # the subject's control cases are deleted entirely; everything else gets identifier replacement
                if _scrub_json_file(f, ctx, res, drop_owned=f.name == CONTROL_CASES_FILE) and f.parent.parent == ds_root:
                    per_dataset.setdefault(f.parent.name, {})
        for ds_id, changed in sorted(per_dataset.items()):
            res.affected.setdefault("datasets", []).append(ds_id)
            if not ctx.dry_run:
                _mark_dataset(ds_root / ds_id, changed, ctx)
        res.affected = {k: sorted(set(v)) for k, v in res.affected.items()}
        if not ctx.dry_run and per_dataset:
            st = storage(s).state
            marks = dict(st.get(DATASET_ERASURES_KEY) or {})
            for ds_id in per_dataset:
                marks[ds_id] = [*marks.get(ds_id, []), ctx.erasure_id]
            st.set(DATASET_ERASURES_KEY, marks)
        return res

    return audit_pkg.Eraser(owner="datasets", erase=erase, discover=discover)


def _mark_dataset(ds_dir: Path, changed: dict[str, tuple[int, int]], ctx: "audit_pkg.ErasureContext") -> None:
    """manifest.json: entity rows after the erasure, the ``subject_erased`` mark (count, expected=erasure_id)."""
    from ti.contracts import CheckIssue, write_dataset_manifest

    m = read_dataset_manifest(ds_dir)
    raw, _, _ = ctx.scrub.json(m.model_dump(mode="json", by_alias=True))
    m = type(m).model_validate(raw)
    marked = False
    for entity, ef in m.entities.items():
        if ef.file not in changed:
            continue
        deleted, rows = changed[ef.file]
        ef.rows = rows
        rep = m.report.entities.get(entity)
        if rep is not None:
            rep.rows = rows
            if deleted:
                rep.warnings.append(CheckIssue(check=ERASED_CHECK, count=deleted, expected=ctx.erasure_id))
                marked = True
    if not marked:  # only control cases or replacements were affected: mark on the first entity
        first = next(iter(m.report.entities.values()), None)
        if first is not None:
            first.warnings.append(CheckIssue(check=ERASED_CHECK, count=0, expected=ctx.erasure_id))
    write_dataset_manifest(ds_dir, m)


def _eraser_features(s: Settings) -> "audit_pkg.Eraser":
    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="features")
        root = paths.feature_tables_root(s.data_root)
        for f in _files_under(root, (".parquet",)):
            deleted, replaced, _ = _scrub_table_file(f, ctx, res)
            if deleted or replaced:
                res.affected.setdefault("feature_tables", []).append(f.relative_to(root).parts[0])
        for f in _files_under(root, (".json", ".jsonl")):
            if _scrub_json_file(f, ctx, res):
                res.affected.setdefault("feature_tables", []).append(f.relative_to(root).parts[0])
        res.affected = {k: sorted(set(v)) for k, v in res.affected.items()}
        return res

    return audit_pkg.Eraser(owner="features", erase=erase)


def _pseudonymize_decision(raw: dict[str, Any], ctx: "audit_pkg.ErasureContext") -> dict[str, Any]:
    """The subject's decision log record: identifiers → pseudonyms, fields with personal data cleared."""
    req = raw.get("request")
    if isinstance(req, dict):
        for k in ("customer_id", "debtor_account_id", "device_id"):
            if isinstance(req.get(k), str):
                req[k] = ctx.pseudonymize(req[k])
        req["creditor_name"] = ""
        for k in ("remittance_info", "creditor_bic", "creditor_iban", "creditor_iban_hash"):
            if k in req:
                req[k] = None
        sess = req.get("session")
        if isinstance(sess, dict):
            if isinstance(sess.get("session_id"), str):
                sess["session_id"] = ctx.pseudonymize(sess["session_id"])
            if "ip_country" in sess:
                sess["ip_country"] = None
    if isinstance(raw.get("payment_id"), str):
        raw["payment_id"] = ctx.pseudonymize(raw["payment_id"])
    if isinstance(req, dict) and isinstance(req.get("payment_id"), str):
        req["payment_id"] = ctx.pseudonymize(req["payment_id"])
    new, _, _ = ctx.scrub.json(raw)
    return new


def _is_subject_record(raw: dict[str, Any], ids: "audit_pkg.SubjectIds") -> bool:
    req = raw.get("request") if isinstance(raw.get("request"), dict) else {}
    return (req.get("customer_id") == ids.customer_id or raw.get("payment_id") in ids.get("payments")
            or req.get("debtor_account_id") in ids.get("accounts"))


def _eraser_decisions(s: Settings) -> "audit_pkg.Eraser":
    """Decision log: the subject's records are anonymised (not deleted: the log is the basis of monitoring and
    reporting); in other records its identifiers are replaced with pseudonyms."""
    from ti.storage._common import parse_decision_line

    def store() -> Any:
        st = storage(s).decisions
        return getattr(st, "inner", st)

    def discover(ids: "audit_pkg.SubjectIds") -> dict[str, set[str]]:
        found: dict[str, set[str]] = {}
        for raw in _journal_docs(store(), ids):
            if _is_subject_record(raw, ids):
                req = raw.get("request") or {}
                found.setdefault("payments", set()).add(raw.get("payment_id"))
                found.setdefault("accounts", set()).add(req.get("debtor_account_id"))
                found.setdefault("sessions", set()).add((req.get("session") or {}).get("session_id"))
        return {k: {v for v in vals if isinstance(v, str) and v} for k, vals in found.items()}

    def rewrite(raw: dict[str, Any], ctx: "audit_pkg.ErasureContext") -> tuple[dict[str, Any], bool, int]:
        if _is_subject_record(raw, ctx.ids):
            return _pseudonymize_decision(raw, ctx), True, 0
        new, _, n = ctx.scrub.json(raw)
        return new, False, n

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="decisions")
        st = store()
        if hasattr(st, "db"):
            _erase_decisions_pg(st, ctx, res, rewrite)
            return res
        log_dir = getattr(st, "dir", paths.decision_log_dir(s.data_root))
        from ti.storage._common import file_lock

        with file_lock(Path(log_dir) / ".lock"):
            for f in _files_under(Path(log_dir), (".jsonl",)):
                text = f.read_text(encoding="utf-8")
                if not ctx.scrub.mentions(text):
                    continue
                out, changed = [], False
                for line in text.splitlines():
                    if not line.strip() or not ctx.scrub.mentions(line):
                        out.append(line)
                        continue
                    new, mine, n = rewrite(json.loads(line), ctx)
                    new_line = json.dumps(new, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    parse_decision_line(new_line, f.name)  # the record stays readable
                    res.records_pseudonymized += int(mine)
                    res.values_pseudonymized += n
                    changed = changed or new_line != line
                    out.append(new_line)
                if changed:
                    res.files += 1
                    if not ctx.dry_run:
                        _atomic_text(f, "".join(x + "\n" for x in out if x.strip()))
            if not ctx.dry_run and res.files and hasattr(st, "reset_index"):
                st.reset_index()  # the log index is rebuilt
        return res

    return audit_pkg.Eraser(owner="decisions", erase=erase, discover=discover)


def _journal_docs(st: Any, ids: "audit_pkg.SubjectIds") -> Iterator[dict[str, Any]]:
    """Log records that mention the subject's customer_id (to find its payments)."""
    cid = ids.customer_id
    if hasattr(st, "db"):
        with st.db.tx() as c:
            for (doc,) in c.execute("SELECT doc FROM ti_decisions WHERE customer_id = %s", (cid,)).fetchall():
                yield json.loads(doc)
        return
    log_dir = Path(getattr(st, "dir", ""))
    for f in _files_under(log_dir, (".jsonl",)):
        for line in f.read_text(encoding="utf-8").splitlines():
            if cid in line:
                yield json.loads(line)


def _erase_decisions_pg(st: Any, ctx: "audit_pkg.ErasureContext", res: "audit_pkg.OwnerResult", rewrite: Any) -> None:
    import hashlib

    ids = sorted(ctx.ids.all)
    with st.db.tx() as c:
        rows = c.execute(
            "SELECT seq, doc FROM ti_decisions WHERE customer_id = %s OR payment_id = ANY(%s) OR doc LIKE ANY(%s)",
            (ctx.ids.customer_id, sorted(ctx.ids.get("payments")), [f"%{i}%" for i in ids]),
        ).fetchall()
        for seq, doc in rows:
            if not ctx.scrub.mentions(doc):
                continue
            new, mine, n = rewrite(json.loads(doc), ctx)
            new_doc = json.dumps(new, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if new_doc == doc:
                continue
            res.files += 1
            res.records_pseudonymized += int(mine)
            res.values_pseudonymized += n
            if not ctx.dry_run:
                req = new.get("request") or {}
                c.execute(
                    "UPDATE ti_decisions SET payment_id = %s, customer_id = %s, doc = %s, doc_hash = %s WHERE seq = %s",
                    (new.get("payment_id"), req.get("customer_id"), new_doc,
                     hashlib.sha256(new_doc.encode()).hexdigest(), seq),
                )


def _eraser_mule(s: Settings) -> "audit_pkg.Eraser":
    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="mule_alerts")
        root = paths.mule_alerts_path(s.data_root).parent
        with _ALERTS_LOCK:
            for f in _files_under(root, (".jsonl", ".json")):
                _scrub_json_file(f, ctx, res)
            for f in _files_under(root, (".parquet",)):
                _scrub_table_file(f, ctx, res, drop_owned=False)
        return res

    return audit_pkg.Eraser(owner="mule_alerts", erase=erase)


def _eraser_watchlist(s: Settings) -> "audit_pkg.Eraser":
    """Watchlist entries stay (fraud protection); the subject's identifier → pseudonym.
    They keep firing: the watchlist index also looks up a payment by the pseudonym of the account / IBAN hash
    (``WatchlistCache(alias=Pseudonymizer(key))``); re-adding finds the same entry."""

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="watchlist")
        st = storage(s).watchlist
        inner = getattr(st, "inner", st)
        if hasattr(inner, "db"):
            from psycopg.types.json import Jsonb

            with inner.db.tx() as c:
                for seq, doc in c.execute("SELECT seq, doc FROM ti_watchlist").fetchall():
                    new, _, n = ctx.scrub.json(doc)
                    if n:
                        res.files += 1
                        res.values_pseudonymized += n
                        if not ctx.dry_run:
                            c.execute("UPDATE ti_watchlist SET doc = %s WHERE seq = %s", (Jsonb(new), seq))
        elif isinstance(getattr(inner, "path", None), Path) and inner.path.exists():
            from ti.storage._common import file_lock

            with file_lock(getattr(inner, "_lock_path", inner.path.with_name(inner.path.name + ".lock"))):
                _scrub_json_file(inner.path, ctx, res)
        return res

    return audit_pkg.Eraser(owner="watchlist", erase=erase)


def _eraser_models(s: Settings) -> "audit_pkg.Eraser":
    """Model packages: identifiers in reports (control cases) → pseudonyms. Models trained on
    affected dataset versions or feature tables are marked "requires retraining" (service state)."""

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="models")
        root = paths.models_root(s.data_root)
        for f in _files_under(root, (".json", ".jsonl")):
            _scrub_json_file(f, ctx, res)
        datasets_hit = ctx.affected.get("datasets", set())
        tables_hit = ctx.affected.get("feature_tables", set())
        marked: dict[str, dict[str, Any]] = {}
        if root.is_dir():
            for pkg in sorted(p for p in root.iterdir() if p.is_dir()):
                try:
                    m = read_model_manifest(pkg)
                except Exception:  # noqa: BLE001 - not a model package
                    continue
                ds_hit = m.dataset_id in datasets_hit
                ft_hit = getattr(m, "feature_table_id", None) in tables_hit
                if ds_hit or ft_hit:
                    marked[m.version] = {"datasets": [m.dataset_id] if ds_hit else [],
                                         "feature_tables": [m.feature_table_id] if ft_hit else []}
        if marked:
            res.affected["models_retrain_required"] = sorted(marked)
        if marked and not ctx.dry_run:
            st = storage(s).state
            cur = dict(st.get(RETRAIN_REQUIRED_KEY) or {})
            for v, why in marked.items():
                prev = cur.get(v) or {"erasures": [], "datasets": [], "feature_tables": []}
                cur[v] = {
                    "erasures": [*prev.get("erasures", []), ctx.erasure_id],
                    "datasets": sorted(set(prev.get("datasets", [])) | set(why["datasets"])),
                    "feature_tables": sorted(set(prev.get("feature_tables", [])) | set(why["feature_tables"])),
                    "at": _now().isoformat(),
                }
            st.set(RETRAIN_REQUIRED_KEY, cur)
        return res

    return audit_pkg.Eraser(owner="models", erase=erase)


def _eraser_service_state(s: Settings) -> "audit_pkg.Eraser":
    """Service state and training runs (through the store protocols: files and Postgres alike)."""

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="service_state")
        st = storage(s)
        state = getattr(st.state, "inner", st.state)
        for key, value in state.items().items():
            if key == ERASE_PENDING_KEY:  # list of identifiers for a retry; removed on completion
                continue
            new, _, n = ctx.scrub.json(value)
            if n:
                res.files += 1
                res.values_pseudonymized += n
                if not ctx.dry_run:
                    state.set(key, new)
        for run in st.training_runs.list():
            new, _, n = ctx.scrub.json(run.model_dump(mode="json"))
            if n:
                res.files += 1
                res.values_pseudonymized += n
                if not ctx.dry_run:
                    st.training_runs.save(TrainingRun.model_validate(new))
        return res

    return audit_pkg.Eraser(owner="service_state", erase=erase)


def _eraser_other_files(s: Settings) -> "audit_pkg.Eraser":
    """Other files in TI_DATA_DIR outside the owner folders above (except the audit): identifier replacement."""

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="other_files")
        root = Path(s.data_root)
        owned = [*_raw_roots(s), paths.feature_tables_root(root), paths.models_root(root),
                 paths.decision_log_dir(root), paths.mule_alerts_path(root).parent, root / "audit",
                 root / "state", root / "watchlist", paths.training_run_path("tr_0001", root).parent]
        for f in _files_under(root, (".json", ".jsonl", ".parquet", ".csv")):
            if any(o == f or o in f.parents for o in owned):
                continue
            if f.suffix in (".json", ".jsonl"):
                _scrub_json_file(f, ctx, res)
            else:
                _scrub_table_file(f, ctx, res)
        return res

    return audit_pkg.Eraser(owner="other_files", erase=erase)


def subject_erasers(s: Settings) -> list["audit_pkg.Eraser"]:
    """The "erase subject" step of each data owner; order matters: datasets and features before the model registry."""
    return [_eraser_datasets(s), _eraser_features(s), _eraser_decisions(s), _eraser_mule(s),
            _eraser_watchlist(s), _eraser_models(s), _eraser_service_state(s), _eraser_other_files(s)]


EraseFinalize = Callable[[Callable[[], "audit_pkg.OwnerResult"]], None]
"""The last erasure step from the Service: receives "finish cleaning the decision log" and calls it under a short
decision lock together with the memory reset and the engine swap."""


def _pending_ids(customer_id: str, raw: dict[str, Any]) -> "audit_pkg.SubjectIds":
    ids = audit_pkg.SubjectIds(customer_id=customer_id)
    for cat, values in (raw.get("ids") or {}).items():
        if cat in audit_pkg.CATEGORIES:
            ids.add(cat, values)
    return ids


def run_erase(
    s: Settings, customer_id: str, *, actor: str, dry_run: bool = False, finalize: EraseFinalize | None = None
) -> "audit_pkg.ErasureReport":
    """Erase the subject from all data owners (``ti.audit.erase_subject``).

    - The subject's identifier list is saved in service state (:data:`ERASE_PENDING_KEY`) before the
      first change; a retry after a failure midway takes the saved list and the previous erasure_id
      (``resumed``), otherwise some identifiers could no longer be found. On completion the record is removed.
    - Audit: the plan before the changes (failure → AuditUnavailable, nothing changes), the result after (``phase``).
    - Data loading (commit, labels) waits for the erasure to finish (:data:`_ERASE_LOCK`): a new dataset version
      will not appear with rows not yet erased. Payment decisions do not wait: the decision log
      is finished in ``finalize`` (Service: a short decision lock, memory reset, engine swap).
    """
    pseudo = audit_pkg.Pseudonymizer(s.iban_hash_key)
    st = storage(s).state
    subject = pseudo(customer_id)
    erasers = subject_erasers(s)
    journal_eraser = next(e for e in erasers if e.owner == "decisions")

    def previous(subj: str) -> list[str]:
        return [e["erasure_id"] for e in (st.get(ERASURES_KEY) or {}).get(subj, [])]

    def persist(erasure_id: str, ids: "audit_pkg.SubjectIds") -> None:
        pending = dict(st.get(ERASE_PENDING_KEY) or {})
        pending[subject] = {"erasure_id": erasure_id, "started_at": _now().isoformat(),
                            "ids": {k: sorted(v) for k, v in ids.ids.items() if v}}
        st.set(ERASE_PENDING_KEY, pending)

    def record(plan: "audit_pkg.ErasureReport") -> None:
        audit_event(s, "erase", actor=actor, subject=plan.subject, role="admin",
                    detail={**plan.summary(), "phase": "plan", "resumed": plan.resumed})

    def record_done(rep: "audit_pkg.ErasureReport") -> None:
        audit_event(s, "erase", actor=actor, subject=rep.subject, role="admin", strict=False,
                    detail={**rep.summary(), "phase": "done", "resumed": rep.resumed})

    def fin(ctx: "audit_pkg.ErasureContext") -> list["audit_pkg.OwnerResult"]:
        extra: list[audit_pkg.OwnerResult] = []

        def rerun_journal() -> "audit_pkg.OwnerResult":
            r = journal_eraser.erase(ctx)  # records added while the erasure was running
            extra.append(r)
            return r

        if finalize is not None:
            finalize(rerun_journal)
        return extra

    with _ERASE_LOCK:
        pending = (st.get(ERASE_PENDING_KEY) or {}).get(subject)
        report = audit_pkg.erase_subject(
            customer_id, erasers, pseudonymize=pseudo, dry_run=dry_run, record=record, previous=previous,
            ids=_pending_ids(customer_id, pending) if pending else None,
            erasure_id=pending.get("erasure_id") if pending else None,
            persist=persist, finalize=fin, record_done=record_done,
        )
        if not dry_run and not report.already_erased:
            hist = dict(st.get(ERASURES_KEY) or {})
            done = hist.get(report.subject, [])
            if all(e.get("erasure_id") != report.erasure_id for e in done):
                hist[report.subject] = [*done, {"erasure_id": report.erasure_id, "at": report.at.isoformat()}]
                st.set(ERASURES_KEY, hist)
            pending_all = dict(st.get(ERASE_PENDING_KEY) or {})
            if pending_all.pop(report.subject, None) is not None:
                st.set(ERASE_PENDING_KEY, pending_all)
            log.info("subject erasure %s (%s%s): %s", report.subject, report.erasure_id,
                     ", resumed" if report.resumed else "",
                     {o.owner: o.rows_deleted + o.records_pseudonymized + o.values_pseudonymized for o in report.owners})
    return report


def retrain_required(s: Settings) -> dict[str, Any]:
    """Models marked "requires retraining" after data erasure (version → reason)."""
    return dict(storage(s).state.get(RETRAIN_REQUIRED_KEY) or {})


def dump(obj: Any) -> Any:
    """JSON-compatible representation (for the CLI and API)."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", by_alias=True)
    if isinstance(obj, list):
        return [dump(o) for o in obj]
    if isinstance(obj, dict):
        return {k: dump(v) for k, v in obj.items()}
    return obj
