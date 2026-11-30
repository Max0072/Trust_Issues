"""Слой сборки: связывает модули в цепочки BUILD.md. Общий для ti.cli и ti.api.

Только здесь (и в ti.cli / ti.api) разрешено импортировать несколько модулей сразу.
Модули получают пути к артефактам и загруженные объекты аргументами.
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
    """Настройки процесса. Секреты берутся только из окружения и не логируются."""

    data_root: Path
    iban_hash_key: bytes
    allow_empty_iban_key: bool = False
    """Пустой TI_IBAN_HASH_KEY допустим только явно (разработка): TI_ALLOW_EMPTY_IBAN_KEY=1."""
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    """Предел размера одного файла загрузки (TI_MAX_UPLOAD_MB, по умолчанию 200)."""
    database_url: str | None = field(default=None, repr=False)
    """TI_DATABASE_URL: задан — реестр, конфигурации, журнал решений, запуски обучения, состояние
    сервиса, watchlist и аудит в Postgres; иначе файлы в data_root. В repr не попадает (пароль)."""

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.environ.get(paths.IBAN_KEY_ENV, "")
        try:
            max_mb = float(os.environ.get(MAX_UPLOAD_MB_ENV, "") or DEFAULT_MAX_UPLOAD_MB)
        except ValueError:
            raise RuntimeError(f"{MAX_UPLOAD_MB_ENV}: ожидалось число мегабайт") from None
        return cls(
            data_root=paths.data_dir(),
            iban_hash_key=key.encode(),
            allow_empty_iban_key=os.environ.get(ALLOW_EMPTY_IBAN_KEY_ENV, "") == "1",
            max_upload_bytes=int(max_mb * 1024 * 1024),
            database_url=os.environ.get(DATABASE_URL_ENV) or None,
        )

    def validate(self) -> None:
        """Проверка перед стартом сервиса: без ключа HMAC псевдонимизации IBAN нет."""
        if not self.iban_hash_key and not self.allow_empty_iban_key:
            raise RuntimeError(
                f"не задан {paths.IBAN_KEY_ENV}: без ключа хеш IBAN может пересчитать любой. "
                f"Для разработки с пустым ключом задайте {ALLOW_EMPTY_IBAN_KEY_ENV}=1"
            )

    @property
    def registry(self) -> Path:
        """Путь registry.json файловой реализации (для тестов и CLI на файлах); слой сборки
        работает с реестром через :func:`storage` (``storage(s).registry``)."""
        return paths.registry_path(self.data_root)


_STORAGES: dict[tuple[str, str | None], Storage] = {}
_STORAGES_LOCK = threading.Lock()


def storage(s: Settings) -> Storage:
    """Хранилища процесса для настроек ``s`` (одни на (data_root, database_url)):
    TI_DATABASE_URL задан → Postgres (миграции при первом открытии), иначе файлы."""
    key = _storage_key(s)
    with _STORAGES_LOCK:
        st = _STORAGES.get(key)
        if st is None:
            st = _STORAGES[key] = _with_audit(storage_pkg.open_storage(s.data_root, s.database_url), key)
            log.info("хранилище: %s", st.kind)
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
# Аудит (ti.audit): одна функция записи для всего слоя сборки
# ---------------------------------------------------------------------------

_AUDITS: dict[tuple[str, str | None], audit_pkg.AuditLog] = {}

AUDITED_STATE_KEYS: dict[str, str] = {monitoring.POLICY_KEY: "retraining_policy"}
"""Ключи состояния сервиса, запись которых — событие аудита (до записи)."""


def _emit(audit_log_: audit_pkg.AuditLog, action: str, *, actor: str | None = None, subject: str | None = None,
          detail: dict[str, Any] | None = None, strict: bool = True, role: str | None = None) -> Any:
    try:
        return audit_log_.record(action, actor=audit_pkg.actor_string(action, actor, role), subject=subject,
                                 detail=detail)
    except audit_pkg.AuditUnavailable as exc:
        if strict:
            log.error("аудит: %s не записано, действие отклонено: %s", action, exc)
            raise
        log.error("аудит: %s %s не записано (действие выполнено): %s", action, subject or "", exc)
        return None


def _with_audit(st: Storage, key: tuple[str, str | None]) -> Storage:
    """Хранилища, изменения которых пишутся в аудит: реестр (в той же транзакции), watchlist,
    политика переобучения в состоянии сервиса, журнал решений. Сам аудит — исходный ``st.audit``."""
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
    """Журнал аудита процесса (поверх ``storage(s).audit``)."""
    storage(s)
    return _AUDITS[_storage_key(s)]


def audit_event(s: Settings, action: str, *, actor: str | None = None, subject: str | None = None,
                detail: dict[str, Any] | None = None, strict: bool = True, role: str | None = None) -> Any:
    """Записать событие аудита. ``strict`` (административные действия): сбой → AuditUnavailable
    (HTTP 503), действие отклоняется; иначе сбой только в журнале процесса (решение по платежу)."""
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
# Данные: загрузки, commit, метки, актуальный датасет
# ---------------------------------------------------------------------------


def run_commit(src_dir: Path, s: Settings, *, source: str | None = None,
               purpose: DatasetPurpose | str = DatasetPurpose.TRAINING) -> ValidationReport:
    """`ti datasets commit <dir> --purpose training|serving`: файлы каталога → загрузка → проверка → версия датасета.
    В версию входят только файлы каталога: метки работы (POST /v1/serving/labels) в неё не подмешиваются."""
    return _audited_commit(s, None, lambda: datasets.commit_directory(
        src_dir,
        paths.uploads_root(s.data_root),
        paths.datasets_root(s.data_root),
        iban_hash_key=s.iban_hash_key,
        source=source,
        purpose=purpose,
    ))


def _audited_commit(s: Settings, upload_id: str | None, commit: Callable[[], ValidationReport]) -> ValidationReport:
    """Commit с аудитом: аудит недоступен → commit не выполняется; итог (версия или отказ) — в аудит."""
    audit_log(s).ready()
    try:
        with _ERASE_LOCK:  # во время удаления субъекта версия датасета не создаётся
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
        raise FileNotFoundError(f"загрузки {upload_id} нет")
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
    """Commit загрузки; ``progress`` — ход проверки (ti.contracts.CommitProgressCallback).
    В версию входят только файлы загрузки: метки работы (POST /v1/serving/labels) в неё не подмешиваются."""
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
    with _ERASE_LOCK:  # во время удаления субъекта метки не дописываются
        return datasets.append_labels(paths.labels_dir(s.data_root), rows)


def current_dataset_id(s: Settings) -> str | None:
    """«Актуальный датасет» для обучения: только TRAINING-версии (их метки и дельты между ними,
    datasets.current_dataset). Хранилища меток и событий работы (POST /v1/serving/labels, решения оператора,
    исходы, платежи) и SERVING-версии сюда не входят: из работы в обучение автоматически ничего не идёт;
    перенос — `ti datasets export-serving` → проверка человеком → commit как TRAINING. Если объединение не
    удалось — последняя TRAINING-версия, с предупреждением в журнале процесса."""
    root = paths.datasets_root(s.data_root)
    try:
        m = datasets.current_dataset(root, iban_hash_key=s.iban_hash_key)
    except Exception as exc:  # noqa: BLE001 - деградация: берём последнюю версию
        log.warning("актуальный датасет не собран (%s: %s); беру последнюю версию", type(exc).__name__, exc)
        bases = datasets.base_datasets(root, [DatasetPurpose.TRAINING])
        m = bases[-1] if bases else None
    return m.dataset_id if m is not None else None


BANK_SOURCE_PREFIX = "bank:"
"""``source`` SERVING-версии из базы банка (``ti.api.routes.sources_bank``): каждая следующая такая версия
заменяет прежнюю (база банка — целиком, не дописка). Остальные SERVING-версии (BoC, загрузки через API)
дописываются, как раньше."""
REPLACING_SERVING_SOURCES = (BANK_SOURCE_PREFIX,)


def serving_bases(s: Settings) -> list[datasets.DatasetManifest]:
    """SERVING-версии, из которых собирается история (по возрастанию): из версий базы банка — только последняя."""
    return datasets.latest_per_source(
        datasets.base_datasets(paths.datasets_root(s.data_root), [DatasetPurpose.SERVING]), REPLACING_SERVING_SOURCES)


def serving_dataset_ids(s: Settings) -> list[str]:
    """SERVING-версии истории (по возрастанию, :func:`serving_bases`): по ним движок решает, пора ли пересобраться."""
    return [m.dataset_id for m in serving_bases(s)]


def serving_dataset_id(s: Settings) -> str | None:
    """История движка решений: только SERVING-версии + хранилища меток и событий. TRAINING-версии сюда
    не входят (контуры независимы). SERVING-версий нет — None: история пуста, решения считаются как
    для клиентов без истории. Объединение не удалось — последняя SERVING-версия, с предупреждением."""
    ids = serving_dataset_ids(s)
    if not ids:
        return None
    try:
        m = datasets.current_dataset(paths.datasets_root(s.data_root), labels_store_dir=paths.labels_dir(s.data_root),
                                     events_store_dir=paths.events_dir(s.data_root), iban_hash_key=s.iban_hash_key,
                                     purposes=(DatasetPurpose.SERVING,), replacing_sources=REPLACING_SERVING_SOURCES)
    except Exception as exc:  # noqa: BLE001 - деградация: последняя SERVING-версия
        log.warning("история решений не собрана (%s: %s); беру последнюю SERVING-версию %s",
                    type(exc).__name__, exc, ids[-1])
        return ids[-1]
    return m.dataset_id if m is not None else None


def history_customers(dataset_id: str | None, s: Settings) -> set[str]:
    """customer_id истории движка ``dataset_id`` (None — пустая история)."""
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
# train: 3 → 1 → 2, пороги, контрольные случаи
# ---------------------------------------------------------------------------


def _champion_dir(s: Settings, name: ModelName) -> Path | None:
    entry = registry.champion(_reg(s), name)
    return paths.model_package_dir(entry.version, s.data_root) if entry is not None else None


def new_training_run(dataset_id: str, s: Settings, *, trigger: str | None = None) -> TrainingRun:
    """Выдать run_id и записать запуск со статусом QUEUED (для фонового обучения).

    Номер занимается условной записью (``TrainingRunStore.create``): если другой процесс (CLI, вторая
    реплика) взял тот же номер, берётся следующий — чужой запуск не затирается. ``trigger`` — кто
    запустил (``monitoring`` — автозапуск по политике), пишется в аудит."""
    if not (paths.dataset_dir(dataset_id, s.data_root) / "manifest.json").exists():
        raise FileNotFoundError(f"версии датасета {dataset_id} нет")
    purpose = read_dataset_manifest(paths.dataset_dir(dataset_id, s.data_root)).purpose
    if purpose != DatasetPurpose.TRAINING:
        raise ValueError(f"{dataset_id}: назначение {purpose.value} — только история для решений, обучаться на нём "
                         "нельзя; возьмите TRAINING-версию или не указывайте dataset_id (актуальный обучающий датасет)")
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
            audit_event(s, "training_run", subject=run_id, detail=detail)  # сбой — запуска нет
            try:
                runs.create(run)
            except StorageConflict:  # номер занял другой процесс между проверкой и записью
                continue
            return run
    raise StorageConflict("не удалось занять номер запуска обучения: идут параллельные запуски")


def read_training_run(run_id: str, s: Settings) -> TrainingRun:
    """Запуск (нет → NotFound); QUEUED/RUNNING без живого владельца переписывается FAILED (ti.api.progress)."""
    store = storage(s).training_runs
    return progress_pkg.resolve_run(store, store.get(run_id))


def list_training_runs(s: Settings, *, cursor: str | None = None, limit: int = 100):  # type: ignore[no-untyped-def]
    """Страница запусков обучения, новые сверху (GET /v1/training/runs); оборванные — FAILED, как в
    :func:`read_training_run`."""
    store = storage(s).training_runs
    page = store.page(descending=True, cursor=cursor, limit=limit)
    page.items = [progress_pkg.resolve_run(store, r) for r in page.items]
    return page


def sweep_training_runs(s: Settings) -> list[str]:
    """При старте сервиса: оборванные запуски обучения (процесс остановился в QUEUED/RUNNING, записи без
    владельца) → FAILED. Сбой не мешает старту."""
    try:
        fixed = progress_pkg.sweep_interrupted_runs(storage(s).training_runs)
    except Exception:  # noqa: BLE001
        log.exception("запуски обучения не проверены на оборванные")
        return []
    if fixed:
        log.warning("оборванные запуски обучения отмечены FAILED: %s", ", ".join(fixed))
    return fixed


def _report_warnings(version: str, s: Settings) -> list[str]:
    rep = read_training_report(paths.model_package_dir(version, s.data_root))
    out = [f"{version}: {n}" for n in rep.notes]
    for c in rep.checks:
        if not c.passed:
            kind = "блокирующая проверка" if c.blocking else "проверка"
            out.append(f"{version}: {kind} {c.check_id} не пройдена (value={c.value}, порог={c.threshold})")
    return out


def run_training(
    dataset_id: str,
    s: Settings,
    *,
    params: TrainingParams | None = None,
    run_id: str | None = None,
) -> TrainingRun:
    """Полный запуск обучения. Пишет TrainingRun в data/training_runs/<run_id>.json по ходу:
    текущий шаг (TrainingStep), пройденные шаги, итерации CatBoost и ETA (``progress``, ti.api.progress).

    При ошибке запуск получает status=FAILED, ``failed_step`` и краткий ``error`` (без IBAN и
    секретов), исключение пробрасывается дальше (CLI печатает его без трассировки).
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
            run.warnings.append(f"{dataset_id}: {n_ds_warn} предупреждений проверки данных (см. manifest.json)")
        ft_root = paths.feature_tables_root(root)

        with step(TrainingStep.ACCOUNT_FEATURES):
            acct = features.build_feature_table(ds_dir, SubjectType.ACCOUNT, ft_root)
        run.feature_tables.update(accounts=acct.feature_table_id)
        with step(TrainingStep.PAYMENT_FEATURES):
            pay = features.build_feature_table(ds_dir, SubjectType.PAYMENT, ft_root)
        run.feature_tables.update(payments=pay.feature_table_id)
        save_run()

        # Модель 3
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

        # mule_score без утечки → таблица платежей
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

        # Модель 1, затем 2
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
            run.warnings += [f"черновик порогов {cfg.version}: {w}" for w in cfg.fit_report.warnings]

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
            run.warnings.append(f"{dataset_id}: нет control_cases.json — контрольные случаи не проверялись")
        for r in results:
            if not r.passed:
                run.warnings.append(f"контрольный случай {r.case_id} не пройден: {r.detail}")
        run.control_cases_passed = all(r.passed for r in results) if results else None
        run.status = TrainingRunStatus.SUCCEEDED
    except Exception as exc:  # noqa: BLE001 - запуск фиксирует любую ошибку в статусе
        run.status = TrainingRunStatus.FAILED
        run.error = progress_pkg.short_error(exc)
        if isinstance(exc, training.TrainingDataError):
            run.warnings.append("недостаточно размеченных данных для обучения: " + str(exc))
        raise
    finally:
        run.finished_at = _now()
        prog.finish()
        save_run()
    return run


def _fraud_scores(fraud_version: str, s: Settings) -> tuple[Path, pd.DataFrame]:
    """Таблица признаков, на которой обучена модель fraud, и её оценки по этой таблице."""
    pkg = paths.model_package_dir(fraud_version, s.data_root)
    runner = models_load(pkg)
    table_dir = paths.feature_table_dir(read_model_manifest(pkg).feature_table_id, s.data_root)
    return table_dir, models_score(runner, table_dir)


def run_fit_thresholds(fraud_version: str, s: Settings, *, models: ModelVersions | None = None) -> DecisionConfig:
    """`ti thresholds fit --model <version>`: черновик порогов под модель, привязка в реестре."""
    if models is None:
        entry = registry.get_entry(_reg(s), fraud_version)
        if entry.training_run_id is None:
            raise ContractMismatch(f"{fraud_version}: нет training_run_id, не найти версии моделей запуска")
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
    """Контрольные случаи всех загруженных версий (TRAINING и SERVING), сгруппированные по as_of; случай
    с тем же case_id из более поздней версии заменяет прежний. Нет ни одного — случаи ``dataset_id``."""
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
            latest.pop(c.case_id, None)  # порядок — по последнему появлению
            latest[c.case_id] = (cs.as_of, c)
    groups: dict[datetime, list[Any]] = {}
    for as_of, c in latest.values():
        groups.setdefault(as_of, []).append(c)
    return [ControlCaseSet(as_of=a, cases=cs) for a, cs in groups.items()]


def run_control_cases(dataset_id: str, mv: ModelVersions, cfg: DecisionConfig, s: Settings, *,
                      skipped: list[str] | None = None) -> list[ControlCaseResult]:
    """Контрольные случаи всех версий (TRAINING и SERVING, :func:`control_case_sets`) на моделях ``mv`` с
    конфигурацией ``cfg`` (журнал не пишется). История — та же, что у движка решений: только SERVING
    (:func:`serving_dataset_id`). Случай, чьего клиента в этой истории нет, не считается: он пропускается,
    предупреждение — в ``skipped`` и в журнал процесса. ``dataset_id`` — обучающая версия (её случаи
    берутся, если других нет)."""
    sets = control_case_sets(s, dataset_id)
    if not sets:
        return []
    history = serving_dataset_id(s)
    if history is not None:
        try:
            _check_fingerprint(history, s)
        except ContractMismatch as exc:
            log.warning("контрольные случаи: история %s не подходит (%s) — считаю её пустой", history, exc)
            history = None
    known = history_customers(history, s)
    out: list[ControlCaseResult] = []
    for cases in sets:
        todo = [c for c in cases.cases if c.request.customer_id in known]
        for c in cases.cases:
            if c.request.customer_id not in known:
                msg = (f"контрольный случай {c.case_id} пропущен: клиента {c.request.customer_id} нет в истории "
                       f"движка ({history or 'SERVING-версий нет'}); загрузите его данные с purpose=SERVING")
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
    """Черновик порогов запуска обучения ``version`` наследует действующие настройки. Если после
    обучения действующие настройки сменились (черновик построен не от них), строится новый черновик
    от действующих — пороги заново под модели запуска (:func:`run_fit_thresholds`) — и контрольные
    случаи пересчитываются на нём в отчётах всех трёх моделей запуска. Возвращает новый черновик
    (None — черновик и так от действующих настроек или действующих нет)."""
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
    except Exception:  # noqa: BLE001 - запуск не читается: случаи всех версий всё равно берутся
        dataset_id = None
    results = run_control_cases(dataset_id, models, cfg, s)  # type: ignore[arg-type]
    for v in models.as_dict().values():
        pkg = paths.model_package_dir(v, s.data_root)
        rep = read_training_report(pkg)
        rep.control_cases = results
        rep.decision_config_version = cfg.version
        write_training_report(pkg, rep)
    log.warning("черновик порогов %s построен от %s, действуют %s: новый черновик %s, контрольные случаи "
                "пересчитаны (%d из %d проходят)", draft.version, draft.based_on, active.version, cfg.version,
                sum(r.passed for r in results), len(results))
    return cfg


def run_approve(version: str, s: Settings, *, actor: str, force: bool = False, reason: str = "") -> ModelEntry:
    """CANDIDATE → CHALLENGER. Провалы проверок и контрольных случаев блокируют одобрение;
    ``force`` одобряет вопреки им, и это записывается в реестр (forced_approval, history).
    Действующие настройки сменились после обучения — черновик порогов и контрольные случаи сначала
    пересчитываются от них (:func:`refresh_release_draft`)."""
    entry = registry.get_entry(_reg(s), version)  # нет версии → RegistryError раньше чтения файлов
    if entry.status.value == "CANDIDATE":
        refresh_release_draft(version, s)
    report = read_training_report(paths.model_package_dir(version, s.data_root))
    entry = registry.approve(_reg(s), version, report, actor=actor, force=force, reason=reason)
    if entry.forced_approval:
        log.warning("%s одобрена с force (%s): %s", version, actor, ", ".join(entry.forced_approval))
    return entry


class ReleaseNotLoadable(registry.RegistryError):
    """Новый выпуск не загружается (модели не собираются в движок): реестр не изменён, работающий движок не подменён."""


@dataclass
class ReleaseChange:
    """Итог promote/rollback: запись реестра и проверенный движок нового выпуска
    (None — выпуск уже действовал, ничего не менялось)."""

    entry: ModelEntry
    engine: "DecisionEngine | None"


def _full_mode_check(s: Settings, memory: "DecisionMemory | None", out: list["DecisionEngine"]):  # type: ignore[no-untyped-def]
    """registry check: собрать движок выпуска до записи реестра; не собрался → ReleaseNotLoadable."""

    def check(rel: ActiveRelease) -> None:
        try:
            engine = DecisionEngine.from_release(s, rel, memory=memory)
        except Exception as exc:  # noqa: BLE001 - любая причина отменяет выпуск
            what = (f"{format_release(rel)}" if rel.models is not None else "выпуск")
            raise ReleaseNotLoadable(
                f"{what} не загружается ({type(exc).__name__}: {exc}); реестр не изменён"
            ) from exc
        out.append(engine)

    return check


def format_release(rel: ActiveRelease) -> str:
    m = rel.models
    return f"{m.fraud}+{m.scam_type}+{m.mule}@{rel.decision_config_version}" if m else f"@{rel.decision_config_version}"


def run_promote(version: str, s: Settings, *, actor: str, memory: "DecisionMemory | None" = None) -> ReleaseChange:
    """Выпуск ``version`` целиком (три модели запуска + конфигурация) → CHAMPION одной транзакцией.
    Перед записью реестра движок нового выпуска собирается; не собрался →
    ReleaseNotLoadable (HTTP 409, CLI код 1), реестр не меняется."""
    built: list[DecisionEngine] = []
    current_service_mode(s, persist=True)  # до первого выпуска: новая установка остаётся в SHADOW
    entry = registry.promote(_reg(s), version, actor=actor, check=_full_mode_check(s, memory, built))
    return ReleaseChange(entry=entry, engine=built[0] if built else None)


def run_rollback(name: ModelName, s: Settings, *, actor: str, memory: "DecisionMemory | None" = None) -> ReleaseChange:
    """Откат выпуска целиком к прежнему; проверка полного режима — как в :func:`run_promote`."""
    built: list[DecisionEngine] = []
    entry = registry.rollback(_reg(s), name, actor=actor, check=_full_mode_check(s, memory, built))
    return ReleaseChange(entry=entry, engine=built[0] if built else None)


def active_decision_config(s: Settings) -> DecisionConfig | None:
    rel = registry.active_release(_reg(s))
    if rel.decision_config_version is None:
        return None
    return storage(s).decision_configs.get(rel.decision_config_version)


class ConfigVersionConflict(StorageConflict):
    """Активная конфигурация уже не та, от которой считалась правка (HTTP 409 ``version_conflict``)."""

    def __init__(self, expected: str | None, active: str | None) -> None:
        super().__init__(f"правка считалась от {expected}, активна {active}")
        self.expected, self.active = expected, active


def run_put_decision_config(
    cfg: DecisionConfig, s: Settings, *, actor: str, base_version: str | None = None, audit_detail: str = ""
) -> DecisionConfig:
    """PUT/PATCH /v1/settings/decision-config: новая версия конфигурации для текущих CHAMPION, сразу активна.

    Версию выдаёт сервис (следующий dc-NNNN), based_on = прежняя активная. Модели
    конфигурации должны совпасть с CHAMPION (иначе ContractMismatch).

    ``base_version`` — условная запись: активной должна быть эта версия. Сверка и смена активной
    версии — одна транзакция реестра (файлы: flock, Postgres: ``SELECT … FOR UPDATE``), поэтому и на
    нескольких процессах одна из одновременных правок получает :class:`ConfigVersionConflict` (409),
    а не теряется молча. Новая версия при конфликте остаётся в списке версий неактивной.
    ``audit_detail`` — в событие реестра и аудита (смена вопреки контрольным случаям, ti.api.config_guard).
    """
    rel = registry.active_release(_reg(s))
    if rel.models is None:
        raise registry.RegistryError("нет CHAMPION всех трёх моделей: конфигурацию не к чему привязать")
    check_config_models(cfg, rel.models)
    if base_version is not None and rel.decision_config_version != base_version:
        raise ConfigVersionConflict(base_version, rel.decision_config_version)
    configs = storage(s).decision_configs
    with _ID_LOCK:
        version = configs.next_version()
        new = cfg.model_copy(
            update={"version": version, "created_at": _now(), "based_on": rel.decision_config_version or cfg.based_on}
        )
        configs.add(new)  # версия уже занята другим процессом → StorageConflict (409)
    reg = _reg(s)
    with reg.transaction() as state:
        if base_version is not None and state.active_decision_config != base_version:
            raise ConfigVersionConflict(base_version, state.active_decision_config)
        registry.set_active_decision_config(reg, version, actor=actor, detail=audit_detail)  # та же транзакция
    return new


def run_simulate(config: DecisionConfig | None, s: Settings) -> ThresholdFitReport:
    """POST /v1/settings/decision-config/simulate: конфигурация (по умолчанию активная) на истории модели fraud."""
    rel = registry.active_release(_reg(s))
    if rel.models is None:
        raise registry.RegistryError("нет CHAMPION: симулировать не на чем")
    cfg = config or active_decision_config(s)
    if cfg is None:
        raise registry.RegistryError("нет активной конфигурации решений")
    check_config_models(cfg, rel.models)
    table_dir, scores = _fraud_scores(rel.models.fraud, s)
    return decision.simulate(table_dir, scores, cfg)


# ---------------------------------------------------------------------------
# Путь решения
# ---------------------------------------------------------------------------


ScoredHook = Callable[[Path], None]
"""Вызывается с каталогом оценённой таблицы счетов (пока он существует): алерты по дропам."""


def _compute_mule_scores(
    dataset_dir: Path, mule_runner: ModelRunner, grid: datetime, on_scored: ScoredHook | None = None
) -> dict[str, float]:
    """Снимок признаков счетов на момент сетки ``grid`` → модель 3 → account_id → mule_score."""
    with tempfile.TemporaryDirectory() as tmp:
        snap = features.build_feature_table(
            dataset_dir, SubjectType.ACCOUNT, Path(tmp), as_of=grid, with_labels=False
        )
        scored = mule.score_accounts(Path(tmp) / snap.feature_table_id, mule_runner, Path(tmp))
        scored_dir = Path(tmp) / scored.feature_table_id
        if on_scored is not None:
            try:
                on_scored(scored_dir)
            except Exception:  # noqa: BLE001 - алерты не мешают оценкам и решениям
                log.exception("алерты по дропам не построены")
        return dict(mule.latest_scores(scored_dir))


def _load_mule_scores(
    store: OnlineStore, dataset_dir: Path, mule_runner: ModelRunner, as_of: datetime | None,
    on_scored: ScoredHook | None = None,
) -> datetime:
    """Оценки модели 3 на момент сетки (полночь UTC ≤ as_of) → онлайн-хранилище с этим моментом
    (та же сетка, что у офлайн-таблицы счетов). Возвращает момент сетки."""
    grid = features.mule_grid_moment(as_of or _now())
    scores = (_compute_mule_scores(dataset_dir, mule_runner, grid, on_scored) if on_scored is not None
              else _compute_mule_scores(dataset_dir, mule_runner, grid))
    store.load_mule_scores(scores, as_of=grid)
    return grid


# ---------------------------------------------------------------------------
# Метки, алерты по дропам, watchlist
# ---------------------------------------------------------------------------

_ALERTS_LOCK = threading.Lock()


def all_labels(s: Settings, dataset_id: str | None = None) -> list[LabelRow]:
    """Метки истории движка (SERVING, или ``dataset_id``) и хранилища POST /v1/serving/labels (дубли не
    мешают: действующую метку выбирает потребитель по known_at)."""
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
    """Новые алерты по оценённой таблице счетов → ``mule/alerts.jsonl``. Метка NOT_MULE по счёту
    (как и отклонённый алерт) подавляет алерты на ``policy.dismissed_suppress_days`` дней —
    счёт не выше MONITOR, пока нет новой жалобы (mule.build_alerts)."""
    path = paths.mule_alerts_path(s.data_root)
    with _ALERTS_LOCK:
        existing = effective_alerts(mule.read_alerts(path), all_labels(s, dataset_id))
        new = mule.build_alerts(scored_dir, policy, model=runner, existing=existing,
                                labels=all_labels(s, dataset_id), now=now)
        if new:
            path.parent.mkdir(parents=True, exist_ok=True)
            mule.append_alerts(path, new)
    if new:
        log.info("алерты по дропам: %d новых", len(new))
    return new


def effective_alerts(alerts: Sequence[MuleAlert], labels: Sequence[LabelRow]) -> list[MuleAlert]:
    """Статус алерта с учётом меток после его создания: OPEN + метка счёта NOT_MULE → DISMISSED,
    MULE → CONFIRMED (итог кейса приходит меткой, файл алертов только дописывается)."""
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
    """Записи watchlist (POST /v1/serving/watchlist) → факт ``payee_on_watchlist`` для правила watchlist
    слоя решений. Метка MULE онлайн-хранилища действует как прежде. Давность получателя для
    записи watchlist не известна (нет момента первого платежа) — считается недавним: HOLD."""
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
        raise ContractMismatch(f"{dataset_id}: IBAN захеширован другим ключом ({paths.IBAN_KEY_ENV})")


class NotReady(Exception):
    """Решения не принимаются (HTTP 503 ``not_ready``): выпущенные модели не загружены — нет CHAMPION,
    пакет не загрузился, несовместимая версия — или модель упала на этом запросе. Ничего не пишется
    в журнал решений. ``reason`` — короткая причина без подробностей (её видно и без ключа),
    ``detail`` — текст ошибки (только с ключом)."""

    NO_RELEASE = "нет выпущенных моделей (CHAMPION)"
    LOAD_FAILED = "выпущенные модели не загрузились"
    MODEL_FAILED = "модель не ответила на этом запросе"

    def __init__(self, reason: str, detail: str | None = None) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class EngineStatus(BaseModel):
    """Что сейчас принимает решения (для /healthz и журнала процесса). Движок без моделей не бывает."""

    models: ModelVersions | None = None
    decision_config_version: str | None = None
    dataset_id: str | None = None
    loaded_at: datetime
    load_seconds: float | None = None
    mule_scores_as_of: datetime | None = None
    """Момент сетки (полночь UTC), на который загружены оценки модели 3."""
    serving_datasets: list[str] = Field(default_factory=list)
    """SERVING-версии в истории движка; появилась новая — движок пересобирается без переобучения."""
    history_empty: bool = True
    """История движка пуста (нет SERVING-версий): решения — как для клиентов без истории."""
    history_customers: int = 0
    history_accounts: int = 0
    """Клиентов и счетов в истории движка (``dataset_id``)."""


class DecisionMemory:
    """Решения процесса по decision_id и payment_id. Одна на Service: переживает перезагрузку
    движка (promote, rollback, PUT конфигурации). Чего нет в памяти, ищется в журнале решений
    (``journal``, DecisionLogStore), так что ответы на вопросы и повтор /v1/serving/decisions работают и
    после рестарта процесса. В памяти — последние ``limit`` записей.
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
        """После удаления субъекта: записи в памяти устарели (журнал обезличен), читать заново из журнала."""
        with self.lock:
            self._records.clear()
            self._by_payment.clear()


class DecisionEngine:
    """Онлайн-признаки → predict → слой решений → журнал. Один на процесс; вызовы сериализуются.

    Всегда с моделями выпуска: режима «решения без моделей» нет. Не собрался — :class:`NotReady`
    (сервис отвечает 503 на решения, остальное работает)."""

    RECENT_LIMIT = 1_000
    """Решений в памяти процесса (~26 КБ каждое: признаки и запрос). Старше — из журнала решений: поиск
    там по индексу (файлы: смещение строки; Postgres: индекс по decision_id / payment_id), не сканом."""
    MULE_RETRY_SECONDS = 600
    """Пересчёт оценок модели 3 не удался — повторная попытка для той же полуночи не раньше чем через столько."""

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
                    f"{r.version}: feature_set_version {r.feature_set_version} ≠ онлайн {store.feature_set_version}"
                )
        self.store = store
        self.runners = runners
        self.config = config
        self.journal = journal
        """Журнал решений; None — решения не пишутся (контрольные случаи)."""
        self.status = EngineStatus(
            models=config.models,
            decision_config_version=config.version,
            dataset_id=dataset_id,
            loaded_at=_now(),
        )
        self._lock = threading.Lock()
        self.memory = memory if memory is not None else DecisionMemory(journal, limit=self.RECENT_LIMIT)
        self.service_mode: Callable[[], DecisionMode] | None = None
        """Режим сервиса (SHADOW/LIVE) на момент решения; None — не учитывается (контрольные случаи)."""
        self.iban_hash_key = iban_hash_key
        self.clock = _now
        """Текущее время для смены суток оценок модели 3 (в тестах подставляется)."""
        self._mule_source: tuple[Path, ModelRunner] | None = None
        self._mule_grid: datetime | None = None
        self._mule_lock = threading.Lock()
        self._mule_thread: threading.Thread | None = None
        self._mule_failed: tuple[datetime, datetime] | None = None
        self._on_scored: ScoredHook | None = None
        """Живой движок: после оценки счетов строятся алерты по дропам (run_mule_alerts)."""
        self.watchlist: Callable[[], watchlist_pkg.WatchlistIndex] | None = None
        """Действующие записи watchlist (хранилище); None — только метки MULE онлайн-хранилища."""
        self.serving_key: tuple[str, ...] = ()
        """SERVING-версии, которые были на момент сборки (Service сверяет их и пересобирает движок)."""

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
        """``dataset_id`` — история движка (SERVING); None — пустая история: онлайн-хранилище без
        клиентов, оценок модели 3 нет, решения — как для клиентов без истории."""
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
        if as_of is None and log:  # живой движок: алерты по дропам на каждой полуночи сетки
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
        if as_of is None:  # живой движок: оценки пересчитываются при смене суток
            engine._mule_source = (ds_dir, runners[ModelName.MULE])
        return engine

    @classmethod
    def from_registry(cls, s: Settings, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Текущий выпуск: CHAMPION всех трёх моделей + активная конфигурация + история движка (только
        SERVING-версии; нет их или хешированы другим ключом — пустая история)."""
        return cls.from_release(s, registry.active_release(_reg(s)), memory=memory)

    @classmethod
    def from_release(cls, s: Settings, rel: ActiveRelease, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Движок выпуска ``rel`` (не читает реестр: так promote проверяет выпуск
        до записи). Не собирается → исключение."""
        if rel.models is None or rel.decision_config_version is None:
            raise RuntimeError("нет выпущенной модели: выполните `ti bootstrap <каталог>` или approve/promote")
        root = s.data_root
        cfg = storage(s).decision_configs.get(rel.decision_config_version)
        check_config_models(cfg, rel.models)
        serving = serving_dataset_ids(s)
        dataset_id = serving_dataset_id(s)  # история: только SERVING; None — пустая
        if dataset_id is None:
            log.warning("история движка пуста: SERVING-версий нет — решения как для клиентов без истории "
                        "(загрузите данные клиентов: POST /v1/serving/datasets)")
        else:
            try:
                _check_fingerprint(dataset_id, s)
            except ContractMismatch as exc:
                log.error("история движка %s не подходит (%s): работаю с пустой историей", dataset_id, exc)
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
        """Текущий выпуск. Нет CHAMPION или выпуск не собрался → :class:`NotReady` (решения не
        принимаются; сервис отвечает 503, остальное работает)."""
        t0 = time.perf_counter()
        rel = registry.active_release(_reg(s))
        if rel.models is None or rel.decision_config_version is None:
            raise NotReady(NotReady.NO_RELEASE, "выполните `ti bootstrap <каталог>` или approve/promote")
        try:
            engine = cls.from_registry(s, memory=memory)
        except Exception as exc:  # noqa: BLE001 - любая причина: решения не принимаются
            log.exception("выпуск %s не загрузился: решения не принимаются", format_release(rel))
            raise NotReady(NotReady.LOAD_FAILED, f"{format_release(rel)}: {type(exc).__name__}: {exc}") from exc
        if not log_decisions:  # без журнала — и без алертов по дропам
            engine.journal = None
            engine._on_scored = None
        engine.status.load_seconds = round(time.perf_counter() - t0, 3)
        mode = current_service_mode(s).mode  # CLI: режим на момент запуска; Service подставляет свой
        engine.service_mode = lambda: mode
        engine.watchlist = watchlist_pkg.WatchlistCache(  # Service подставляет общий
            storage(s).watchlist, alias=audit_pkg.Pseudonymizer(s.iban_hash_key)).index
        log.info("выпуск загружен: %s @ %s", engine.status.models, engine.status.decision_config_version)
        return engine

    # ------------------------------------------------------------------ оценки модели 3
    def _maybe_refresh_mule(self) -> None:
        """Ленивая проверка при решении: если текущая полночь сетки новее загруженной — пересчёт
        оценок модели 3 в фоновом потоке (один одновременно). Решения не ждут: до конца пересчёта
        действуют прежние оценки, пока они в окне 24 ч (иначе payee/sender_mule_score = NaN)."""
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
        except Exception:  # noqa: BLE001 - решения продолжаются на прежних оценках
            log.exception("пересчёт оценок модели 3 на %s не удался", grid.isoformat())
            with self._mule_lock:
                self._mule_failed = (grid, self.clock())
            return
        with self._lock:  # короткая запись в хранилище между решениями
            self.store.load_mule_scores(scores, as_of=grid)
            drop = getattr(self.store, "drop_mule_scores_before", None)
            if drop is not None:  # оценки старше прошлой полуночи в снимки «сейчас» уже не попадут
                drop(grid - timedelta(days=1))
        with self._mule_lock:
            self._mule_grid = max(self._mule_grid, grid) if self._mule_grid is not None else grid
            self.status.mule_scores_as_of = self._mule_grid
            self._mule_failed = None
        log.info("оценки модели 3 пересчитаны на %s: %d счетов за %.1f с", grid.isoformat(), len(scores),
                 time.perf_counter() - t0)

    def wait_mule_refresh(self, timeout: float | None = None) -> None:
        """Дождаться фонового пересчёта оценок модели 3, если он идёт (тесты, остановка)."""
        th = self._mule_thread
        if th is not None:
            th.join(timeout)

    # ------------------------------------------------------------------ решения
    def decide_record(self, request: PaymentRequest) -> DecisionRecord:
        """Решение по запросу. Идемпотентно по payment_id: повтор (в том числе после перезагрузки
        движка или рестарта процесса) возвращает прежнюю запись и не пишет в журнал второй раз.
        В журнал и в память запрос идёт без открытого IBAN (redact_decision_record).

        ``latency_ms`` ответа — всё время запроса в движке: ожидание очереди решений, проверка повтора,
        признаки, модели, слой решений, запись в журнал и аудит, обновление истории. В журнале — то же
        время на момент записи (без самой записи и обновления истории)."""
        t0 = time.perf_counter()
        self._maybe_refresh_mule()
        with self.memory.lock, self._lock:
            prev = self.memory.by_payment(request.payment_id)
            if prev is not None:
                log.info("повтор платежа %s: прежнее решение %s", request.payment_id, prev.decision_id)
                return prev
            snap = self.store.snapshot(request)
            snap = self._with_watchlist(snap, request)
            fraud = scam = None
            if not snap.facts.is_own_account:
                try:
                    fraud = self.runners[ModelName.FRAUD].predict(snap.features)
                    scam = self.runners[ModelName.SCAM_TYPE].predict(snap.features)
                except Exception as exc:  # noqa: BLE001 - не тихий ALLOW: решение не принято, журнал не пишется
                    log.exception("модель не ответила на платёж %s", request.payment_id)
                    raise NotReady(NotReady.MODEL_FAILED, f"{type(exc).__name__}: {exc}") from exc
            record = decision.decide(request, snap, fraud, scam, self.config)
            final = record.decision.mode
            if self.service_mode is not None and self.service_mode() == DecisionMode.SHADOW:
                final = DecisionMode.SHADOW  # SHADOW, если он в режиме сервиса, конфигурации или запросе
            record.decision = with_mode(record.decision, final)
            record = redact_decision_record(record, self.iban_hash_key)
            record.decision.latency_ms = int((time.perf_counter() - t0) * 1000)
            if self.journal is not None:
                self.journal.append([record])
            # история клиента и получателя следует тому, что банк применил: в SHADOW (applied_action =
            # ALLOW) платёж исполняется сразу и входит в историю как ALLOW; в журнале — оба поля
            self.store.record_decision(request, applied_decision(record.decision))
            out = record.model_copy(update={"decision": record.decision.model_copy(
                update={"latency_ms": int((time.perf_counter() - t0) * 1000)})})
            self.memory.remember(out)  # повтор платежа отвечает тем же, что и первый ответ
            return out

    def _with_watchlist(self, snap: OnlineSnapshot, request: PaymentRequest) -> OnlineSnapshot:
        if self.watchlist is None:
            return snap
        try:
            index = self.watchlist()
        except Exception:  # noqa: BLE001 - хранилище недоступно: остаются метки MULE онлайн-хранилища
            log.exception("watchlist не прочитан; решение без записей watchlist")
            return snap
        return apply_watchlist(snap, request, index, self.iban_hash_key)

    def decide(self, request: PaymentRequest) -> Decision:
        return self.decide_record(request).decision

    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> Decision:
        """Ответы клиента на вопросы (только повышают решение); запись CHALLENGE_ANSWERED в журнал."""
        with self.memory.lock, self._lock:
            rec = self.memory.get(decision_id)
            if rec is None:
                raise FileNotFoundError(f"решения {decision_id} нет ни в памяти процесса, ни в журнале решений")
            new = redact_decision_record(decision.apply_challenge_answers(rec, answers, self.config), self.iban_hash_key)
            new.decision = with_mode(new.decision, rec.decision.mode)  # режим — тот, в котором принято решение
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
        """Исход поручения, по которому движок принимал решение (см. :func:`record_outcome`)."""
        with self.memory.lock, self._lock:  # тот же порядок блокировок, что в decide_record
            return record_outcome(payment_id, outcome, occurred_at, memory=self.memory, store=self.store,
                                  iban_hash_key=self.iban_hash_key, events_dir=events_dir, outcomes=outcomes)


def applied_decision(d: Decision) -> Decision:
    """Decision для онлайн-хранилища: ``decision`` = ``applied_action`` (что банк применил на деле).
    В SHADOW остановленный сервисом платёж исполняется сразу — в истории он как ALLOW."""
    if d.decision == d.applied_action:
        return d
    return d.model_copy(update={"decision": d.applied_action})


def record_outcome(
    payment_id: str, outcome: "OutcomeKind", occurred_at: datetime, *, memory: DecisionMemory,
    store: OnlineStore | None, iban_hash_key: bytes, events_dir: Path, outcomes: "OutcomeLog",
) -> "OutcomeResult":
    """Исход поручения (POST /v1/serving/payments/{id}/outcome).

    Строка поручения с исходом (и его сессия) дописывается в хранилище событий — так её видит
    актуальный датасет и офлайн-расчёт признаков. known_at строки — когда платёж вошёл в историю
    онлайн. Это определяет ``applied_action`` (что банк применил), а не ``decision``: ALLOW / WARN, а в
    SHADOW — любое решение, — requested_at (вошёл сразу); остановленные — ``occurred_at``.
    Затем онлайн-хранилище (``store``; None — модели не загружены, пишутся только события):
    EXECUTED → confirm_execution(known_at); CANCELLED / REJECTED → cancel_payment (офлайн такие
    исходы исключены, EXCLUDED_OUTCOMES). Повтор того же исхода ничего не пишет; другой исход для
    того же платежа → OutcomeConflict.
    """
    stored_outcome = OUTCOME_TO_PAYMENT[outcome]
    with memory.lock:
        rec = memory.by_payment(payment_id)
        if rec is None:
            raise FileNotFoundError(f"решения по платежу {payment_id} нет ни в памяти процесса, ни в журнале")
        request = redact_payment_request(rec.request, iban_hash_key)
        requested_at = to_aware(request.requested_at)
        occurred_at = to_aware(occurred_at)
        if occurred_at < requested_at:
            raise ValueError(f"occurred_at {occurred_at.isoformat()} раньше requested_at {requested_at.isoformat()}")
        action = PaymentAction(rec.decision.decision)
        stopped = PaymentAction(rec.decision.applied_action) not in features.RECORD_IMMEDIATELY
        prev = outcomes.get(payment_id)
        if prev is not None:
            if prev != stored_outcome.value:
                raise OutcomeConflict(f"для платежа {payment_id} уже записан исход {prev}")
            return OutcomeResult(payment_id=payment_id, decision_id=rec.decision_id, decision=action,
                                 outcome=outcome, occurred_at=occurred_at, history="unchanged", repeated=True)
        known_at = occurred_at if stopped else requested_at
        facts_eur = rec.facts.amount_eur if rec.facts is not None else None
        write_outcome_events(events_dir, request, stored_outcome, known_at=known_at,
                             amount_eur=facts_eur, iban_hash_key=iban_hash_key)
        outcomes.remember(payment_id, stored_outcome.value)
        history: Literal["added", "removed", "unchanged"] = "unchanged"
        if store is None:
            log.warning("исход %s платежа %s: модели не загружены, записан только в события", outcome, payment_id)
        elif outcome == "EXECUTED":
            history = "added" if store.confirm_execution(payment_id, executed_at=known_at, request=request) \
                else "unchanged"
        else:  # остановленный платёж в истории не был — снимается только ожидание
            removed = store.cancel_payment(payment_id)
            history = "removed" if removed and not stopped else "unchanged"
        log.info("исход %s платежа %s (решение %s): история %s", outcome, payment_id, action.value, history)
        return OutcomeResult(payment_id=payment_id, decision_id=rec.decision_id, decision=action, outcome=outcome,
                             occurred_at=occurred_at, history=history, repeated=False)


# ---------------------------------------------------------------------------
# Исход поручения (POST /v1/serving/payments/{payment_id}/outcome)
# ---------------------------------------------------------------------------

OutcomeKind = Literal["EXECUTED", "CANCELLED", "REJECTED"]
OUTCOME_TO_PAYMENT: dict[str, PaymentOutcome] = {
    "EXECUTED": PaymentOutcome.EXECUTED,
    "CANCELLED": PaymentOutcome.CANCELLED_BY_CUSTOMER,
    "REJECTED": PaymentOutcome.REJECTED,
}


class OutcomeConflict(Exception):
    """Для платежа уже записан другой исход (HTTP 409)."""


class OutcomeResult(BaseModel):
    payment_id: str
    decision_id: str
    decision: PaymentAction
    outcome: OutcomeKind
    occurred_at: datetime
    history: Literal["added", "removed", "unchanged"]
    """Что стало с историей клиента и получателя онлайн: added — платёж вошёл (подтверждено
    исполнение остановленного), removed — исключён (неисполненный исход), unchanged — без изменений."""
    repeated: bool = False
    """Тот же исход уже был записан: ничего не изменилось."""


def to_aware(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


class OutcomeLog:
    """Записанные исходы: payment_id → PaymentOutcome. При первом обращении восстанавливается из
    хранилища событий (``events/payments/*.parquet``), так что повтор идемпотентен и после рестарта."""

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
        """После удаления субъекта: восстановить из хранилища событий заново."""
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
    """Строка поручения с исходом и строка его сессии → хранилище событий (stored-форма, без
    открытого IBAN). Сессия нужна для ссылки payments.session_id в актуальном датасете; её
    known_at = requested_at, как у сессии запроса онлайн."""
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
    """(строка сессии, строка поручения) запроса в stored-форме; ``outcome`` None — исход не сообщён."""
    req = redact_payment_request(request, iban_hash_key)
    t = to_aware(req.requested_at)
    if amount_eur is None:
        if req.currency.upper() != "EUR":
            raise ValueError(f"{req.payment_id}: нет суммы в EUR для валюты {req.currency}")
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
        # реквизиты поставщика — только хеши (как в журнале решений): офлайн-признаки supplier_* видят
        # того же поставщика, что онлайн
        "supplier_id_hash": req.supplier_id_hash, "supplier_name_hash": req.supplier_name_hash,
        "event_time": t, "known_at": max(to_aware(known_at), t),
    }
    return session_row, payment_row


# ---------------------------------------------------------------------------
# Режим сервиса SHADOW / LIVE (GET/PUT /v1/settings/mode)
# ---------------------------------------------------------------------------


class ModeConflict(Exception):
    """Перейти в LIVE нельзя (HTTP 409): нет выпущенных моделей или они не загружены."""


def _initial_mode(s: Settings, ready: bool) -> ServiceModeState:
    """Режима в хранилище ещё нет. Новая установка (нет CHAMPION) — SHADOW. Установка, где выпуск
    уже действовал до появления режима сервиса и загружается (``ready``), сохраняет прежнее
    поведение — LIVE; выпуск есть, но не загрузился (например, реестр перенесён в Postgres, а пакетов
    моделей в TI_DATA_DIR нет) — SHADOW."""
    rel = registry.active_release(_reg(s))
    if rel.models is not None and ready:
        return ServiceModeState(mode=DecisionMode.LIVE, changed_at=_now(), changed_by="system",
                                reason="существующая установка с выпуском: прежнее поведение (LIVE)")
    if rel.models is not None:
        return ServiceModeState(mode=DecisionMode.SHADOW, changed_at=_now(), changed_by="system",
                                reason="выпуск есть, но модели не загрузились: SHADOW до проверки")
    return ServiceModeState(mode=DecisionMode.SHADOW, changed_at=_now(), changed_by="system",
                            reason="новая установка")


SHADOW_MODE_NOTICE = ("Режим SHADOW: решения считаются и пишутся в журнал, но applied_action всегда ALLOW — "
                      "сервис ничего не останавливает. Включить применение решений: PUT /v1/settings/mode "
                      "{\"mode\": \"LIVE\"} (ключ администратора).")


def mode_notice(mode: DecisionMode | ServiceModeState) -> str | None:
    """Предупреждение для людей, когда режим SHADOW (None — LIVE)."""
    m = mode.mode if isinstance(mode, ServiceModeState) else DecisionMode(mode)
    return SHADOW_MODE_NOTICE if m == DecisionMode.SHADOW else None


def current_service_mode(s: Settings, *, persist: bool = False, ready: bool = True) -> ServiceModeState:
    """Режим из хранилища состояния; нет — начальный (:func:`_initial_mode`; ``ready`` — загружены ли
    модели выпуска), с ``persist`` он записывается."""
    st = storage(s).state
    raw = st.get(SERVICE_MODE_KEY)
    if raw is not None:
        return ServiceModeState.model_validate(raw)
    mode = _initial_mode(s, ready)
    if persist:
        st.set(SERVICE_MODE_KEY, mode.model_dump(mode="json"))
        log.info("режим сервиса: %s (%s)", mode.mode.value, mode.reason)
    return mode


def live_blockers(s: Settings, not_ready: "NotReady | None" = None) -> list[str]:
    """Почему нельзя в LIVE (пусто — можно). ``not_ready`` — почему модели процесса не загружены."""
    out: list[str] = []
    if registry.active_release(_reg(s)).models is None:
        out.append("нет выпущенных моделей (CHAMPION): выполните approve/promote или `ti bootstrap`")
    elif not_ready is not None:
        out.append(f"модели не загружены: {not_ready}")
    return out


def set_service_mode(
    s: Settings, mode: DecisionMode, *, actor: str, reason: str = "", not_ready: "NotReady | None" = None
) -> ServiceModeState:
    """Записать режим сервиса. LIVE при :func:`live_blockers` → ModeConflict, режим не меняется."""
    if mode == DecisionMode.LIVE:
        blockers = live_blockers(s, not_ready)
        if blockers:
            raise ModeConflict("; ".join(blockers))
    new = ServiceModeState(mode=mode, changed_at=_now(), changed_by=actor[:100], reason=reason[:500])
    before = current_service_mode(s).mode
    # аудит до записи: сбой аудита → AuditUnavailable, режим не меняется
    audit_event(s, "mode", actor=actor, subject=mode.value, detail={"from": before.value, "to": mode.value,
                                                                     "reason": new.reason})
    storage(s).state.set(SERVICE_MODE_KEY, new.model_dump(mode="json"))
    log.info("режим сервиса → %s (%s)%s", mode.value, new.changed_by, f": {new.reason}" if new.reason else "")
    return new


READINESS_KEY = "service.readiness"
"""Состояние сервиса: принимаются ли решения ({ready, reason, detail, mode, at, since}). Пишет
:func:`record_readiness` при смене; читает GET /v1/monitoring."""


def record_readiness(s: Settings, not_ready: "NotReady | None") -> dict[str, Any]:
    """Готовность процесса после загрузки движка → состояние сервиса и аудит (событие ``readiness``,
    роль ``system``), только при смене. Сервис в LIVE, а модели не загрузились (после перезапуска,
    битый пакет) — режим остаётся записанным, решения отвечают 503, здесь — след этого."""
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
    if prev or not_ready is not None:  # первая запись «готов» без прежней истории — не событие
        audit_event(s, "readiness", role="system", strict=False,
                    detail={"ready": cur["ready"], "reason": cur["reason"], "mode": mode,
                            "live_without_models": mode == DecisionMode.LIVE.value and not_ready is not None})
    if not_ready is not None and mode == DecisionMode.LIVE.value:
        log.error("сервис в LIVE, но модели не загружены (%s): решения отвечают 503", not_ready)
    try:
        st.set(READINESS_KEY, cur)
    except Exception:  # noqa: BLE001 - след готовности не мешает старту
        log.exception("готовность не записана в состояние сервиса")
    return cur


# ---------------------------------------------------------------------------
# Мониторинг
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
# bootstrap: каталог загрузки → выпуск одной командой
# ---------------------------------------------------------------------------


class ApprovalResult(BaseModel):
    version: str
    approved: bool
    blocking_failures: list[str] = Field(default_factory=list)
    forced_approval: list[str] = Field(default_factory=list)


class BootstrapResult(BaseModel):
    """Итог `ti bootstrap`: что сделано, сколько заняло, почему остановилось."""

    dataset_id: str | None = None
    """TRAINING-версия каталога (на ней обучение)."""
    serving_dataset_id: str | None = None
    """SERVING-версия того же каталога (история движка решений)."""
    dataset_warnings: int = 0
    run: TrainingRun | None = None
    control_cases: list[ControlCaseResult] = Field(default_factory=list)
    approvals: list[ApprovalResult] = Field(default_factory=list)
    promoted: bool = False
    release: ActiveRelease | None = None
    stopped: str | None = None
    """Почему цепочка остановилась до promote (None — дошла до конца)."""
    service_mode: DecisionMode | None = None
    """Режим сервиса после bootstrap (новая установка — SHADOW: решения не применяются)."""
    reused: list[str] = Field(default_factory=list)
    """Версии, которые уже были загружены с тем же содержимым (повторный bootstrap того же каталога):
    вторая копия истории не создаётся."""
    already_bootstrapped: bool = False
    """Каталог уже загружен и действующий выпуск обучен на нём: ничего не делалось."""
    notes: list[str] = Field(default_factory=list)
    """Пояснения для человека (печатает `ti bootstrap`)."""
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
    """datasets commit (дважды: TRAINING и SERVING — контуры независимы, а после bootstrap сервис должен
    сразу решать по клиентам каталога на их истории) → признаки → обучение 3 → 1 → 2 (out-of-fold
    mule_score) → пороги из бюджетов → контрольные случаи (на SERVING-истории) → approve → promote.
    ``serving=False`` — только TRAINING: история клиентов придёт отдельно (база банка, ``ti sources bank init``);
    контрольные случаи без истории их клиентов пропускаются.

    Если у любой модели есть блокирующие провалы (проверки обучения, контрольные случаи),
    без ``force`` ничего не одобряется: результат с ``stopped``. С ``force`` одобрение
    записывается в реестр как принудительное.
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
        res.notes.append(f"Каталог уже загружен: {', '.join(res.reused)} — то же содержимое, новые версии не "
                         "созданы (вторая копия истории не нужна).")
    if others and len(res.reused) < len(new_ids):
        res.notes.append(f"В TI_DATA_DIR уже были другие версии ({', '.join(others)}): новые объединяются с ними "
                         "(обучение — на новой TRAINING-версии, история движка — на всех SERVING). Для отдельной "
                         "установки используйте новый TI_DATA_DIR.")
    if len(res.reused) == len(new_ids) and _release_trained_on(s, res.dataset_id):
        res.already_bootstrapped = True
        res.promoted = True
        res.release = registry.active_release(_reg(s))
        res.service_mode = current_service_mode(s).mode
        res.notes.append("Действующий выпуск уже обучен на этих данных: bootstrap ничего не делал. "
                         "Переобучить — POST /v1/training/runs или `ti train --dataset <id>`.")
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
            "approve запрещён: блокирующие провалы — "
            + "; ".join(f"{run.models[n]}: {', '.join(f)}" for n, f in failures.items() if f)
            + ". Повторите с --force, чтобы одобрить вопреки им (будет записано в реестр)."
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
# Удаление по запросу субъекта (POST /v1/serving/subjects/{customer_id}/erase)
# ---------------------------------------------------------------------------

ERASURES_KEY = "audit.erasures"
"""Состояние сервиса: псевдоним субъекта → [{erasure_id, at}] (повторное удаление идемпотентно)."""
DATASET_ERASURES_KEY = "audit.dataset_erasures"
"""Состояние сервиса: dataset_id → [erasure_id] (отметка есть и в manifest.json: report, check=subject_erased)."""
RETRAIN_REQUIRED_KEY = "audit.retrain_required"
"""Состояние сервиса: версия модели → {erasures, datasets, feature_tables, at} — «требует переобучения»
(в ModelEntry такого поля нет)."""
ERASE_PENDING_KEY = "audit.erase_pending"
"""Состояние сервиса: псевдоним субъекта → {erasure_id, started_at, ids} — начатое и не законченное
удаление. Идентификаторы открытым текстом нужны для повтора; запись снимается по завершении и самим
удалением не обезличивается."""
ERASED_CHECK = "subject_erased"

_DISCOVER_COLUMNS = ("customer_id", "account_id", "debtor_account_id", "payment_id", "session_id", "payee_id",
                     "transaction_id", "device_id", "iban_hash")
_COLLECT = {"account_id": "accounts", "debtor_account_id": "accounts", "payment_id": "payments",
            "session_id": "sessions", "payee_id": "payees", "transaction_id": "transactions"}
_ERASE_LOCK = threading.RLock()
"""Удаление субъекта и запись данных (commit, метки) в одном процессе не идут одновременно."""


def _release_trained_on(s: Settings, dataset_id: str | None) -> bool:
    """Действующий выпуск есть и все три модели обучены на ``dataset_id``."""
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
        except Exception:  # noqa: BLE001 - запуска нет или не читается: считаем, что не на этих данных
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
    """Файл таблицы владельца: удалить строки субъекта, заменить его идентификаторы. → (удалено, заменено, строк после)."""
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
    """JSON / JSONL: элементы субъекта (drop_owned) удаляются, идентификаторы заменяются псевдонимами."""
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
    """Строки субъекта (customer_id или его счёт) → его счета, платежи, сессии, получатели, проводки,
    хеши IBAN его счетов; устройства — только те, что не встречаются у других клиентов."""
    found: dict[str, set[str]] = {}
    mine_devices: set[str] = set()
    other_devices: set[str] = set()
    cid, accounts = ids.customer_id, ids.get("accounts")
    for f in files:
        try:
            names = pq.read_schema(f).names if f.suffix == ".parquet" else list(pd.read_csv(f, nrows=0).columns)
        except Exception:  # noqa: BLE001 - не таблица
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
                        continue  # проводка по счёту: счёт уже известен
                    found.setdefault(cat, set()).add(v)
            if by_customer and "account_id" in row and isinstance(row.get("iban_hash"), str):
                found.setdefault("iban_hashes", set()).add(row["iban_hash"])
            if isinstance(row.get("device_id"), str) and row["device_id"]:
                mine_devices.add(row["device_id"])
    if mine_devices - other_devices:
        found["devices"] = mine_devices - other_devices
    return found


def _eraser_datasets(s: Settings) -> "audit_pkg.Eraser":
    """Сырое хранилище (загрузки, метки, события) и версии датасета: строки субъекта удаляются,
    в manifest.json затронутой версии — число строк и отметка ``subject_erased``."""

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
                    continue  # ниже, вместе с отметкой
                # контрольные случаи субъекта удаляются целиком, прочее — замена идентификаторов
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
    """manifest.json: строки сущностей после удаления, отметка ``subject_erased`` (count, expected=erasure_id)."""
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
    if not marked:  # затронуты только контрольные случаи или замены — отметка на первой сущности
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
    """Запись журнала решений субъекта: идентификаторы → псевдонимы, поля с личными данными очищены."""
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
    """Журнал решений: записи субъекта обезличиваются (не удаляются: журнал — основа мониторинга и
    отчётности), в чужих записях его идентификаторы заменяются псевдонимами."""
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
                    parse_decision_line(new_line, f.name)  # запись остаётся читаемой
                    res.records_pseudonymized += int(mine)
                    res.values_pseudonymized += n
                    changed = changed or new_line != line
                    out.append(new_line)
                if changed:
                    res.files += 1
                    if not ctx.dry_run:
                        _atomic_text(f, "".join(x + "\n" for x in out if x.strip()))
            if not ctx.dry_run and res.files and hasattr(st, "reset_index"):
                st.reset_index()  # индекс журнала строится заново
        return res

    return audit_pkg.Eraser(owner="decisions", erase=erase, discover=discover)


def _journal_docs(st: Any, ids: "audit_pkg.SubjectIds") -> Iterator[dict[str, Any]]:
    """Записи журнала, где упоминается customer_id субъекта (для поиска его платежей)."""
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
    """Записи watchlist остаются (защита от мошенничества), идентификатор субъекта → псевдоним.
    Срабатывать они продолжают: индекс watchlist ищет платёж и по псевдониму счёта / хеша IBAN
    (``WatchlistCache(alias=Pseudonymizer(ключ))``), повторное внесение находит ту же запись."""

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
    """Пакеты моделей: идентификаторы в отчётах (контрольные случаи) → псевдонимы. Модели, обученные на
    затронутых версиях датасета или таблицах признаков, — «требует переобучения» (состояние сервиса)."""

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
                except Exception:  # noqa: BLE001 - не пакет модели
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
    """Состояние сервиса и запуски обучения (через протоколы хранилищ: файлы и Postgres одинаково)."""

    def erase(ctx: "audit_pkg.ErasureContext") -> "audit_pkg.OwnerResult":
        res = audit_pkg.OwnerResult(owner="service_state")
        st = storage(s)
        state = getattr(st.state, "inner", st.state)
        for key, value in state.items().items():
            if key == ERASE_PENDING_KEY:  # список идентификаторов для повтора; снимается по завершении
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
    """Прочие файлы TI_DATA_DIR вне папок владельцев выше (кроме аудита): замена идентификаторов."""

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
    """«Удалить субъекта» каждого владельца данных; порядок важен: датасеты и признаки — до реестра моделей."""
    return [_eraser_datasets(s), _eraser_features(s), _eraser_decisions(s), _eraser_mule(s),
            _eraser_watchlist(s), _eraser_models(s), _eraser_service_state(s), _eraser_other_files(s)]


EraseFinalize = Callable[[Callable[[], "audit_pkg.OwnerResult"]], None]
"""Последний шаг удаления от Service: получает «дочистить журнал решений» и вызывает его под короткой
блокировкой решений вместе со сбросом памяти и подменой движка."""


def _pending_ids(customer_id: str, raw: dict[str, Any]) -> "audit_pkg.SubjectIds":
    ids = audit_pkg.SubjectIds(customer_id=customer_id)
    for cat, values in (raw.get("ids") or {}).items():
        if cat in audit_pkg.CATEGORIES:
            ids.add(cat, values)
    return ids


def run_erase(
    s: Settings, customer_id: str, *, actor: str, dry_run: bool = False, finalize: EraseFinalize | None = None
) -> "audit_pkg.ErasureReport":
    """Удалить субъекта у всех владельцев данных (``ti.audit.erase_subject``).

    - Список идентификаторов субъекта сохраняется в состоянии сервиса (:data:`ERASE_PENDING_KEY`) до
      первого изменения; повтор после сбоя посередине берёт сохранённый список и прежний erasure_id
      (``resumed``), иначе часть идентификаторов уже не найти. По завершении запись снимается.
    - Аудит: план — до изменений (сбой → AuditUnavailable, ничего не меняется), итог — после (``phase``).
    - Загрузка данных (commit, метки) ждёт конца удаления (:data:`_ERASE_LOCK`): новая версия датасета
      не появится с ещё не удалёнными строками. Решения по платежам не ждут: журнал решений
      дочищается в ``finalize`` (Service: короткая блокировка решений, сброс памяти, подмена движка).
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
            r = journal_eraser.erase(ctx)  # записи, добавленные за время удаления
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
            log.info("удаление субъекта %s (%s%s): %s", report.subject, report.erasure_id,
                     ", продолжение" if report.resumed else "",
                     {o.owner: o.rows_deleted + o.records_pseudonymized + o.values_pseudonymized for o in report.owners})
    return report


def retrain_required(s: Settings) -> dict[str, Any]:
    """Модели с отметкой «требует переобучения» после удаления данных (версия → причина)."""
    return dict(storage(s).state.get(RETRAIN_REQUIRED_KEY) or {})


def dump(obj: Any) -> Any:
    """JSON-совместимое представление (для CLI и API)."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", by_alias=True)
    if isinstance(obj, list):
        return [dump(o) for o in obj]
    if isinstance(obj, dict):
        return {k: dump(v) for k, v in obj.items()}
    return obj
