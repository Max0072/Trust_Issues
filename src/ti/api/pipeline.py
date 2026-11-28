"""Слой сборки: связывает модули в цепочки BUILD.md. Общий для ti.cli и ti.api.

Только здесь (и в ti.cli / ti.api) разрешено импортировать несколько модулей сразу.
Модули получают пути к артефактам и загруженные объекты аргументами.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

import pandas as pd
from pydantic import BaseModel, Field

from ti import datasets, decision, features, models, monitoring, mule, registry, training
from ti.contracts import (
    CONTROL_CASES_FILE,
    ActiveRelease,
    ChallengeAnswer,
    ControlCaseResult,
    Decision,
    DecisionConfig,
    DecisionRecord,
    LabelRow,
    ModelEntry,
    ModelName,
    ModelRunner,
    ModelVersions,
    MonitoringSummary,
    OnlineStore,
    PaymentRequest,
    SubjectType,
    ThresholdFitReport,
    TrainingParams,
    TrainingRun,
    TrainingRunStatus,
    ValidationReport,
    append_decision_records,
    check_config_models,
    iban_key_fingerprint,
    paths,
    read_control_cases,
    read_dataset_manifest,
    read_decision_config,
    read_decision_log,
    read_json,
    read_labels,
    read_model_manifest,
    read_training_report,
    redact_decision_record,
    write_decision_config,
    write_json,
    write_training_report,
)
from ti.contracts.versions import TRAINING_RUN_SCHEMA_VERSION, ContractMismatch

log = logging.getLogger("ti")

RULES_ONLY_CONFIG_VERSION = "dc-0000"
"""Встроенная конфигурация режима деградации (decision.default_config, на диск не пишется)."""
NO_MODEL = "none"
_ID_LOCK = threading.Lock()
ALLOW_EMPTY_IBAN_KEY_ENV = "TI_ALLOW_EMPTY_IBAN_KEY"
MAX_UPLOAD_MB_ENV = "TI_MAX_UPLOAD_MB"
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
        return paths.registry_path(self.data_root)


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


def run_commit(src_dir: Path, s: Settings, *, source: str | None = None) -> ValidationReport:
    """`ti datasets commit <dir>`: файлы каталога → загрузка → проверка → версия датасета."""
    return datasets.commit_directory(
        src_dir,
        paths.uploads_root(s.data_root),
        paths.datasets_root(s.data_root),
        iban_hash_key=s.iban_hash_key,
        labels_store_dir=paths.labels_dir(s.data_root),
        source=source,
    )


def upload_create(s: Settings) -> str:
    return datasets.create_upload(paths.uploads_root(s.data_root))


def _existing_upload(upload_id: str, s: Settings) -> Path:
    d = paths.upload_dir(upload_id, s.data_root)
    if not d.is_dir():
        raise FileNotFoundError(f"загрузки {upload_id} нет")
    return d


def upload_put(
    upload_id: str, entity: str, data: bytes | Path, s: Settings, *, fmt: Literal["parquet", "csv"] | None = None
) -> Path:
    d = _existing_upload(upload_id, s)
    if entity in ("control_cases", CONTROL_CASES_FILE):
        return datasets.put_control_cases(d, data)
    return datasets.put_entity_file(d, entity, data, fmt=fmt)


def upload_commit(upload_id: str, s: Settings, *, source: str | None = None) -> ValidationReport:
    return datasets.commit_upload(
        _existing_upload(upload_id, s),
        paths.datasets_root(s.data_root),
        iban_hash_key=s.iban_hash_key,
        labels_store_dir=paths.labels_dir(s.data_root),
        source=source,
    )


def run_append_labels(rows: Sequence[LabelRow], s: Settings) -> Path:
    return datasets.append_labels(paths.labels_dir(s.data_root), rows)


def current_dataset_id(s: Settings) -> str | None:
    """«Актуальный датасет»: все версии + хранилище меток (datasets.current_dataset).
    Если объединение не удалось — последняя версия, с предупреждением в журнале процесса."""
    root = paths.datasets_root(s.data_root)
    try:
        m = datasets.current_dataset(root, labels_store_dir=paths.labels_dir(s.data_root))
    except Exception as exc:  # noqa: BLE001 - деградация: берём последнюю версию
        log.warning("актуальный датасет не собран (%s: %s); беру последнюю версию", type(exc).__name__, exc)
        m = datasets.latest_dataset(root)
    return m.dataset_id if m is not None else None


def run_features(dataset_id: str, subject: SubjectType, s: Settings):
    return features.build_feature_table(
        paths.dataset_dir(dataset_id, s.data_root), subject, paths.feature_tables_root(s.data_root)
    )


# ---------------------------------------------------------------------------
# train: 3 → 1 → 2, пороги, контрольные случаи
# ---------------------------------------------------------------------------


def _champion_dir(s: Settings, name: ModelName) -> Path | None:
    entry = registry.champion(s.registry, name)
    return paths.model_package_dir(entry.version, s.data_root) if entry is not None else None


def new_training_run(dataset_id: str, s: Settings) -> TrainingRun:
    """Выдать run_id и записать запуск со статусом QUEUED (для фонового обучения)."""
    if not (paths.dataset_dir(dataset_id, s.data_root) / "manifest.json").exists():
        raise FileNotFoundError(f"версии датасета {dataset_id} нет")
    with _ID_LOCK:
        run_id = paths.next_id(paths.data_dir(s.data_root) / "training_runs", "tr_", ".json")
        run = TrainingRun(run_id=run_id, status=TrainingRunStatus.QUEUED, dataset_id=dataset_id, created_at=_now())
        write_json(paths.training_run_path(run_id, s.data_root), run)
    return run


def read_training_run(run_id: str, s: Settings) -> TrainingRun:
    p = paths.training_run_path(run_id, s.data_root)
    if not p.exists():
        raise FileNotFoundError(f"запуска обучения {run_id} нет")
    return read_json(p, TrainingRun, TRAINING_RUN_SCHEMA_VERSION, "training_run")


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
    """Полный запуск обучения. Пишет TrainingRun в data/training_runs/<run_id>.json по ходу.

    При ошибке запуск получает status=FAILED и понятный ``error`` (например, в данных один
    класс), исключение пробрасывается дальше (CLI печатает его без трассировки).
    """
    params = params or TrainingParams()
    root = s.data_root
    if run_id is None:
        run = new_training_run(dataset_id, s)
    else:
        run = read_training_run(run_id, s)
    run.status, run.started_at = TrainingRunStatus.RUNNING, _now()
    run_path = paths.training_run_path(run.run_id, root)
    write_json(run_path, run)
    t = run.timings_s
    try:
        ds_dir = paths.dataset_dir(dataset_id, root)
        ds_report = read_dataset_manifest(ds_dir).report
        n_ds_warn = sum(len(e.warnings) for e in ds_report.entities.values())
        if n_ds_warn:
            run.warnings.append(f"{dataset_id}: {n_ds_warn} предупреждений проверки данных (см. manifest.json)")
        ft_root = paths.feature_tables_root(root)

        with _timed(t, "features"):
            acct = features.build_feature_table(ds_dir, SubjectType.ACCOUNT, ft_root)
            pay = features.build_feature_table(ds_dir, SubjectType.PAYMENT, ft_root)
        run.feature_tables.update(accounts=acct.feature_table_id, payments=pay.feature_table_id)
        write_json(run_path, run)

        # Модель 3
        mule_v = registry.next_model_version(s.registry, paths.models_root(root), ModelName.MULE)
        with _timed(t, "mule"):
            training.train_mule(
                paths.feature_table_dir(acct.feature_table_id, root),
                paths.model_package_dir(mule_v, root),
                version=mule_v,
                training_run_id=run.run_id,
                params=params,
                champion_package_dir=_champion_dir(s, ModelName.MULE),
            )
        registry.register(s.registry, paths.model_package_dir(mule_v, root), data_root=root)
        run.models[ModelName.MULE] = mule_v
        write_json(run_path, run)

        # mule_score без утечки → таблица платежей
        with _timed(t, "mule_oof"):
            oof = training.mule_oof_scores(paths.feature_table_dir(acct.feature_table_id, root), ft_root, params=params)
            pay_mule = features.attach_mule_scores(
                paths.feature_table_dir(pay.feature_table_id, root),
                paths.feature_table_dir(oof.feature_table_id, root),
                ft_root,
            )
        run.feature_tables.update(accounts_scored=oof.feature_table_id, payments_with_mule=pay_mule.feature_table_id)
        pay_dir = paths.feature_table_dir(pay_mule.feature_table_id, root)

        # Модель 1, затем 2
        for name, fn in ((ModelName.FRAUD, training.train_fraud), (ModelName.SCAM_TYPE, training.train_scam_type)):
            v = registry.next_model_version(s.registry, paths.models_root(root), name)
            with _timed(t, name.value):
                fn(
                    pay_dir,
                    paths.model_package_dir(v, root),
                    version=v,
                    training_run_id=run.run_id,
                    params=params,
                    champion_package_dir=_champion_dir(s, name),
                )
            registry.register(s.registry, paths.model_package_dir(v, root), data_root=root)
            run.models[name] = v
            write_json(run_path, run)

        mv = ModelVersions(fraud=run.models[ModelName.FRAUD], scam_type=run.models[ModelName.SCAM_TYPE], mule=mule_v)
        with _timed(t, "thresholds"):
            cfg = run_fit_thresholds(mv.fraud, s, models=mv)
        run.decision_config_version = cfg.version
        if cfg.fit_report is not None:
            run.warnings += [f"черновик порогов {cfg.version}: {w}" for w in cfg.fit_report.warnings]

        with _timed(t, "control_cases"):
            results = run_control_cases(dataset_id, mv, cfg, s)
        for v in mv.as_dict().values():
            pkg = paths.model_package_dir(v, root)
            rep = read_training_report(pkg)
            rep.control_cases = results
            rep.decision_config_version = cfg.version
            write_training_report(pkg, rep)
            run.warnings += _report_warnings(v, s)
        if not results:
            run.warnings.append(f"{dataset_id}: нет control_cases.json — контрольные случаи не проверялись")
        for r in results:
            if not r.passed:
                run.warnings.append(f"контрольный случай {r.case_id} не пройден: {r.detail}")
        run.control_cases_passed = all(r.passed for r in results) if results else None
        run.status = TrainingRunStatus.SUCCEEDED
    except Exception as exc:  # noqa: BLE001 - запуск фиксирует любую ошибку в статусе
        run.status = TrainingRunStatus.FAILED
        run.error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, training.TrainingDataError):
            run.warnings.append("недостаточно размеченных данных для обучения: " + str(exc))
        raise
    finally:
        run.finished_at = _now()
        write_json(run_path, run)
    return run


def _fraud_scores(fraud_version: str, s: Settings) -> tuple[Path, pd.DataFrame]:
    """Таблица признаков, на которой обучена модель fraud, и её оценки по этой таблице."""
    pkg = paths.model_package_dir(fraud_version, s.data_root)
    runner = models_load(pkg)
    table_dir = paths.feature_table_dir(read_model_manifest(pkg).feature_table_id, s.data_root)
    return table_dir, models_score(runner, table_dir)


def run_fit_thresholds(fraud_version: str, s: Settings, *, models: ModelVersions | None = None) -> DecisionConfig:
    """`ti thresholds fit --model <version>`: черновик порогов под модель, привязка в реестре."""
    root = s.data_root
    if models is None:
        entry = registry.get_entry(s.registry, fraud_version)
        if entry.training_run_id is None:
            raise ContractMismatch(f"{fraud_version}: нет training_run_id, не найти версии моделей запуска")
        models = registry.release_versions(s.registry, entry.training_run_id)
    table_dir, scores = _fraud_scores(models.fraud, s)

    cfg_root = paths.decision_configs_root(root)
    with _ID_LOCK:
        version = paths.next_id(cfg_root, "dc-", ".json")
        rel = registry.active_release(s.registry)
        if rel.decision_config_version:
            base = read_decision_config(paths.decision_config_path(rel.decision_config_version, root))
        else:
            base = decision.default_config(models, version=version)
        cfg = decision.fit_thresholds(table_dir, scores, base, models=models, version=version)
        write_decision_config(paths.decision_config_path(cfg.version, root), cfg)
    for v in models.as_dict().values():
        registry.attach_decision_config(s.registry, v, cfg.version)
    return cfg


def models_load(package_dir: Path) -> ModelRunner:
    return models.load_model(package_dir)


def models_score(runner: ModelRunner, table_dir: Path) -> pd.DataFrame:
    return models.score_feature_table(runner, table_dir)


def run_control_cases(dataset_id: str, mv: ModelVersions, cfg: DecisionConfig, s: Settings) -> list[ControlCaseResult]:
    """Контрольные случаи датасета на моделях ``mv`` с конфигурацией ``cfg`` (журнал не пишется)."""
    ds_dir = paths.dataset_dir(dataset_id, s.data_root)
    if not (ds_dir / CONTROL_CASES_FILE).exists():
        return []
    cases = read_control_cases(ds_dir / CONTROL_CASES_FILE)
    engine = DecisionEngine.build(s, models_versions=mv, config=cfg, dataset_id=dataset_id, as_of=cases.as_of, log=False)
    return [decision.check_control_case(c, engine.decide_record(c.request), cfg) for c in cases.cases]


# ---------------------------------------------------------------------------
# Реестр и конфигурация решений
# ---------------------------------------------------------------------------


def run_approve(version: str, s: Settings, *, actor: str, force: bool = False, reason: str = "") -> ModelEntry:
    """CANDIDATE → CHALLENGER. Провалы проверок и контрольных случаев блокируют одобрение;
    ``force`` одобряет вопреки им, и это записывается в реестр (forced_approval, history)."""
    registry.get_entry(s.registry, version)  # нет версии → RegistryError раньше чтения файлов
    report = read_training_report(paths.model_package_dir(version, s.data_root))
    entry = registry.approve(s.registry, version, report, actor=actor, force=force, reason=reason)
    if entry.forced_approval:
        log.warning("%s одобрена с force (%s): %s", version, actor, ", ".join(entry.forced_approval))
    return entry


class ReleaseNotLoadable(registry.RegistryError):
    """Новый выпуск не загружается в полном режиме: реестр не изменён, работающий движок не подменён."""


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
                f"{what} не загружается в полном режиме ({type(exc).__name__}: {exc}); реестр не изменён"
            ) from exc
        out.append(engine)

    return check


def format_release(rel: ActiveRelease) -> str:
    m = rel.models
    return f"{m.fraud}+{m.scam_type}+{m.mule}@{rel.decision_config_version}" if m else f"@{rel.decision_config_version}"


def run_promote(version: str, s: Settings, *, actor: str, memory: "DecisionMemory | None" = None) -> ReleaseChange:
    """Выпуск ``version`` целиком (три модели запуска + конфигурация) → CHAMPION одной транзакцией.
    Перед записью реестра движок нового выпуска собирается в полном режиме; не собрался →
    ReleaseNotLoadable (HTTP 409, CLI код 1), реестр не меняется."""
    built: list[DecisionEngine] = []
    entry = registry.promote(s.registry, version, actor=actor, check=_full_mode_check(s, memory, built))
    return ReleaseChange(entry=entry, engine=built[0] if built else None)


def run_rollback(name: ModelName, s: Settings, *, actor: str, memory: "DecisionMemory | None" = None) -> ReleaseChange:
    """Откат выпуска целиком к прежнему; проверка полного режима — как в :func:`run_promote`."""
    built: list[DecisionEngine] = []
    entry = registry.rollback(s.registry, name, actor=actor, check=_full_mode_check(s, memory, built))
    return ReleaseChange(entry=entry, engine=built[0] if built else None)


def active_decision_config(s: Settings) -> DecisionConfig | None:
    rel = registry.active_release(s.registry)
    if rel.decision_config_version is None:
        return None
    return read_decision_config(paths.decision_config_path(rel.decision_config_version, s.data_root))


def run_put_decision_config(cfg: DecisionConfig, s: Settings, *, actor: str) -> DecisionConfig:
    """PUT /v1/decision-config: новая версия конфигурации для текущих CHAMPION, сразу активна.

    Версию выдаёт сервис (следующий dc-NNNN), based_on = прежняя активная. Модели
    конфигурации должны совпасть с CHAMPION (иначе ContractMismatch).
    """
    rel = registry.active_release(s.registry)
    if rel.models is None:
        raise registry.RegistryError("нет CHAMPION всех трёх моделей: конфигурацию не к чему привязать")
    check_config_models(cfg, rel.models)
    with _ID_LOCK:
        version = paths.next_id(paths.decision_configs_root(s.data_root), "dc-", ".json")
        new = cfg.model_copy(
            update={"version": version, "created_at": _now(), "based_on": rel.decision_config_version or cfg.based_on}
        )
        write_decision_config(paths.decision_config_path(version, s.data_root), new)
    registry.set_active_decision_config(s.registry, version, actor=actor)
    return new


def run_simulate(config: DecisionConfig | None, s: Settings) -> ThresholdFitReport:
    """POST /v1/decision-config/simulate: конфигурация (по умолчанию активная) на истории модели fraud."""
    rel = registry.active_release(s.registry)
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


def _load_mule_scores(store: OnlineStore, dataset_dir: Path, mule_runner: ModelRunner, as_of: datetime | None) -> None:
    """Снимок признаков счетов на момент сетки (полночь UTC ≤ as_of) → модель 3 → mule_score
    в онлайн-хранилище с этим моментом (та же сетка, что у офлайн-таблицы счетов)."""
    grid = features.mule_grid_moment(as_of or _now())
    with tempfile.TemporaryDirectory() as tmp:
        snap = features.build_feature_table(
            dataset_dir, SubjectType.ACCOUNT, Path(tmp), as_of=grid, with_labels=False
        )
        scored = mule.score_accounts(Path(tmp) / snap.feature_table_id, mule_runner, Path(tmp))
        store.load_mule_scores(mule.latest_scores(Path(tmp) / scored.feature_table_id), as_of=grid)


def _check_fingerprint(dataset_id: str, s: Settings) -> None:
    if read_dataset_manifest(paths.dataset_dir(dataset_id, s.data_root)).iban_key_fingerprint != iban_key_fingerprint(
        s.iban_hash_key
    ):
        raise ContractMismatch(f"{dataset_id}: IBAN захеширован другим ключом ({paths.IBAN_KEY_ENV})")


class EngineStatus(BaseModel):
    """Что сейчас принимает решения (для /healthz и журнала процесса)."""

    mode: Literal["full", "degraded"]
    degraded_reason: str | None = None
    models: ModelVersions | None = None
    decision_config_version: str | None = None
    dataset_id: str | None = None
    loaded_at: datetime
    load_seconds: float | None = None


_IDS_RE = re.compile(r'"decision_id":"([^"]+)","payment_id":"([^"]+)"')


class DecisionMemory:
    """Решения процесса по decision_id и payment_id. Одна на Service: переживает перезагрузку
    движка (promote, rollback, PUT конфигурации). При первом обращении восстанавливается из
    журнала решений (``log_dir``), так что ответы на вопросы и повтор /v1/decision работают и
    после рестарта процесса. В памяти — последние ``limit`` записей; более старые ищутся в журнале.
    """

    def __init__(self, log_dir: Path | None, *, limit: int = 10_000) -> None:
        self.log_dir = log_dir
        self.limit = limit
        self.lock = threading.RLock()
        self._records: OrderedDict[str, DecisionRecord] = OrderedDict()
        self._by_payment: dict[str, str] = {}
        self._loaded = log_dir is None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.log_dir is None or not self.log_dir.is_dir():
            return
        tail: OrderedDict[str, str] = OrderedDict()
        for path in sorted(self.log_dir.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                m = _IDS_RE.search(line)
                if m is not None:
                    decision_id, payment_id = m.group(1), m.group(2)
                else:
                    raw = json.loads(line)
                    decision_id, payment_id = raw.get("decision_id"), raw.get("payment_id")
                if not decision_id or not payment_id:
                    continue
                self._by_payment.setdefault(payment_id, decision_id)
                tail[decision_id] = line
                tail.move_to_end(decision_id)
                while len(tail) > self.limit:
                    tail.popitem(last=False)
        for decision_id, line in tail.items():
            self._records[decision_id] = DecisionRecord.model_validate_json(line)

    def _from_log(self, decision_id: str) -> DecisionRecord | None:
        """Последняя запись decision_id в журнале (DECISION или CHALLENGE_ANSWERED)."""
        if self.log_dir is None or not self.log_dir.is_dir():
            return None
        needle = f'"decision_id":"{decision_id}"'
        for path in sorted(self.log_dir.glob("*.jsonl"), reverse=True):
            found = None
            for line in path.read_text(encoding="utf-8").splitlines():
                if needle in line:
                    found = line
            if found is not None:
                return DecisionRecord.model_validate_json(found)
        return None

    def get(self, decision_id: str) -> DecisionRecord | None:
        with self.lock:
            self._ensure_loaded()
            rec = self._records.get(decision_id)
            return rec if rec is not None else self._from_log(decision_id)

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        with self.lock:
            self._ensure_loaded()
            decision_id = self._by_payment.get(payment_id)
            return self.get(decision_id) if decision_id is not None else None

    def remember(self, record: DecisionRecord) -> None:
        with self.lock:
            self._ensure_loaded()
            self._by_payment.setdefault(record.payment_id, record.decision_id)
            self._records[record.decision_id] = record
            self._records.move_to_end(record.decision_id)
            while len(self._records) > self.limit:
                self._records.popitem(last=False)


class DecisionEngine:
    """Онлайн-признаки → predict → слой решений → журнал. Один на процесс; вызовы сериализуются.

    Без ``runners`` — режим деградации: модели не вызываются, действуют только жёсткие
    правила (свой счёт, watchlist, существенность); Decision.degraded=True и в журнале.
    """

    RECENT_LIMIT = 10_000

    def __init__(
        self,
        store: OnlineStore,
        runners: dict[ModelName, ModelRunner] | None,
        config: DecisionConfig,
        log_dir: Path | None,
        *,
        dataset_id: str | None = None,
        degraded_reason: str | None = None,
        memory: DecisionMemory | None = None,
        iban_hash_key: bytes = b"",
    ) -> None:
        if runners is not None:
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
        self.log_dir = log_dir
        self.status = EngineStatus(
            mode="full" if runners is not None else "degraded",
            degraded_reason=None if runners is not None else (degraded_reason or "нет выпущенных моделей"),
            models=config.models if runners is not None else None,
            decision_config_version=config.version,
            dataset_id=dataset_id,
            loaded_at=_now(),
        )
        self._lock = threading.Lock()
        self.memory = memory if memory is not None else DecisionMemory(log_dir, limit=self.RECENT_LIMIT)
        self.iban_hash_key = iban_hash_key

    @property
    def degraded(self) -> bool:
        return self.runners is None

    @classmethod
    def build(
        cls,
        s: Settings,
        *,
        models_versions: ModelVersions,
        config: DecisionConfig,
        dataset_id: str,
        as_of: datetime | None = None,
        log: bool = True,
        memory: DecisionMemory | None = None,
    ) -> "DecisionEngine":
        root = s.data_root
        ds_dir = paths.dataset_dir(dataset_id, root)
        _check_fingerprint(dataset_id, s)
        runners = {ModelName(n): models_load(paths.model_package_dir(v, root)) for n, v in models_versions.as_dict().items()}
        store = features.build_online_store(ds_dir, iban_hash_key=s.iban_hash_key, as_of=as_of)
        _load_mule_scores(store, ds_dir, runners[ModelName.MULE], as_of)
        return cls(store, runners, config, paths.decision_log_dir(root) if log else None, dataset_id=dataset_id,
                   memory=memory, iban_hash_key=s.iban_hash_key)

    @classmethod
    def from_registry(cls, s: Settings, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Текущий выпуск: CHAMPION всех трёх моделей + активная конфигурация + актуальный датасет
        (если он не собирается или хеширован другим ключом — датасет модели fraud)."""
        return cls.from_release(s, registry.active_release(s.registry), memory=memory)

    @classmethod
    def from_release(cls, s: Settings, rel: ActiveRelease, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Движок выпуска ``rel`` в полном режиме (не читает реестр: так promote проверяет выпуск
        до записи). Не собирается → исключение."""
        if rel.models is None or rel.decision_config_version is None:
            raise RuntimeError("нет выпущенной модели: выполните `ti bootstrap <каталог>` или approve/promote")
        root = s.data_root
        cfg = read_decision_config(paths.decision_config_path(rel.decision_config_version, root), rel.models)
        dataset_id = current_dataset_id(s)
        try:
            if dataset_id is None:
                raise FileNotFoundError("нет версий датасета")
            _check_fingerprint(dataset_id, s)
        except (FileNotFoundError, ContractMismatch) as exc:
            fallback = read_model_manifest(paths.model_package_dir(rel.models.fraud, root)).dataset_id
            log.warning("онлайн-хранилище: %s; беру датасет модели fraud %s", exc, fallback)
            dataset_id = fallback
        return cls.build(s, models_versions=rel.models, config=cfg, dataset_id=dataset_id, memory=memory)

    @classmethod
    def rules_only(
        cls, s: Settings, *, reason: str, log: bool = True, memory: DecisionMemory | None = None
    ) -> "DecisionEngine":
        """Режим деградации: онлайн-хранилище из актуального датасета (если он есть и ключ IBAN
        тот же; иначе пустое), активная конфигурация или встроенная dc-0000."""
        store: OnlineStore = features.InMemoryOnlineStore()
        dataset_id = None
        try:
            dataset_id = current_dataset_id(s)
            if dataset_id is not None:
                _check_fingerprint(dataset_id, s)
                store = features.build_online_store(
                    paths.dataset_dir(dataset_id, s.data_root), iban_hash_key=s.iban_hash_key
                )
        except Exception as exc:  # noqa: BLE001 - без данных работаем на пустом хранилище
            log.warning("режим деградации без данных о клиентах: %s: %s", type(exc).__name__, exc)
            store, dataset_id = features.InMemoryOnlineStore(), None
        cfg = None
        try:
            cfg = active_decision_config(s)
        except Exception as exc:  # noqa: BLE001
            log.warning("активная конфигурация не читается (%s); беру встроенную", exc)
        if cfg is None:
            none = ModelVersions(fraud=NO_MODEL, scam_type=NO_MODEL, mule=NO_MODEL)
            cfg = decision.default_config(none, version=RULES_ONLY_CONFIG_VERSION)
        return cls(
            store, None, cfg, paths.decision_log_dir(s.data_root) if log else None,
            dataset_id=dataset_id, degraded_reason=reason, memory=memory, iban_hash_key=s.iban_hash_key,
        )

    @classmethod
    def load(
        cls, s: Settings, *, log_decisions: bool = True, memory: DecisionMemory | None = None
    ) -> "DecisionEngine":
        """Текущий выпуск, а если его нет или он не загружается — режим деградации. Не бросает."""
        t0 = time.perf_counter()
        try:
            rel = registry.active_release(s.registry)
            if rel.models is None or rel.decision_config_version is None:
                engine = cls.rules_only(s, reason="нет выпущенных моделей (CHAMPION)", log=log_decisions,
                                        memory=memory)
            else:
                engine = cls.from_registry(s, memory=memory)
                if not log_decisions:
                    engine.log_dir = None
        except Exception as exc:  # noqa: BLE001 - сервис должен отвечать и без моделей
            log.exception("выпуск не загрузился, режим деградации")
            engine = cls.rules_only(s, reason=f"выпуск не загрузился: {type(exc).__name__}: {exc}", log=log_decisions,
                                    memory=memory)
        engine.status.load_seconds = round(time.perf_counter() - t0, 3)
        if engine.degraded:
            log.warning("решения в режиме деградации (только жёсткие правила): %s", engine.status.degraded_reason)
        else:
            log.info("выпуск загружен: %s @ %s", engine.status.models, engine.status.decision_config_version)
        return engine

    def decide_record(self, request: PaymentRequest) -> DecisionRecord:
        """Решение по запросу. Идемпотентно по payment_id: повтор (в том числе после перезагрузки
        движка или рестарта процесса) возвращает прежнюю запись и не пишет в журнал второй раз.
        В журнал и в память запрос идёт без открытого IBAN (redact_decision_record)."""
        with self.memory.lock, self._lock:
            prev = self.memory.by_payment(request.payment_id)
            if prev is not None:
                log.info("повтор платежа %s: прежнее решение %s", request.payment_id, prev.decision_id)
                return prev
            t0 = time.perf_counter()
            snap = self.store.snapshot(request)
            fraud = scam = None
            if self.runners is None:
                snap = snap.model_copy(update={"degraded": True, "missing": [*snap.missing, "models"]})
            elif not snap.facts.is_own_account:
                fraud = self.runners[ModelName.FRAUD].predict(snap.features)
                scam = self.runners[ModelName.SCAM_TYPE].predict(snap.features)
            record = decision.decide(request, snap, fraud, scam, self.config)
            record.decision.latency_ms = int((time.perf_counter() - t0) * 1000)
            if self.runners is None:
                record.decision.model_version = f"rules-only@{self.config.version}"
                record.models = None
                log.info("решение %s в режиме деградации (%s): %s", record.decision_id,
                         ", ".join(snap.missing), record.decision.decision)
            record = redact_decision_record(record, self.iban_hash_key)
            if self.log_dir is not None:
                append_decision_records(self.log_dir, [record])
            self.store.record_decision(request, record.decision)
            self.memory.remember(record)
            return record

    def decide(self, request: PaymentRequest) -> Decision:
        return self.decide_record(request).decision

    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> Decision:
        """Ответы клиента на вопросы (только повышают решение); запись CHALLENGE_ANSWERED в журнал."""
        with self.memory.lock, self._lock:
            rec = self.memory.get(decision_id)
            if rec is None:
                raise FileNotFoundError(f"решения {decision_id} нет ни в памяти процесса, ни в журнале решений")
            new = redact_decision_record(decision.apply_challenge_answers(rec, answers, self.config), self.iban_hash_key)
            if self.log_dir is not None:
                append_decision_records(self.log_dir, [new])
            self.memory.remember(new)
            return new.decision

    def add_labels(self, rows: Sequence[LabelRow]) -> None:
        with self._lock:
            self.store.add_labels(rows)


# ---------------------------------------------------------------------------
# Мониторинг
# ---------------------------------------------------------------------------


def run_monitor(s: Settings) -> MonitoringSummary:
    root = s.data_root
    records = read_decision_log(paths.decision_log_dir(root)) if paths.decision_log_dir(root).exists() else []
    labels: list[LabelRow] = []
    rel = registry.active_release(s.registry)
    cfg = None
    if rel.models is not None and rel.decision_config_version:
        cfg = read_decision_config(paths.decision_config_path(rel.decision_config_version, root))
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
    dataset_warnings: int = 0
    run: TrainingRun | None = None
    control_cases: list[ControlCaseResult] = Field(default_factory=list)
    approvals: list[ApprovalResult] = Field(default_factory=list)
    promoted: bool = False
    release: ActiveRelease | None = None
    stopped: str | None = None
    """Почему цепочка остановилась до promote (None — дошла до конца)."""
    timings_s: dict[str, float] = Field(default_factory=dict)


def run_bootstrap(
    src_dir: Path,
    s: Settings,
    *,
    actor: str,
    force: bool = False,
    params: TrainingParams | None = None,
) -> BootstrapResult:
    """datasets commit → признаки → обучение 3 → 1 → 2 (out-of-fold mule_score) → пороги из
    бюджетов → контрольные случаи → approve → promote.

    Если у любой модели есть блокирующие провалы (проверки обучения, контрольные случаи),
    без ``force`` ничего не одобряется: результат с ``stopped``. С ``force`` одобрение
    записывается в реестр как принудительное.
    """
    res = BootstrapResult()
    t = res.timings_s
    t_all = time.perf_counter()
    with _timed(t, "commit"):
        report = run_commit(src_dir, s, source=f"bootstrap:{Path(src_dir).name}")
    res.dataset_id = report.dataset_id
    res.dataset_warnings = sum(len(e.warnings) for e in report.entities.values())
    assert report.dataset_id is not None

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
    res.release = registry.active_release(s.registry)
    t["total"] = round(time.perf_counter() - t_all, 3)
    return res


def dump(obj: Any) -> Any:
    """JSON-совместимое представление (для CLI и API)."""
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json", by_alias=True)
    if isinstance(obj, list):
        return [dump(o) for o in obj]
    if isinstance(obj, dict):
        return {k: dump(v) for k, v in obj.items()}
    return obj
