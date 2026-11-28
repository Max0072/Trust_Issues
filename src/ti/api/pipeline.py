"""Слой сборки: связывает модули в цепочки BUILD.md. Общий для ti.cli и ti.api.

Только здесь (и в ti.cli / ti.api) разрешено импортировать несколько модулей сразу.
Модули получают пути к артефактам и загруженные объекты аргументами.
"""

from __future__ import annotations

import io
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
from ti.contracts import (
    CONTROL_CASES_FILE,
    ActiveRelease,
    ChallengeAnswer,
    ControlCaseResult,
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
    ValidationReport,
    arrow_schema,
    check_config_models,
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
from ti.storage import Storage

log = logging.getLogger("ti")

RULES_ONLY_CONFIG_VERSION = "dc-0000"
"""Встроенная конфигурация режима деградации (decision.default_config, на диск не пишется)."""
NO_MODEL = "none"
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
    key = (str(Path(s.data_root).absolute()), s.database_url)
    with _STORAGES_LOCK:
        st = _STORAGES.get(key)
        if st is None:
            st = _STORAGES[key] = storage_pkg.open_storage(s.data_root, s.database_url)
            log.info("хранилище: %s", st.kind)
        return st


def close_storage(s: Settings) -> None:
    key = (str(Path(s.data_root).absolute()), s.database_url)
    with _STORAGES_LOCK:
        st = _STORAGES.pop(key, None)
    if st is not None:
        st.close()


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
        m = datasets.current_dataset(root, labels_store_dir=paths.labels_dir(s.data_root),
                                     events_store_dir=paths.events_dir(s.data_root), iban_hash_key=s.iban_hash_key)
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
    entry = registry.champion(_reg(s), name)
    return paths.model_package_dir(entry.version, s.data_root) if entry is not None else None


def new_training_run(dataset_id: str, s: Settings) -> TrainingRun:
    """Выдать run_id и записать запуск со статусом QUEUED (для фонового обучения)."""
    if not (paths.dataset_dir(dataset_id, s.data_root) / "manifest.json").exists():
        raise FileNotFoundError(f"версии датасета {dataset_id} нет")
    runs = storage(s).training_runs
    with _ID_LOCK:
        run_id = runs.next_id()
        run = TrainingRun(run_id=run_id, status=TrainingRunStatus.QUEUED, dataset_id=dataset_id, created_at=_now())
        runs.save(run)
    return run


def read_training_run(run_id: str, s: Settings) -> TrainingRun:
    return storage(s).training_runs.get(run_id)  # нет → NotFound (FileNotFoundError)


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
    save_run = storage(s).training_runs.save
    save_run(run)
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
        save_run(run)

        # Модель 3
        mule_v = registry.next_model_version(_reg(s), paths.models_root(root), ModelName.MULE)
        with _timed(t, "mule"):
            training.train_mule(
                paths.feature_table_dir(acct.feature_table_id, root),
                paths.model_package_dir(mule_v, root),
                version=mule_v,
                training_run_id=run.run_id,
                params=params,
                champion_package_dir=_champion_dir(s, ModelName.MULE),
            )
        registry.register(_reg(s), paths.model_package_dir(mule_v, root), data_root=root)
        run.models[ModelName.MULE] = mule_v
        save_run(run)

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
            v = registry.next_model_version(_reg(s), paths.models_root(root), name)
            with _timed(t, name.value):
                fn(
                    pay_dir,
                    paths.model_package_dir(v, root),
                    version=v,
                    training_run_id=run.run_id,
                    params=params,
                    champion_package_dir=_champion_dir(s, name),
                )
            registry.register(_reg(s), paths.model_package_dir(v, root), data_root=root)
            run.models[name] = v
            save_run(run)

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
        save_run(run)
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
    registry.get_entry(_reg(s), version)  # нет версии → RegistryError раньше чтения файлов
    report = read_training_report(paths.model_package_dir(version, s.data_root))
    entry = registry.approve(_reg(s), version, report, actor=actor, force=force, reason=reason)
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


def run_put_decision_config(cfg: DecisionConfig, s: Settings, *, actor: str) -> DecisionConfig:
    """PUT /v1/decision-config: новая версия конфигурации для текущих CHAMPION, сразу активна.

    Версию выдаёт сервис (следующий dc-NNNN), based_on = прежняя активная. Модели
    конфигурации должны совпасть с CHAMPION (иначе ContractMismatch).
    """
    rel = registry.active_release(_reg(s))
    if rel.models is None:
        raise registry.RegistryError("нет CHAMPION всех трёх моделей: конфигурацию не к чему привязать")
    check_config_models(cfg, rel.models)
    configs = storage(s).decision_configs
    with _ID_LOCK:
        version = configs.next_version()
        new = cfg.model_copy(
            update={"version": version, "created_at": _now(), "based_on": rel.decision_config_version or cfg.based_on}
        )
        configs.add(new)
    registry.set_active_decision_config(_reg(s), version, actor=actor)
    return new


def run_simulate(config: DecisionConfig | None, s: Settings) -> ThresholdFitReport:
    """POST /v1/decision-config/simulate: конфигурация (по умолчанию активная) на истории модели fraud."""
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
    """Метки актуального датасета (или ``dataset_id``) и хранилища POST /v1/labels (дубли не мешают:
    действующую метку выбирает потребитель по known_at)."""
    out: list[LabelRow] = []
    ds = dataset_id or current_dataset_id(s)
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
    """Записи watchlist (POST /v1/watchlist) → факт ``payee_on_watchlist`` для правила watchlist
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


class EngineStatus(BaseModel):
    """Что сейчас принимает решения (для /healthz и журнала процесса)."""

    mode: Literal["full", "degraded"]
    degraded_reason: str | None = None
    models: ModelVersions | None = None
    decision_config_version: str | None = None
    dataset_id: str | None = None
    loaded_at: datetime
    load_seconds: float | None = None
    mule_scores_as_of: datetime | None = None
    """Момент сетки (полночь UTC), на который загружены оценки модели 3."""


class DecisionMemory:
    """Решения процесса по decision_id и payment_id. Одна на Service: переживает перезагрузку
    движка (promote, rollback, PUT конфигурации). Чего нет в памяти, ищется в журнале решений
    (``journal``, DecisionLogStore), так что ответы на вопросы и повтор /v1/decision работают и
    после рестарта процесса. В памяти — последние ``limit`` записей.
    """

    def __init__(self, journal: DecisionLogStore | None, *, limit: int = 10_000) -> None:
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


class DecisionEngine:
    """Онлайн-признаки → predict → слой решений → журнал. Один на процесс; вызовы сериализуются.

    Без ``runners`` — режим деградации: модели не вызываются, действуют только жёсткие
    правила (свой счёт, watchlist, существенность); Decision.degraded=True и в журнале.
    """

    RECENT_LIMIT = 10_000
    MULE_RETRY_SECONDS = 600
    """Пересчёт оценок модели 3 не удался — повторная попытка для той же полуночи не раньше чем через столько."""

    def __init__(
        self,
        store: OnlineStore,
        runners: dict[ModelName, ModelRunner] | None,
        config: DecisionConfig,
        journal: DecisionLogStore | None,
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
        self.journal = journal
        """Журнал решений; None — решения не пишутся (контрольные случаи)."""
        self.status = EngineStatus(
            mode="full" if runners is not None else "degraded",
            degraded_reason=None if runners is not None else (degraded_reason or "нет выпущенных моделей"),
            models=config.models if runners is not None else None,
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
        if as_of is None:  # живой движок: оценки пересчитываются при смене суток
            engine._mule_source = (ds_dir, runners[ModelName.MULE])
        return engine

    @classmethod
    def from_registry(cls, s: Settings, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Текущий выпуск: CHAMPION всех трёх моделей + активная конфигурация + актуальный датасет
        (если он не собирается или хеширован другим ключом — датасет модели fraud)."""
        return cls.from_release(s, registry.active_release(_reg(s)), memory=memory)

    @classmethod
    def from_release(cls, s: Settings, rel: ActiveRelease, *, memory: DecisionMemory | None = None) -> "DecisionEngine":
        """Движок выпуска ``rel`` в полном режиме (не читает реестр: так promote проверяет выпуск
        до записи). Не собирается → исключение."""
        if rel.models is None or rel.decision_config_version is None:
            raise RuntimeError("нет выпущенной модели: выполните `ti bootstrap <каталог>` или approve/promote")
        root = s.data_root
        cfg = storage(s).decision_configs.get(rel.decision_config_version)
        check_config_models(cfg, rel.models)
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
            store, None, cfg, storage(s).decisions if log else None,
            dataset_id=dataset_id, degraded_reason=reason, memory=memory, iban_hash_key=s.iban_hash_key,
        )

    @classmethod
    def load(
        cls, s: Settings, *, log_decisions: bool = True, memory: DecisionMemory | None = None
    ) -> "DecisionEngine":
        """Текущий выпуск, а если его нет или он не загружается — режим деградации. Не бросает."""
        t0 = time.perf_counter()
        try:
            rel = registry.active_release(_reg(s))
            if rel.models is None or rel.decision_config_version is None:
                engine = cls.rules_only(s, reason="нет выпущенных моделей (CHAMPION)", log=log_decisions,
                                        memory=memory)
            else:
                engine = cls.from_registry(s, memory=memory)
                if not log_decisions:  # без журнала — и без алертов по дропам
                    engine.journal = None
                    engine._on_scored = None
        except Exception as exc:  # noqa: BLE001 - сервис должен отвечать и без моделей
            log.exception("выпуск не загрузился, режим деградации")
            engine = cls.rules_only(s, reason=f"выпуск не загрузился: {type(exc).__name__}: {exc}", log=log_decisions,
                                    memory=memory)
        engine.status.load_seconds = round(time.perf_counter() - t0, 3)
        mode = current_service_mode(s).mode  # CLI: режим на момент запуска; Service подставляет свой
        engine.service_mode = lambda: mode
        engine.watchlist = watchlist_pkg.WatchlistCache(storage(s).watchlist).index  # Service подставляет общий
        if engine.degraded:
            log.warning("решения в режиме деградации (только жёсткие правила): %s", engine.status.degraded_reason)
        else:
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
        В журнал и в память запрос идёт без открытого IBAN (redact_decision_record)."""
        self._maybe_refresh_mule()
        with self.memory.lock, self._lock:
            prev = self.memory.by_payment(request.payment_id)
            if prev is not None:
                log.info("повтор платежа %s: прежнее решение %s", request.payment_id, prev.decision_id)
                return prev
            t0 = time.perf_counter()
            snap = self.store.snapshot(request)
            snap = self._with_watchlist(snap, request)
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
            final = record.decision.mode
            if self.service_mode is not None and self.service_mode() == DecisionMode.SHADOW:
                final = DecisionMode.SHADOW  # SHADOW, если он в режиме сервиса, конфигурации или запросе
            record.decision = with_mode(record.decision, final)
            record = redact_decision_record(record, self.iban_hash_key)
            if self.journal is not None:
                self.journal.append([record])
            self.store.record_decision(request, record.decision)
            self.memory.remember(record)
            return record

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
        """Исход поручения, по которому движок принимал решение (POST /v1/payments/{id}/outcome).

        Строка поручения с исходом (и его сессия) дописывается в хранилище событий — так её видит
        актуальный датасет и офлайн-расчёт признаков. known_at строки — когда платёж вошёл в историю
        онлайн: для ALLOW / WARN — requested_at (вошёл сразу), для остановленных — ``occurred_at``.
        Затем онлайн-хранилище: EXECUTED → confirm_execution(known_at); CANCELLED / REJECTED →
        cancel_payment (офлайн такие исходы исключены, EXCLUDED_OUTCOMES). Повтор того же исхода
        ничего не пишет; другой исход для того же платежа → OutcomeConflict.
        """
        stored_outcome = OUTCOME_TO_PAYMENT[outcome]
        with self.memory.lock, self._lock:
            rec = self.memory.by_payment(payment_id)
            if rec is None:
                raise FileNotFoundError(f"решения по платежу {payment_id} нет ни в памяти процесса, ни в журнале")
            request = redact_payment_request(rec.request, self.iban_hash_key)
            requested_at = to_aware(request.requested_at)
            occurred_at = to_aware(occurred_at)
            if occurred_at < requested_at:
                raise ValueError(f"occurred_at {occurred_at.isoformat()} раньше requested_at {requested_at.isoformat()}")
            action = PaymentAction(rec.decision.decision)
            stopped = action not in features.RECORD_IMMEDIATELY
            prev = outcomes.get(payment_id)
            if prev is not None:
                if prev != stored_outcome.value:
                    raise OutcomeConflict(f"для платежа {payment_id} уже записан исход {prev}")
                return OutcomeResult(payment_id=payment_id, decision_id=rec.decision_id, decision=action,
                                     outcome=outcome, occurred_at=occurred_at, history="unchanged", repeated=True)
            known_at = occurred_at if stopped else requested_at
            facts_eur = rec.facts.amount_eur if rec.facts is not None else None
            write_outcome_events(events_dir, request, stored_outcome, known_at=known_at,
                                 amount_eur=facts_eur, iban_hash_key=self.iban_hash_key)
            outcomes.remember(payment_id, stored_outcome.value)
            if outcome == "EXECUTED":
                added = self.store.confirm_execution(payment_id, executed_at=known_at, request=request)
                history = "added" if added else "unchanged"
            else:  # остановленный платёж в истории не был — снимается только ожидание
                removed = self.store.cancel_payment(payment_id)
                history = "removed" if removed and not stopped else "unchanged"
            log.info("исход %s платежа %s (решение %s): история %s", outcome, payment_id, action.value, history)
            return OutcomeResult(payment_id=payment_id, decision_id=rec.decision_id, decision=action, outcome=outcome,
                                 occurred_at=occurred_at, history=history, repeated=False)


# ---------------------------------------------------------------------------
# Исход поручения (POST /v1/payments/{payment_id}/outcome)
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
        "bank_fraud_score": req.bank_fraud_score, "outcome": outcome.value, "transaction_id": None,
        "event_time": t, "known_at": max(to_aware(known_at), t),
    }
    for entity, row in (("sessions", session_row), ("payments", payment_row)):
        schema = arrow_schema(entity, stored=True)
        table = pa.Table.from_pylist([{f.name: row.get(f.name) for f in schema}], schema=schema)
        datasets.append_events(events_dir, entity, _parquet_bytes(table), iban_hash_key=iban_hash_key,
                               fmt="parquet", now=max(_now(), to_aware(known_at)))


# ---------------------------------------------------------------------------
# Режим сервиса SHADOW / LIVE (GET/PUT /v1/mode)
# ---------------------------------------------------------------------------


class ModeConflict(Exception):
    """Перейти в LIVE нельзя (HTTP 409): нет выпущенных моделей или движок в режиме деградации."""


def _initial_mode(s: Settings) -> ServiceModeState:
    """Режима в хранилище ещё нет. Новая установка (нет CHAMPION) — SHADOW. Установка, где выпуск
    уже действовал до появления режима сервиса, сохраняет прежнее поведение — LIVE."""
    rel = registry.active_release(_reg(s))
    if rel.models is not None:
        return ServiceModeState(mode=DecisionMode.LIVE, changed_at=_now(), changed_by="system",
                                reason="существующая установка с выпуском: прежнее поведение (LIVE)")
    return ServiceModeState(mode=DecisionMode.SHADOW, changed_at=_now(), changed_by="system",
                            reason="новая установка")


def current_service_mode(s: Settings, *, persist: bool = False) -> ServiceModeState:
    """Режим из хранилища состояния; нет — начальный (:func:`_initial_mode`), с ``persist`` он записывается."""
    st = storage(s).state
    raw = st.get(SERVICE_MODE_KEY)
    if raw is not None:
        return ServiceModeState.model_validate(raw)
    mode = _initial_mode(s)
    if persist:
        st.set(SERVICE_MODE_KEY, mode.model_dump(mode="json"))
        log.info("режим сервиса: %s (%s)", mode.mode.value, mode.reason)
    return mode


def live_blockers(s: Settings, engine: "DecisionEngine | None") -> list[str]:
    """Почему нельзя в LIVE (пусто — можно)."""
    out: list[str] = []
    if registry.active_release(_reg(s)).models is None:
        out.append("нет выпущенных моделей (CHAMPION): выполните approve/promote или `ti bootstrap`")
    if engine is not None and engine.degraded:
        out.append(f"движок решений в режиме деградации: {engine.status.degraded_reason}")
    return out


def set_service_mode(
    s: Settings, mode: DecisionMode, *, actor: str, reason: str = "", engine: "DecisionEngine | None" = None
) -> ServiceModeState:
    """Записать режим сервиса. LIVE при :func:`live_blockers` → ModeConflict, режим не меняется."""
    if mode == DecisionMode.LIVE:
        blockers = live_blockers(s, engine)
        if blockers:
            raise ModeConflict("; ".join(blockers))
    new = ServiceModeState(mode=mode, changed_at=_now(), changed_by=actor[:100], reason=reason[:500])
    storage(s).state.set(SERVICE_MODE_KEY, new.model_dump(mode="json"))
    # аудит смены режима — через AuditStore, когда появится модуль ti.audit (шаг 1)
    log.info("режим сервиса → %s (%s)%s", mode.value, new.changed_by, f": {new.reason}" if new.reason else "")
    return new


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
    res.release = registry.active_release(_reg(s))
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
