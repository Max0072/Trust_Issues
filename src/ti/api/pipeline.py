"""Слой сборки: связывает модули в цепочки BUILD.md. Общий для ti.cli и ti.api.

Только здесь (и в ti.cli / ti.api) разрешено импортировать несколько модулей сразу.
Модули получают пути к артефактам и загруженные объекты аргументами.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ti import datasets, decision, features, mule, models, monitoring, registry, training
from ti.contracts import (
    CONTROL_CASES_FILE,
    ActiveRelease,
    ControlCaseResult,
    Decision,
    DecisionConfig,
    DecisionRecord,
    GenerationSummary,
    ModelName,
    ModelRunner,
    ModelVersions,
    MonitoringSummary,
    OnlineStore,
    PaymentRequest,
    SubjectType,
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
    read_labels,
    read_model_manifest,
    read_training_report,
    write_decision_config,
    write_json,
    write_training_report,
)
from ti.contracts.versions import ContractMismatch
from ti.sources import generator


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Settings:
    """Настройки процесса. Секреты берутся только из окружения и не логируются."""

    data_root: Path
    iban_hash_key: bytes

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.environ.get(paths.IBAN_KEY_ENV, "")
        return cls(data_root=paths.data_dir(), iban_hash_key=key.encode())

    @property
    def registry(self) -> Path:
        return paths.registry_path(self.data_root)


# ---------------------------------------------------------------------------
# generate → datasets commit → features build
# ---------------------------------------------------------------------------


def run_generate(out_dir: Path, *, customers: int, seed: int) -> GenerationSummary:
    return generator.generate(out_dir, customers=customers, seed=seed)


def run_commit(src_dir: Path, s: Settings, *, source: str | None = None) -> ValidationReport:
    return datasets.commit_directory(
        src_dir,
        paths.uploads_root(s.data_root),
        paths.datasets_root(s.data_root),
        iban_hash_key=s.iban_hash_key,
        labels_store_dir=paths.labels_dir(s.data_root),
        source=source,
    )


def run_features(dataset_id: str, subject: SubjectType, s: Settings):
    return features.build_feature_table(
        paths.dataset_dir(dataset_id, s.data_root), subject, paths.feature_tables_root(s.data_root)
    )


# ---------------------------------------------------------------------------
# train: 3 → 1 → 2, пороги, контрольные случаи
# ---------------------------------------------------------------------------


def _champion_dir(s: Settings, name: ModelName) -> Path | None:
    rel = registry.active_release(s.registry)
    if rel.models is None:
        return None
    return paths.model_package_dir(getattr(rel.models, name.value), s.data_root)


def run_training(
    dataset_id: str,
    s: Settings,
    *,
    params: TrainingParams | None = None,
    run_id: str | None = None,
) -> TrainingRun:
    """Полный запуск обучения. Пишет TrainingRun в data/training_runs/<run_id>.json по ходу."""
    params = params or TrainingParams()
    root = s.data_root
    run_id = run_id or paths.next_id(paths.data_dir(root) / "training_runs", "tr_", ".json")
    run = TrainingRun(
        run_id=run_id, status=TrainingRunStatus.RUNNING, dataset_id=dataset_id, created_at=_now(), started_at=_now()
    )
    run_path = paths.training_run_path(run_id, root)
    write_json(run_path, run)
    try:
        ds_dir = paths.dataset_dir(dataset_id, root)
        ft_root = paths.feature_tables_root(root)

        acct = features.build_feature_table(ds_dir, SubjectType.ACCOUNT, ft_root)
        pay = features.build_feature_table(ds_dir, SubjectType.PAYMENT, ft_root)
        run.feature_tables.update(accounts=acct.feature_table_id, payments=pay.feature_table_id)

        # Модель 3
        mule_v = registry.next_model_version(s.registry, paths.models_root(root), ModelName.MULE)
        training.train_mule(
            paths.feature_table_dir(acct.feature_table_id, root),
            paths.model_package_dir(mule_v, root),
            version=mule_v,
            training_run_id=run_id,
            params=params,
            champion_package_dir=_champion_dir(s, ModelName.MULE),
        )
        registry.register(s.registry, paths.model_package_dir(mule_v, root), data_root=root)

        # mule_score без утечки → таблица платежей
        oof = training.mule_oof_scores(paths.feature_table_dir(acct.feature_table_id, root), ft_root, params=params)
        pay_mule = features.attach_mule_scores(
            paths.feature_table_dir(pay.feature_table_id, root), paths.feature_table_dir(oof.feature_table_id, root), ft_root
        )
        run.feature_tables.update(accounts_scored=oof.feature_table_id, payments_with_mule=pay_mule.feature_table_id)
        pay_dir = paths.feature_table_dir(pay_mule.feature_table_id, root)

        # Модель 1, затем 2
        versions: dict[ModelName, str] = {ModelName.MULE: mule_v}
        for name, fn in ((ModelName.FRAUD, training.train_fraud), (ModelName.SCAM_TYPE, training.train_scam_type)):
            v = registry.next_model_version(s.registry, paths.models_root(root), name)
            fn(
                pay_dir,
                paths.model_package_dir(v, root),
                version=v,
                training_run_id=run_id,
                params=params,
                champion_package_dir=_champion_dir(s, name),
            )
            registry.register(s.registry, paths.model_package_dir(v, root), data_root=root)
            versions[name] = v
        run.models = versions
        write_json(run_path, run)

        mv = ModelVersions(fraud=versions[ModelName.FRAUD], scam_type=versions[ModelName.SCAM_TYPE], mule=mule_v)
        cfg = run_fit_thresholds(mv.fraud, s, models=mv)
        run.decision_config_version = cfg.version

        results = run_control_cases(dataset_id, mv, cfg, s)
        for v in mv.as_dict().values():
            pkg = paths.model_package_dir(v, root)
            rep = read_training_report(pkg)
            rep.control_cases = results
            rep.decision_config_version = cfg.version
            write_training_report(pkg, rep)
        run.control_cases_passed = all(r.passed for r in results) if results else None
        run.status = TrainingRunStatus.SUCCEEDED
    except Exception as exc:  # noqa: BLE001 - запуск фиксирует любую ошибку в статусе
        run.status = TrainingRunStatus.FAILED
        run.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        run.finished_at = _now()
        write_json(run_path, run)
    return run


def run_fit_thresholds(fraud_version: str, s: Settings, *, models: ModelVersions | None = None) -> DecisionConfig:
    """`ti thresholds fit --model <version>`: черновик порогов под модель, привязка в реестре."""
    root = s.data_root
    if models is None:
        entry = registry.get_entry(s.registry, fraud_version)
        if entry.training_run_id is None:
            raise ContractMismatch(f"{fraud_version}: нет training_run_id, не найти версии моделей запуска")
        models = registry.release_versions(s.registry, entry.training_run_id)
    pkg = paths.model_package_dir(models.fraud, root)
    runner = models_load(pkg)
    table_dir = paths.feature_table_dir(read_model_manifest(pkg).feature_table_id, root)
    scores = models_score(runner, table_dir)

    cfg_root = paths.decision_configs_root(root)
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


def models_score(runner: ModelRunner, table_dir: Path):
    return models.score_feature_table(runner, table_dir)


# ---------------------------------------------------------------------------
# Путь решения
# ---------------------------------------------------------------------------


def _load_mule_scores(store: OnlineStore, dataset_dir: Path, mule_runner: ModelRunner, as_of: datetime | None) -> None:
    """Снимок признаков счетов на as_of → модель 3 → mule_score в онлайн-хранилище."""
    with tempfile.TemporaryDirectory() as tmp:
        snap = features.build_feature_table(
            dataset_dir, SubjectType.ACCOUNT, Path(tmp), as_of=as_of or _now(), with_labels=False
        )
        scored = mule.score_accounts(Path(tmp) / snap.feature_table_id, mule_runner, Path(tmp))
        store.load_mule_scores(mule.latest_scores(Path(tmp) / scored.feature_table_id))


class DecisionEngine:
    """Онлайн-признаки → predict → слой решений → журнал. Один на процесс; вызовы сериализуются."""

    def __init__(
        self,
        store: OnlineStore,
        runners: dict[ModelName, ModelRunner],
        config: DecisionConfig,
        log_dir: Path | None,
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
        self.log_dir = log_dir
        self._lock = threading.Lock()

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
    ) -> "DecisionEngine":
        root = s.data_root
        ds_dir = paths.dataset_dir(dataset_id, root)
        if read_dataset_manifest(ds_dir).iban_key_fingerprint != iban_key_fingerprint(s.iban_hash_key):
            raise ContractMismatch(f"{dataset_id}: IBAN захеширован другим ключом ({paths.IBAN_KEY_ENV})")
        runners = {ModelName(n): models_load(paths.model_package_dir(v, root)) for n, v in models_versions.as_dict().items()}
        store = features.build_online_store(ds_dir, iban_hash_key=s.iban_hash_key, as_of=as_of)
        _load_mule_scores(store, ds_dir, runners[ModelName.MULE], as_of)
        return cls(store, runners, config, paths.decision_log_dir(root) if log else None)

    @classmethod
    def from_registry(cls, s: Settings) -> "DecisionEngine":
        """Текущий выпуск: CHAMPION всех трёх моделей + активная конфигурация + датасет модели fraud."""
        rel: ActiveRelease = registry.active_release(s.registry)
        if rel.models is None or rel.decision_config_version is None:
            raise RuntimeError("нет выпущенной модели: выполните `ti demo bootstrap` или approve/promote")
        root = s.data_root
        cfg = read_decision_config(paths.decision_config_path(rel.decision_config_version, root), rel.models)
        dataset_id = read_model_manifest(paths.model_package_dir(rel.models.fraud, root)).dataset_id
        return cls.build(s, models_versions=rel.models, config=cfg, dataset_id=dataset_id)

    def decide_record(self, request: PaymentRequest) -> DecisionRecord:
        with self._lock:
            t0 = time.perf_counter()
            snap = self.store.snapshot(request)
            fraud = scam = None
            if not snap.facts.is_own_account:
                fraud = self.runners[ModelName.FRAUD].predict(snap.features)
                scam = self.runners[ModelName.SCAM_TYPE].predict(snap.features)
            record = decision.decide(request, snap, fraud, scam, self.config)
            record.decision.latency_ms = int((time.perf_counter() - t0) * 1000)
            if self.log_dir is not None:
                append_decision_records(self.log_dir, [record])
            self.store.record_decision(request, record.decision)
            return record

    def decide(self, request: PaymentRequest) -> Decision:
        return self.decide_record(request).decision


def run_control_cases(dataset_id: str, mv: ModelVersions, cfg: DecisionConfig, s: Settings) -> list[ControlCaseResult]:
    """Контрольные случаи датасета на моделях ``mv`` с конфигурацией ``cfg`` (журнал не пишется)."""
    ds_dir = paths.dataset_dir(dataset_id, s.data_root)
    if not (ds_dir / CONTROL_CASES_FILE).exists():
        return []
    cases = read_control_cases(ds_dir / CONTROL_CASES_FILE)
    engine = DecisionEngine.build(s, models_versions=mv, config=cfg, dataset_id=dataset_id, as_of=cases.as_of, log=False)
    results: list[ControlCaseResult] = []
    for case in cases.cases:
        results.append(decision.check_control_case(case, engine.decide_record(case.request)))
    return results


# ---------------------------------------------------------------------------
# Реестр
# ---------------------------------------------------------------------------


def run_approve(version: str, s: Settings, *, actor: str):
    report = read_training_report(paths.model_package_dir(version, s.data_root))
    return registry.approve(s.registry, version, report, actor=actor)


def run_promote(version: str, s: Settings, *, actor: str):
    return registry.promote(s.registry, version, actor=actor)


def run_rollback(name: ModelName, s: Settings, *, actor: str):
    return registry.rollback(s.registry, name, actor=actor)


# ---------------------------------------------------------------------------
# Мониторинг и демо
# ---------------------------------------------------------------------------


def run_monitor(s: Settings) -> MonitoringSummary:
    root = s.data_root
    records = read_decision_log(paths.decision_log_dir(root)) if paths.decision_log_dir(root).exists() else []
    labels = []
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


def demo_bootstrap(s: Settings, *, customers: int = 2000, seed: int = 42, actor: str = "demo") -> TrainingRun:
    """generate → commit → train (с порогами и контрольными случаями) → approve → promote."""
    out = paths.generated_root(s.data_root) / f"seed-{seed}-n{customers}"
    run_generate(out, customers=customers, seed=seed)
    report = run_commit(out, s, source="generator")
    assert report.dataset_id is not None
    run = run_training(report.dataset_id, s)
    for name in (ModelName.MULE, ModelName.FRAUD, ModelName.SCAM_TYPE):
        v = run.models[name]
        run_approve(v, s, actor=actor)
        run_promote(v, s, actor=actor)
    return run
