"""Служебные модели: параметры обучения, реестр, запуски обучения, алерты, мониторинг, генератор.

Это не артефакты границ, но их читают сразу несколько слоёв (модуль-владелец, cli, api),
поэтому формат фиксирован здесь.
"""

from __future__ import annotations

from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti.contracts.decision_api import ModelVersions, Reason
from ti.contracts.enums import (
    AccountAction,
    CalibrationMethod,
    DecisionMode,
    ModelName,
    ModelStatus,
    MuleAlertStatus,
    PaymentAction,
    TrainingRunStatus,
)
from ti.contracts.versions import REGISTRY_SCHEMA_VERSION, TRAINING_RUN_SCHEMA_VERSION


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------


class TrainingParams(_M):
    """Параметры обучения одной модели (training.train_*)."""

    iterations: int = 500
    depth: int = 6
    learning_rate: float = 0.05
    seed: int = 42
    calibration: CalibrationMethod = CalibrationMethod.ISOTONIC
    min_rows_for_isotonic: int = 1000
    """Если в valid меньше строк (или < 50 положительных) — Platt вместо isotonic."""
    split_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    """train / valid / test по времени (as_of)."""
    maturation_days: int = 30
    """Платежи моложе labels_cutoff - maturation_days исключаются как UNKNOWN."""
    include_probable_fraud: bool = False
    """PROBABLE_FRAUD как класс 1 модели 1."""
    oof_folds: int = 3
    """Число временных фолдов для out-of-fold mule_score."""
    dominant_feature_share: float = 0.5
    """Порог проверки «подозрительно сильный признак»: доля важности одного признака."""
    calibration_tolerance: float = 0.05
    """Допуск ECE для проверки калибровки."""


class TrainingRun(_M):
    """data/training_runs/<run_id>.json — статус и итоги запуска (GET /v1/training-runs/{id})."""

    schema_version: str = TRAINING_RUN_SCHEMA_VERSION
    run_id: str
    """tr_NNNN"""
    status: TrainingRunStatus
    dataset_id: str
    created_at: AwareDatetime
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    feature_tables: dict[str, str] = Field(default_factory=dict)
    """payments | accounts | accounts_scored | payments_with_mule → feature_table_id."""
    models: dict[ModelName, str] = Field(default_factory=dict)
    decision_config_version: str | None = None
    control_cases_passed: bool | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    """Понятные предупреждения запуска: мало данных, провалы проверок и контрольных случаев,
    заметки обучения каждой модели (``<version>: ...``)."""
    timings_s: dict[str, float] = Field(default_factory=dict)
    """Шаг → длительность в секундах (features, mule, mule_oof, fraud, scam_type, thresholds, control_cases)."""


# ---------------------------------------------------------------------------
# Реестр моделей
# ---------------------------------------------------------------------------


class RegistryEvent(_M):
    at: AwareDatetime
    action: str
    """register | approve | promote | retire | rollback | attach_config"""
    version: str
    actor: str
    detail: str = ""


class ModelEntry(_M):
    name: ModelName
    version: str
    status: ModelStatus
    package_dir: str
    """Путь к пакету относительно TI_DATA_DIR."""
    training_run_id: str | None = None
    feature_set_version: str
    decision_config_version: str | None = None
    """Черновик порогов, который выпускается вместе с моделью."""
    registered_at: AwareDatetime
    metrics: dict[str, float] = Field(default_factory=dict)
    forced_approval: list[str] = Field(default_factory=list)
    """Блокирующие провалы (проверки, контрольные случаи), с которыми версию одобрили явным
    force; пусто — одобрена штатно. Само действие — в history (action=approve, detail FORCED)."""


class ActiveRelease(_M):
    """Что сейчас принимает решения: CHAMPION каждой модели и конфигурация решений."""

    models: ModelVersions | None
    """None, пока нет CHAMPION у всех трёх моделей."""
    decision_config_version: str | None


class RegistryState(_M):
    """data/registry/registry.json. Пишет только модуль registry."""

    schema_version: str = REGISTRY_SCHEMA_VERSION
    entries: list[ModelEntry] = Field(default_factory=list)
    active_decision_config: str | None = None
    history: list[RegistryEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Дропы
# ---------------------------------------------------------------------------


class MuleAlert(_M):
    """Кейс по счёту для аналитика (data-spec.md, MuleAlert). data/mule/alerts.jsonl."""

    alert_id: str
    account_id: str
    created_at: AwareDatetime
    mule_score: float
    reasons: list[Reason] = Field(default_factory=list)
    linked_victims: list[str] = Field(default_factory=list)
    """payment_id входящих платежей от вероятных жертв."""
    recommended_action: AccountAction
    status: MuleAlertStatus = MuleAlertStatus.OPEN
    analyst_decision: AccountAction | None = None
    model_version: str


# ---------------------------------------------------------------------------
# Мониторинг
# ---------------------------------------------------------------------------


class SegmentMonitoring(_M):
    segment: str
    decisions: int
    challenge_or_above_share: float
    cooling_off_or_above_share: float
    budget_challenge_or_above: float | None = None
    budget_cooling_off_or_above: float | None = None
    shadow_decisions: int = 0
    """Решения в режиме SHADOW (платёж прошёл); в decisions и долях выше не входят."""
    shadow_challenge_or_above_share: float = 0.0
    shadow_cooling_off_or_above_share: float = 0.0


class MonitoringSummary(_M):
    """GET /v1/monitoring и `ti monitor`: одна сводка по журналу решений и меткам."""

    generated_at: AwareDatetime
    decisions_total: int
    period_from: AwareDatetime | None = None
    period_to: AwareDatetime | None = None
    by_action: dict[PaymentAction, int] = Field(default_factory=dict)
    by_mode: dict[DecisionMode, int] = Field(default_factory=dict)
    by_segment: list[SegmentMonitoring] = Field(default_factory=list)
    holdout_count: int = 0
    degraded_count: int = 0
    override_counts: dict[str, int] = Field(default_factory=dict)
    risk_score_histogram: list[int] = Field(default_factory=list)
    """10 корзин по 0.1."""
    latency_p50_ms: float | None = None
    latency_p99_ms: float | None = None
    labeled_decisions: int = 0
    fraud_labeled: int = 0
    fraud_protected: int = 0
    """FRAUD с решением COOLING_OFF и выше."""
    honest_intervened: int = 0
    """HONEST с решением CHALLENGE и выше."""
    shadow_labeled_decisions: int = 0
    """labeled_decisions, fraud_labeled, fraud_protected, honest_intervened и доли сегментов
    считаются только по LIVE; то же для SHADOW (платёж не остановлен) — в полях shadow_*."""
    shadow_fraud_labeled: int = 0
    shadow_fraud_protected: int = 0
    shadow_honest_intervened: int = 0
    calibration: list[dict[str, float]] = Field(default_factory=list)
    model_versions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Генератор
# ---------------------------------------------------------------------------


class GenerationSummary(_M):
    out_dir: str
    seed: int
    customers: int
    rows: dict[str, int]
    """entity → число строк."""
    period_from: AwareDatetime
    period_to: AwareDatetime
    personas: dict[str, str]
    """maria | andreas | mule_student → customer_id."""
    control_cases_file: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Демо-персонажи: идентификаторы общие для generator, fixtures и контрольных случаев
# ---------------------------------------------------------------------------


class DemoPersona(_M):
    key: str
    customer_id: str
    account_id: str
    display_name: str


DEMO_PERSONAS: dict[str, DemoPersona] = {
    p.key: p
    for p in (
        DemoPersona(key="maria", customer_id="cust_maria", account_id="acc_maria_cur", display_name="Мария, 78"),
        DemoPersona(key="andreas", customer_id="cust_andreas", account_id="acc_andreas_biz", display_name="Андреас, 41"),
        DemoPersona(
            key="mule_student", customer_id="cust_student_mule", account_id="acc_student_mule", display_name="Студент, 20"
        ),
    )
}
# Сберегательный счёт Марии (сбережения €50–60 тыс.).
MARIA_SAVINGS_ACCOUNT_ID = "acc_maria_sav"
