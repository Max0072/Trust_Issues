"""Служебные модели: параметры обучения, реестр, запуски обучения, алерты, мониторинг, генератор.

Это не артефакты границ, но их читают сразу несколько слоёв (модуль-владелец, cli, api),
поэтому формат фиксирован здесь.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti.contracts.artifacts import ValidationReport
from ti.contracts.decision_api import ModelVersions, Reason
from ti.contracts.enums import (
    TRAINING_STEPS,
    AccountAction,
    DatasetCommitStatus,
    DatasetPurpose,
    DecisionMode,
    ModelName,
    ModelStatus,
    MuleAlertStatus,
    PaymentAction,
    TrainingRunStatus,
    TrainingStep,
)
from ti.contracts.versions import (
    DATASET_COMMIT_SCHEMA_VERSION,
    REGISTRY_SCHEMA_VERSION,
    TRAINING_RUN_SCHEMA_VERSION,
)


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
    split_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    """train / valid / test по времени (as_of)."""
    maturation_days: int = 30
    """Платежи моложе labels_cutoff - maturation_days исключаются как UNKNOWN."""
    include_probable_fraud: bool = False
    """PROBABLE_FRAUD как класс 1 модели 1."""
    holdout_weight_cap: float = Field(20.0, ge=0)
    """Model 1 only, and only when the payment table carries ``holdout`` (data harvested by
    ``ti datasets export-serving``): a holdout row gets sample weight min(1 / holdout_share, cap), every
    other row 1. 0 turns weighting off. Without the column training is unchanged."""
    oof_folds: int = 3
    """Число временных фолдов для out-of-fold mule_score."""
    dominant_feature_share: float = 0.5
    """Порог проверки «подозрительно сильный признак»: доля важности одного признака."""


class TrainingStepTiming(_M):
    """Пройденный шаг запуска."""

    step: TrainingStep
    started_at: AwareDatetime
    finished_at: AwareDatetime
    duration_s: float


class ModelFitProgress(_M):
    """Итерации CatBoost текущего обучения модели: «iteration из iterations»."""

    phase: str
    """fit — основное обучение; oof k/n — модель фолда оценки счетов; without:<признак> — повтор без
    подозрительного признака (проверка утечки)."""
    iteration: int
    iterations: int
    """Верхняя граница итераций; early stopping может закончить раньше."""
    started_at: AwareDatetime


class TrainingProgress(_M):
    """Ход запуска: текущий шаг, пройденные шаги, итерации CatBoost и оценка оставшегося времени."""

    step: TrainingStep | None = None
    """Текущий шаг; None — запуск ещё не начался или уже закончился."""
    step_number: int | None = None
    """Номер текущего шага, с 1."""
    steps_total: int = len(TRAINING_STEPS)
    step_started_at: AwareDatetime | None = None
    steps_done: list[TrainingStepTiming] = Field(default_factory=list)
    fit: ModelFitProgress | None = None
    """Только на шагах обучения моделей (MODEL_TRAINING_STEPS), пока идёт обучение CatBoost."""
    eta_seconds: float | None = None
    """Оценка оставшегося времени текущего обучения CatBoost по скорости его итераций (до верхней границы
    итераций; early stopping может закончить раньше). На остальных шагах и между обучениями — None."""
    updated_at: AwareDatetime | None = None


class TrainingRun(_M):
    """data/training_runs/<run_id>.json — статус и итоги запуска (GET /v1/training/runs/{id})."""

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
    """Шаг → длительность в секундах (features, mule, mule_oof, fraud, scam_type, thresholds, control_cases,
    report)."""
    progress: TrainingProgress = Field(default_factory=TrainingProgress)
    failed_step: TrainingStep | None = None
    """FAILED: шаг, на котором запуск упал; краткая причина — в ``error`` (без персональных данных)."""
    owner: str | None = None
    """Процесс, который выполняет запуск (host:pid:instance) — чтобы после падения процесса запуск не висел
    в QUEUED/RUNNING. None — запись до 1.3 (владелец неизвестен)."""
    heartbeat_at: AwareDatetime | None = None
    """Последняя запись процесса-владельца (пульс не реже раза в 10 с, пока идёт обучение)."""


# ---------------------------------------------------------------------------
# Фиксация датасета (POST /v1/training|serving/datasets/{upload_id}/commit в фоне)
# ---------------------------------------------------------------------------


class UploadedFile(_M):
    """Файл сущности в загрузке (или в версии датасета после commit)."""

    file: str
    bytes: int
    rows: int | None = None
    """Число строк (по метаданным Parquet); для control_cases.json — число случаев."""


class CommitProgress(_M):
    """Ход проверки загрузки (сообщает модуль datasets)."""

    phase: Literal["entities", "references", "labels", "write"]
    """entities — проверка сущностей по одной; references — ссылки между сущностями; labels — метки и
    созревание; write — запись версии датасета."""
    entity: str | None = None
    """Сущность, которая проверяется сейчас (phase=entities)."""
    entities_done: int = 0
    entities_total: int = 0
    rows_done: int = 0
    """Строк в уже проверенных сущностях."""


class DatasetCommitState(_M):
    """Состояние фиксации загрузки в хранилище состояния сервиса (ключ ``dataset_commit:<upload_id>``)."""

    schema_version: str = DATASET_COMMIT_SCHEMA_VERSION
    upload_id: str
    status: DatasetCommitStatus
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    updated_at: AwareDatetime
    """Последняя запись процесса, который выполняет commit (пульс)."""
    owner: str
    """Процесс, который выполняет commit (host:pid:instance) — чтобы после падения не висеть в COMMITTING."""
    progress: CommitProgress | None = None
    dataset_id: str | None = None
    report: ValidationReport | None = None
    error: str | None = None
    """FAILED без отчёта: краткая причина (прерван, внутренняя ошибка)."""


class DatasetUploadStatus(_M):
    """GET /v1/training/datasets/{upload_id} и /v1/serving/datasets/{upload_id}."""

    upload_id: str
    status: DatasetCommitStatus
    files: dict[str, UploadedFile] = Field(default_factory=dict)
    """Сущность → файл. До commit — файлы загрузки; после — файлы версии датасета."""
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    progress: CommitProgress | None = None
    """Только в COMMITTING."""
    dataset_id: str | None = None
    report: ValidationReport | None = None
    error: str | None = None
    purpose: DatasetPurpose = DatasetPurpose.TRAINING
    """Назначение загрузки (задаётся адресом: POST /v1/training/datasets — TRAINING, /v1/serving/datasets — SERVING) и версии, которую она дала."""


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
        DemoPersona(key="maria", customer_id="cust_maria", account_id="acc_maria_cur", display_name="Despina, 78"),
        DemoPersona(key="andreas", customer_id="cust_andreas", account_id="acc_andreas_biz", display_name="Andreas, 41"),
        DemoPersona(
            key="mule_student", customer_id="cust_student_mule", account_id="acc_student_mule", display_name="Student, 20"
        ),
    )
}
# Сберегательный счёт Марии (сбережения €50–60 тыс.).
MARIA_SAVINGS_ACCOUNT_ID = "acc_maria_sav"
