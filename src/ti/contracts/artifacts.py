"""Шесть артефактов границ модулей: pydantic-модели, чтение и запись.

| Артефакт            | Модель                                   | Файлы                                   |
| ------------------- | ---------------------------------------- | --------------------------------------- |
| Версия датасета     | DatasetManifest (+ ValidationReport)     | <dir>/manifest.json, <dir>/<entity>.parquet, [control_cases.json] |
| Таблица признаков   | FeatureTableManifest                     | <dir>/manifest.json, <dir>/data.parquet |
| Пакет модели        | ModelPackageManifest, TrainingReport     | <dir>/manifest.json, model.cbm, report.json |
| Конфигурация решений| DecisionConfig                           | config/decision/<version>.json          |
| Журнал решений      | DecisionRecord                           | decisions/<YYYY-MM-DD>.jsonl            |
| Метки               | LabelRow                                 | labels.parquet (сущность labels)        |

Каждое чтение сначала проверяет ``schema_version`` (ContractMismatch), потом валидирует поля.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Iterable, Literal, TypeVar

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from ti.contracts.decision_api import (
    Decision,
    FeatureVector,
    LoggedPaymentRequest,
    ModelVersions,
    PaymentFacts,
    PaymentRequest,
    Prediction,
)
from ti.contracts.entities import (
    SUPPLIER_ID_FIELDS,
    arrow_schema,
    hash_iban,
    iban_bank_code,
    iban_country,
    read_entity,
    supplier_hashes,
    write_entity,
)
from ti.contracts.enums import (
    AccountAction,
    ConfigStatus,
    CustomerType,
    DatasetPurpose,
    DatasetStatus,
    DecisionEventType,
    DecisionMode,
    FlowId,
    InstitutionType,
    LabelSource,
    ModelName,
    ModelTask,
    OverrideCode,
    PaymentAction,
    ProtectionMode,
    ScamType,
    SubjectType,
)
from ti.contracts.features import FACT_PREFIX
from ti.contracts.paths import sort_numbered
from ti.contracts.versions import (
    CONTROL_CASES_SCHEMA_VERSION,
    DATASET_SCHEMA_VERSION,
    DECISION_CONFIG_SCHEMA_VERSION,
    DECISION_LOG_SCHEMA_VERSION,
    FEATURE_TABLE_SCHEMA_VERSION,
    LABELS_SCHEMA_VERSION,
    MODEL_PACKAGE_SCHEMA_VERSION,
    ContractMismatch,
    check_feature_set_version,
    check_schema_version,
)

M = TypeVar("M", bound=BaseModel)

MANIFEST_FILE = "manifest.json"
FEATURE_DATA_FILE = "data.parquet"
MODEL_FILE = "model.cbm"
REPORT_FILE = "report.json"
CONTROL_CASES_FILE = "control_cases.json"
LABELS_FILE = "labels.parquet"


class _Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def write_json(path: Path, model: BaseModel) -> None:
    """Записать pydantic-модель в JSON (UTF-8, с отступами, по алиасам)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(indent=2, by_alias=True) + "\n", encoding="utf-8")


def read_json(path: Path, cls: type[M], supported: str, artifact: str) -> M:
    """Прочитать JSON-артефакт: сначала проверка schema_version, затем валидация."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    check_schema_version(raw.get("schema_version"), supported, artifact)
    return cls.model_validate(raw)


# ===========================================================================
# 1. Версия датасета
# ===========================================================================


class CheckIssue(_Artifact):
    """Строка отчёта проверки (errors / warnings)."""

    check: str
    """schema | required | reference | duplicate_key | known_at_before_event_time |
    null_share | out_of_range | gap_days | label_share | missing_optional_field"""
    field: str | None = None
    label: str | None = None
    value: float | None = None
    threshold: float | None = None
    count: int | None = None
    expected: str | None = None
    examples: list[str] = Field(default_factory=list)


class EntityReport(_Artifact):
    rows: int
    errors: list[CheckIssue] = Field(default_factory=list)
    warnings: list[CheckIssue] = Field(default_factory=list)


class Period(_Artifact):
    from_: AwareDatetime | None = Field(default=None, alias="from")
    to: AwareDatetime | None = None
    gaps: list[str] = Field(default_factory=list)
    """Даты (YYYY-MM-DD) без данных внутри периода."""


class ValidationReport(_Artifact):
    """Отчёт commit (формат из data-spec.md, «Проверки при commit»)."""

    schema_version: str = DATASET_SCHEMA_VERSION
    dataset_id: str | None
    """None, если загрузка отклонена."""
    upload_id: str | None = None
    status: DatasetStatus
    version: int | None = None
    entities: dict[str, EntityReport] = Field(default_factory=dict)
    missing_entities: list[str] = Field(default_factory=list)
    missing_optional_fields: list[str] = Field(default_factory=list)
    """В формате entity.field."""
    period: Period = Field(default_factory=Period)

    @property
    def ok(self) -> bool:
        return self.status == DatasetStatus.COMMITTED


class EntityFile(_Artifact):
    file: str
    """Имя файла внутри папки датасета (<entity>.parquet)."""
    rows: int
    columns: list[str]


class DatasetManifest(_Artifact):
    """manifest.json версии датасета. Версия неизменяема."""

    schema_version: str = DATASET_SCHEMA_VERSION
    dataset_id: str
    """ds_NNNN"""
    version: int
    created_at: AwareDatetime
    source: str | None = None
    """generator | bank_upload | ... (свободная строка)."""
    entities: dict[str, EntityFile]
    period: Period
    report: ValidationReport
    iban_key_fingerprint: str
    """entities.iban_key_fingerprint(ключ), которым хешированы IBAN."""
    control_cases_file: str | None = None
    """control_cases.json, если источник его прислал."""
    purpose: DatasetPurpose = DatasetPurpose.TRAINING
    """TRAINING — только обучение, пороги, мониторинг; SERVING — только история движка решений
    (контуры независимы). Манифест без поля (схема ≤ 1.1) — TRAINING. Собранная версия (source ``merge:``)
    из SERVING-версий — SERVING: обучаться на ней нельзя."""
    content_sha256: str | None = None
    """SHA-256 содержимого загрузки (файлы сущностей и контрольных случаев как прислано, назначение,
    отпечаток ключа IBAN и др.): commit того же содержимого из того же источника, что у последней версии
    контура, новой версии не создаёт. Нет поля (схема ≤ 1.4, собранные версии) — не сравнивается."""


def write_dataset_manifest(dataset_dir: Path, manifest: DatasetManifest) -> None:
    write_json(Path(dataset_dir) / MANIFEST_FILE, manifest)


def read_dataset_manifest(dataset_dir: Path) -> DatasetManifest:
    return read_json(Path(dataset_dir) / MANIFEST_FILE, DatasetManifest, DATASET_SCHEMA_VERSION, "dataset")


def dataset_entity_path(dataset_dir: Path, entity: str) -> Path:
    """Путь к Parquet сущности в версии датасета (stored-схема)."""
    return Path(dataset_dir) / f"{entity}.parquet"


def read_dataset_entity(dataset_dir: Path, entity: str) -> pa.Table:
    """Прочитать сущность из версии датасета и проверить по stored-схеме."""
    return read_entity(dataset_entity_path(dataset_dir, entity), entity, stored=True)


# ===========================================================================
# Контрольные случаи (прикладываются к датасету источником)
# ===========================================================================


class ControlCase(_Artifact):
    case_id: str
    description: str
    request: LoggedPaymentRequest
    """Запрос случая. В загрузке — с открытым ``creditor_iban``; в версии датасета (схема 1.1) —
    без него: хеш тем же ключом, что датасет, страна и код банка (:func:`redact_control_cases`).
    Онлайн-хранилище принимает оба вида."""
    expect_at_least: PaymentAction | None = None
    expect_at_most: PaymentAction | None = None

    def check(self, action: PaymentAction) -> bool:
        if self.expect_at_least is not None and action.rank < self.expect_at_least.rank:
            return False
        if self.expect_at_most is not None and action.rank > self.expect_at_most.rank:
            return False
        return True

    @model_validator(mode="before")
    @classmethod
    def _request_as_dict(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("request"), PaymentRequest):
            req = data["request"]
            if not isinstance(req, LoggedPaymentRequest):
                data = {**data, "request": req.model_dump()}
        return data


class ControlCaseSet(_Artifact):
    schema_version: str = CONTROL_CASES_SCHEMA_VERSION
    as_of: AwareDatetime
    """Момент, на который строится онлайн-хранилище для прогона случаев (конец истории)."""
    cases: list[ControlCase]


def write_control_cases(path: Path, cases: ControlCaseSet) -> None:
    write_json(Path(path), cases)


def read_control_cases(path: Path) -> ControlCaseSet:
    return read_json(Path(path), ControlCaseSet, CONTROL_CASES_SCHEMA_VERSION, "control_cases")


def redact_control_cases(cases: ControlCaseSet, iban_hash_key: bytes) -> ControlCaseSet:
    """Контрольные случаи для версии датасета: запросы без открытого IBAN (redact_payment_request)."""
    return cases.model_copy(update={
        "schema_version": CONTROL_CASES_SCHEMA_VERSION,
        "cases": [c.model_copy(update={"request": redact_payment_request(c.request, iban_hash_key)})
                  for c in cases.cases],
    })


class ControlCaseResult(_Artifact):
    case_id: str
    passed: bool
    decision: PaymentAction
    expect_at_least: PaymentAction | None = None
    expect_at_most: PaymentAction | None = None
    risk_score: float
    threshold_action: PaymentAction | None = None
    """Решение по порогам до правил."""
    override: OverrideCode | None = None
    segment: str | None = None
    threshold: float | None = None
    """Порог risk_score сегмента на границе ожидания: для expect_at_least — минимум, с которого
    по порогам выходит ожидаемое действие; для expect_at_most — минимум следующего, более
    строгого действия (risk_score должен быть ниже). None — порог не применим (свой счёт и т. п.)."""
    decision_config_version: str | None = None
    """Версия конфигурации решений, на которой посчитан случай (схема пакета 2.1): по ней видно, чья
    вина в провале — модели (risk_score) или настроек (порог, сегмент)."""
    detail: str = ""


# ===========================================================================
# 2. Таблица признаков
# ===========================================================================


class FeatureTableManifest(_Artifact):
    """manifest.json таблицы признаков. Колонки data.parquet = ``columns`` в этом порядке."""

    schema_version: str = FEATURE_TABLE_SCHEMA_VERSION
    feature_table_id: str
    """ft_NNNN"""
    subject: SubjectType
    feature_set_version: str
    dataset_id: str
    created_at: AwareDatetime
    key_columns: list[str]
    fact_columns: list[str] = Field(default_factory=list)
    """Только PAYMENT: fact_<поле PaymentFacts>."""
    feature_columns: list[str]
    categorical_features: list[str]
    label_columns: list[str] = Field(default_factory=list)
    extra_columns: list[str] = Field(default_factory=list)
    """Например mule_score у оценённой таблицы счетов."""
    rows: int
    as_of_from: AwareDatetime | None = None
    as_of_to: AwareDatetime | None = None
    labels_cutoff: AwareDatetime | None = None
    """На какой момент взяты метки (обычно конец периода датасета); None — меток нет."""
    point_in_time_violations: int = 0
    """Сколько строк источника с known_at > as_of попало в расчёт. Должно быть 0."""
    derived_from: str | None = None
    """feature_table_id исходной таблицы (attach_mule_scores, score_accounts)."""
    mule_scores_from: str | None = None
    """Версия модели или feature_table_id, откуда взяты mule_score."""

    @property
    def columns(self) -> list[str]:
        return [
            *self.key_columns,
            *self.fact_columns,
            *self.feature_columns,
            *self.label_columns,
            *self.extra_columns,
        ]


def fact_columns() -> list[str]:
    """Колонки фактов платежа в таблице признаков, в порядке полей PaymentFacts."""
    return [FACT_PREFIX + name for name in PaymentFacts.model_fields]


def payment_facts_to_row(facts: PaymentFacts) -> dict[str, Any]:
    """PaymentFacts → {fact_<поле>: значение} (enum как строка) для строки таблицы признаков."""
    return {FACT_PREFIX + k: v for k, v in facts.model_dump(mode="json").items()}


def _clean(v: Any) -> Any:
    # NaN/NA из pandas → None
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def payment_facts_from_row(row: Any) -> PaymentFacts:
    """Строка таблицы признаков (dict или pandas.Series) → PaymentFacts."""
    get = row.get if hasattr(row, "get") else row.__getitem__
    return PaymentFacts.model_validate({k: _clean(get(FACT_PREFIX + k)) for k in PaymentFacts.model_fields})


def write_feature_table(table_dir: Path, data: pd.DataFrame, manifest: FeatureTableManifest) -> None:
    """Записать data.parquet и manifest.json. Колонки ``data`` должны совпасть с manifest.columns."""
    table_dir = Path(table_dir)
    if list(data.columns) != manifest.columns:
        raise ContractMismatch(
            f"feature_table {manifest.feature_table_id}: data columns {list(data.columns)} "
            f"do not match manifest {manifest.columns}"
        )
    if len(data) != manifest.rows:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: rows={manifest.rows}, data has {len(data)}")
    table_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(data, preserve_index=False), table_dir / FEATURE_DATA_FILE)
    write_json(table_dir / MANIFEST_FILE, manifest)


def read_feature_table_manifest(table_dir: Path, expected_feature_set_version: str | None = None) -> FeatureTableManifest:
    m = read_json(Path(table_dir) / MANIFEST_FILE, FeatureTableManifest, FEATURE_TABLE_SCHEMA_VERSION, "feature_table")
    if expected_feature_set_version is not None:
        check_feature_set_version(m.feature_set_version, expected_feature_set_version, f"feature_table {m.feature_table_id}")
    return m


def read_feature_table(
    table_dir: Path, expected_feature_set_version: str | None = None
) -> tuple[FeatureTableManifest, pd.DataFrame]:
    """Прочитать таблицу признаков; проверить версию схемы, feature_set_version и колонки."""
    m = read_feature_table_manifest(table_dir, expected_feature_set_version)
    df = pq.read_table(Path(table_dir) / FEATURE_DATA_FILE).to_pandas()
    if list(df.columns) != m.columns:
        raise ContractMismatch(f"feature_table {m.feature_table_id}: data.parquet columns do not match manifest")
    return m, df


# ===========================================================================
# 3. Пакет модели
# ===========================================================================


class ModelPackageManifest(_Artifact):
    """manifest.json пакета модели. Пакет неизменяем (кроме report.json, см. TrainingReport)."""

    schema_version: str = MODEL_PACKAGE_SCHEMA_VERSION
    name: ModelName
    version: str
    """<name>-<NNNN>, например fraud-0003."""
    task: ModelTask
    feature_set_version: str
    features: list[str]
    """Признаки в порядке входа модели."""
    categorical_features: list[str]
    classes: list[str]
    """BINARY: ["0", "1"]; MULTICLASS: значения ScamType в порядке выходов модели."""
    metrics: dict[str, float] = Field(default_factory=dict)
    """Главные метрики на test: log_loss, brier, pr_auc (для краткого вывода в list)."""
    dataset_id: str
    feature_table_id: str
    training_run_id: str | None = None
    """Общий для трёх моделей одного запуска обучения."""
    trained_at: AwareDatetime
    train_period: Period = Field(default_factory=Period)
    params: dict[str, Any] = Field(default_factory=dict)
    """Параметры CatBoost."""
    cat_missing_token: str
    """features.CAT_MISSING на момент обучения."""


class SplitInfo(_Artifact):
    rows: int
    positives: int | None = None
    class_counts: dict[str, int] = Field(default_factory=dict)
    from_: AwareDatetime | None = Field(default=None, alias="from")
    to: AwareDatetime | None = None


class Metrics(_Artifact):
    log_loss: float | None = None
    brier: float | None = None
    pr_auc: float | None = None
    accuracy: float | None = None
    """Для MULTICLASS."""
    extra: dict[str, float] = Field(default_factory=dict)


class ReliabilityBin(_Artifact):
    """Корзина кривой «предсказано против фактического» (справка в отчёте, не проверка)."""

    bin_lo: float
    bin_hi: float
    mean_predicted: float
    fraction_positive: float
    count: int


class FeatureImportance(_Artifact):
    feature: str
    importance: float


class CheckResult(_Artifact):
    """Автопроверка обучения (models-and-features.md, таблица проверок)."""

    check_id: str
    """log_loss_not_worse | pr_auc_not_worse | future_feature | group_overlap | dominant_feature |
    leakage_without_feature"""
    passed: bool
    blocking: bool
    """True — при провале одобрить нельзя."""
    value: float | None = None
    threshold: float | None = None
    detail: str = ""


class TrainingReport(_Artifact):
    """report.json пакета модели.

    Пишет training. Поля ``control_cases`` и ``decision_config_version`` дописывает слой
    сборки после подбора порогов и прогона контрольных случаев (единственное
    допустимое изменение пакета после обучения).
    """

    schema_version: str = MODEL_PACKAGE_SCHEMA_VERSION
    model_version: str
    name: ModelName
    dataset_id: str
    feature_table_id: str
    splits: dict[str, SplitInfo] = Field(default_factory=dict)
    """train / valid / test."""
    metrics: dict[str, Metrics] = Field(default_factory=dict)
    """Сплит → метрики по сырой вероятности модели."""
    reliability_curve: list[ReliabilityBin] = Field(default_factory=list)
    """Справка: предсказанная вероятность против фактической доли на test (10 равных корзин;
    у MULTICLASS — уверенность в top_class против доли верных). Ни на что не влияет."""
    reliability_error: float | None = None
    """Справка: ECE на test по reliability_curve (Σ n_i/N · |mean_predicted_i − fraction_positive_i|)."""
    feature_importance: list[FeatureImportance] = Field(default_factory=list)
    comparison: dict[str, float] | None = None
    """Метрики текущего CHAMPION на том же test (если был)."""
    checks: list[CheckResult] = Field(default_factory=list)
    control_cases: list[ControlCaseResult] = Field(default_factory=list)
    decision_config_version: str | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def blocking_failures(self) -> list[str]:
        failed = [c.check_id for c in self.checks if c.blocking and not c.passed]
        failed += [f"control_case:{c.case_id}" for c in self.control_cases if not c.passed]
        return failed


def model_file_path(package_dir: Path) -> Path:
    return Path(package_dir) / MODEL_FILE


def write_model_manifest(package_dir: Path, manifest: ModelPackageManifest) -> None:
    write_json(Path(package_dir) / MANIFEST_FILE, manifest)


def read_model_manifest(package_dir: Path, expected_feature_set_version: str | None = None) -> ModelPackageManifest:
    """Прочитать manifest пакета; проверить, что все файлы на месте и feature_set_version совпадает."""
    package_dir = Path(package_dir)
    m = read_json(package_dir / MANIFEST_FILE, ModelPackageManifest, MODEL_PACKAGE_SCHEMA_VERSION, "model_package")
    for f in (MODEL_FILE, REPORT_FILE):
        if not (package_dir / f).exists():
            raise ContractMismatch(f"model_package {m.version}: missing file {f}")
    if expected_feature_set_version is not None:
        check_feature_set_version(m.feature_set_version, expected_feature_set_version, f"model_package {m.version}")
    return m


def write_training_report(package_dir: Path, report: TrainingReport) -> None:
    write_json(Path(package_dir) / REPORT_FILE, report)


def read_training_report(package_dir: Path) -> TrainingReport:
    return read_json(Path(package_dir) / REPORT_FILE, TrainingReport, MODEL_PACKAGE_SCHEMA_VERSION, "training_report")


# ===========================================================================
# 4. Конфигурация решений
# ===========================================================================


class Budgets(_Artifact):
    challenge_or_above: Annotated[float, Field(ge=0, le=1, description=(
        "Challenge budget — Share of payments not reported as fraud (label HONEST) in the segment that may get "
        "CHALLENGE or a stricter action. Fraction 0–1: 0.05 = 5 %. Raising it catches more fraud but "
        "questions more customers; lowering it means fewer questions and more missed fraud. Segment thresholds "
        "are refitted from this budget (plus the unreported fraud share)."))]
    """Доля платежей сегмента без жалобы с CHALLENGE и выше (без поправки на незаявленное мошенничество)."""
    cooling_off_or_above: Annotated[float, Field(ge=0, le=1, description=(
        "Pause budget — Share of payments not reported as fraud (label HONEST) in the segment that may get "
        "COOLING_OFF or HOLD. Fraction 0–1, not above the challenge budget. Raising it pauses more customers; "
        "lowering it keeps pauses for the riskiest payments and sends the rest to questions."))]
    """Доля платежей сегмента без жалобы с COOLING_OFF и выше (без поправки на незаявленное мошенничество)."""
    hold_cases_per_day: Annotated[float, Field(ge=0, description=(
        "HOLD cases per day — How many held payments per day analysts can review for this segment. 0 or more. "
        "Raising it holds more payments for an analyst; lowering it keeps HOLD for very high risk only."))]
    """Ёмкость аналитиков: HOLD в день."""
    expected_unreported_fraud_share: Annotated[float, Field(ge=0, le=1, description=(
        "Unreported fraud share — Expected share of payments not reported as fraud in the segment that are in "
        "fact fraud nobody reported. Fraction 0–1; 0 means no adjustment. Stopping such a payment is the goal, "
        "not friction, so this share is added to the challenge and pause budgets when thresholds are fitted "
        "(total capped at 1); HOLD capacity is unchanged. Raising it lowers the challenge and pause "
        "thresholds."))] = 0.0
    """С 1.2; в старых файлах нет — 0 (поведение как раньше)."""
    expected_unreported_fraud_source: str | None = Field(None, max_length=2000, description=(
        "Unreported fraud source — Free-text note on where the unreported fraud share comes from (study, "
        "holdout estimate, expert judgement). Up to 2000 characters. Does not affect the fit."))

    @property
    def effective_challenge_or_above(self) -> float:
        """Бюджет CHALLENGE+ для подбора: допустимое трение + незаявленное мошенничество, не больше 1."""
        return min(1.0, self.challenge_or_above + self.expected_unreported_fraud_share)

    @property
    def effective_cooling_off_or_above(self) -> float:
        """Бюджет COOLING_OFF+ для подбора: допустимое трение + незаявленное мошенничество, не больше 1."""
        return min(1.0, self.cooling_off_or_above + self.expected_unreported_fraud_share)


class Threshold(_Artifact):
    min: Annotated[float, Field(ge=0, le=1, description=(
        "Score floor — Risk score (fraud probability, 0–1) from which this action applies."))]
    action: PaymentAction = Field(description=(
        "Action — What to do with a payment whose score is at or above the floor."))


class SegmentMatch(_Artifact):
    customer_types: list[CustomerType] = Field(description=(
        "Customer types — Customer types that belong to the segment."))
    protection_modes: list[ProtectionMode] = Field(description=(
        "Protection modes — Customer protection modes (standard, enhanced) that belong to the segment."))


class SegmentPolicy(_Artifact):
    name: str = Field(description=(
        "Segment name — Name of the payment group that has its own budgets and thresholds; segment settings "
        "are addressed by it. Read-only."))
    """retail_payment | retail_enhanced | sme_payment"""
    match: SegmentMatch = Field(description=(
        "Segment match — Customer type and protection mode that put a payment into the segment. The first "
        "matching segment wins."))
    budgets: Budgets = Field(description=(
        "Friction budgets — How many payments not reported as fraud in the segment may be interrupted "
        "(accepted friction plus the expected unreported fraud share). Thresholds are fitted from these "
        "budgets."))
    thresholds: list[Threshold] = Field(description=(
        "Thresholds — Ladder 'risk score → action' with floors 0–1 in descending order; the last floor is 0. "
        "The first step whose floor is at or below the score decides. Higher floors mean fewer interventions; "
        "lower floors mean more. Tied to the current fraud model; normally fitted from budgets, manual edits "
        "are flagged."))
    """По убыванию min; последний — {min: 0, action: ALLOW}. Решение = первый порог с risk_score >= min."""
    materiality_min_amount_eur: float = Field(description=(
        "Materiality floor — Amount in EUR (0–10,000,000) below which the decision is at most WARN, unless an "
        "exception applies (crypto/EMI, foreign payee, suspicious payee). Raising it means fewer interventions "
        "on small payments; lowering it is stricter on small payments."))
    """Ниже: решение не выше WARN (кроме MaterialityExceptions)."""
    cooling_off_hours: int = Field(description=(
        "Pause length — Hours (1–720) a COOLING_OFF payment waits before the customer can confirm it. Longer "
        "gives a victim more time to reconsider but delays genuine payments; shorter is faster but protects "
        "less."))
    notify_trusted_contact_from: PaymentAction = Field(PaymentAction.COOLING_OFF, description=(
        "Notify trusted contact from — Action from which the customer's trusted contact (if set) is notified. "
        "A stricter action means fewer notifications; a milder one means more."))

    @model_validator(mode="after")
    def _ordered(self) -> "SegmentPolicy":
        mins = [t.min for t in self.thresholds]
        if mins != sorted(mins, reverse=True) or not mins or mins[-1] != 0.0:
            raise ValueError(f"{self.name}: thresholds must be in descending order of min and end with min=0")
        return self


class MaterialityExceptions(_Artifact):
    """Когда потолок существенности не действует (models-and-features.md, слой решений, п. 3)."""

    institution_types: list[InstitutionType] = Field(
        default_factory=lambda: [InstitutionType.CRYPTO_VASP, InstitutionType.EMI], description=(
            "Institutions without cap — Payments to these institution types (for example crypto, EMI) get the "
            "full ladder at any amount. Adding a type is stricter for it; removing one caps its small payments "
            "at WARN."))
    foreign_payee: bool = Field(True, description=(
        "Foreign payee without cap — On: payments to a payee in another country get the full ladder at any "
        "amount. Off: small foreign payments are capped at WARN."))
    payee_mule_score_min: float = Field(0.5, description=(
        "Suspicious payee without cap — Payee mule score (model 3, 0–1) from which the materiality cap no "
        "longer applies. Lowering it is stricter on small payments to doubtful accounts; raising it is milder."))


class WatchlistRule(_Artifact):
    action: PaymentAction = Field(PaymentAction.HOLD, description=(
        "Watchlist action — What to do with a payment of any amount to a watchlisted payee (confirmed mule, "
        "external list). The result is the stricter of this action and the threshold decision."))
    established_payee_action: PaymentAction = Field(PaymentAction.COOLING_OFF, description=(
        "Established watchlisted payee — Milder action for a familiar payee: account in our bank, paid before "
        "the alert, amount below the materiality floor. A stricter action means less risk but more friction on "
        "regular payments."))
    """Давний получатель, счёт BoC, сумма ниже порога существенности."""


class AnswerOption(_Artifact):
    code: str = Field(description=(
        "Answer code — Answer option shown to the customer and returned when chosen."))
    alarming: bool = Field(False, description=(
        "Alarming answer — If chosen, the decision is raised to the alarming answer action (usually HOLD)."))
    """В YAML системного дизайна помечен «!»: тревожный ответ → ESCALATED и HOLD."""


class Question(_Artifact):
    question_id: str = Field(description=(
        "Question id — Stable id of the question, used in customer answers."))
    text: str = Field(description=(
        "Question text — What the customer sees."))
    answer_type: Literal["single_choice"] = Field("single_choice", description=(
        "Answer type — Single choice only for now."))
    answers: list[AnswerOption] = Field(description=(
        "Answer options — List of options; alarming ones are flagged."))


class ChallengePolicy(_Artifact):
    answers_can_lower: Literal[False] = Field(False, description=(
        "Answers can lower — Always false: customer answers can only raise the decision, because fraudsters "
        "coach victims. Read-only."))
    expires_after_minutes: int = Field(30, description=(
        "Answer deadline — Minutes (1–1440) the customer has to answer; with no answer the payment is "
        "cancelled. Longer is more convenient; shorter keeps payments from hanging."))
    alarming_answer_action: PaymentAction = Field(PaymentAction.HOLD, description=(
        "Alarming answer action — Action the decision is raised to when the customer picks an alarming answer."))
    flows: dict[FlowId, list[Question]] = Field(description=(
        "Question flows — Question sets per scam type (romance, safe account, investment…)."))
    scam_type_flows: dict[ScamType, FlowId] = Field(description=(
        "Scam type → flow — Which question flow to show for the scam type predicted by model 2."))
    """Класс модели 2 → сценарий; PURCHASE и OTHER → general_scam."""
    default_flow: FlowId = Field(FlowId.GENERAL_SCAM, description=(
        "Default flow — Flow used when the scam type is unknown or model 2 is unavailable."))


class AccountThreshold(_Artifact):
    min: Annotated[float, Field(ge=0, le=1, description=(
        "Mule score floor — Mule score (model 3, 0–1) from which this account action applies."))]
    action: AccountAction = Field(description=(
        "Account action — What to suggest to the analyst (monitor, hold inbound, restrict, freeze)."))


class AccountPolicy(_Artifact):
    thresholds: list[AccountThreshold] = Field(description=(
        "Mule thresholds — Ladder 'model 3 score → account action' with floors 0–1 in descending order; below "
        "the last floor there is no action. Lower floors mean more alerts; higher floors mean fewer. "
        "Restrictions always need an analyst decision."))
    """По убыванию min. mule_score ниже последнего — без действия."""
    alerts_per_day: float = Field(20, description=(
        "Mule alerts per day — Analyst capacity for mule account alerts (0–100,000 per day). Raising it queues "
        "more alerts; lowering it keeps only the most suspicious accounts."))
    dismissed_suppress_days: int = Field(30, description=(
        "Quiet period after dismissal — Days (0–365) after a dismissed alert during which the account stays at "
        "most at MONITOR, unless a new complaint or a shared device appears. Longer means fewer repeat "
        "alerts."))


class ThresholdFitPolicy(_Artifact):
    """Как подбор порогов обращается с хвостом почти нулевых оценок и малыми сегментами (1.2)."""

    min_challenge_score: Annotated[float, Field(gt=0, le=1, description=(
        "Challenge floor — Lowest score (0–1) the fit may set for the CHALLENGE threshold, even if the budget "
        "allows lower; otherwise near-zero scores would pick random payments. Raising it keeps questions for "
        "visible risk; lowering it uses the budget more fully."))] = 0.02
    min_cooling_off_score: Annotated[float, Field(gt=0, le=1, description=(
        "Pause floor — Lowest score (0–1) the fit may set for the COOLING_OFF threshold; above the challenge "
        "floor. Raising it means fewer pauses; lowering it uses the pause budget more fully."))] = 0.05
    min_hold_score: Annotated[float, Field(gt=0, le=1, description=(
        "Hold floor — Lowest score (0–1) the fit may set for the HOLD threshold, even if analyst capacity "
        "allows lower; above the pause floor. Raising it keeps HOLD for high risk; lowering it holds more "
        "payments."))] = 0.5
    min_segment_payments: Annotated[int, Field(ge=0, description=(
        "Minimum segment payments — Payments of the segment in the history window needed to fit its own "
        "thresholds; below that the segment uses thresholds fitted on all segments of the same customer type. "
        "Raising it gives more stable but less specific thresholds."))] = 500
    min_segment_fraud: Annotated[int, Field(ge=0, description=(
        "Minimum segment fraud — FRAUD-labelled payments in the history window needed to fit the segment's own "
        "thresholds; below that the thresholds come from segments of the same customer type."))] = 5

    @model_validator(mode="after")
    def _floors_ordered(self) -> "ThresholdFitPolicy":
        if not self.min_challenge_score < self.min_cooling_off_score < self.min_hold_score:
            raise ValueError("threshold_fit: requires min_challenge_score < min_cooling_off_score < min_hold_score")
        return self


class ThresholdFitLevel(_Artifact):
    """Откуда взят порог одного действия при подборе (1.2)."""

    action: PaymentAction
    min: float | None = None
    """Назначенный порог; None — действие порогами в сегменте не назначается."""
    budget_min: float | None = None
    """Наименьший порог, при котором выполняется бюджет на истории; None — бюджет не ограничивает
    (или подбора не было)."""
    floor: float | None = None
    """Нижняя граница порога (ThresholdFitPolicy)."""
    basis: str
    """budget — порог из бюджета; floor — бюджет позволял ниже, взята нижняя граница;
    not_separable — бюджет не отделяет действие от более мягкого соседа, действие не назначено;
    above_cooling_off — только HOLD: порог из бюджета/границы не выше предыдущего, поставлен строго выше него;
    budget_unreachable — бюджет не выполняется ни при каком пороге, действие не назначено;
    base — порог базовой конфигурации (данных для подбора нет); config — порог как в конфигурации (simulate)."""


class ThresholdFitBudget(_Artifact):
    """Бюджеты сегмента, с которыми сравниваются доли: исходные, поправка, эффективные (1.2)."""

    challenge_or_above: float
    """Исходный бюджет CHALLENGE+ (допустимое трение для честных)."""
    cooling_off_or_above: float
    hold_cases_per_day: float
    expected_unreported_fraud_share: float = 0.0
    """Поправка: ожидаемая доля незаявленного мошенничества среди платежей без жалобы."""
    expected_unreported_fraud_source: str | None = None
    effective_challenge_or_above: float
    """Бюджет + поправка (не больше 1): с ним сравнивается challenge_or_above_share."""
    effective_cooling_off_or_above: float


def fit_budget(b: Budgets) -> ThresholdFitBudget:
    return ThresholdFitBudget(
        challenge_or_above=b.challenge_or_above, cooling_off_or_above=b.cooling_off_or_above,
        hold_cases_per_day=b.hold_cases_per_day, expected_unreported_fraud_share=b.expected_unreported_fraud_share,
        expected_unreported_fraud_source=b.expected_unreported_fraud_source,
        effective_challenge_or_above=b.effective_challenge_or_above,
        effective_cooling_off_or_above=b.effective_cooling_off_or_above,
    )


class ThresholdFitSegment(_Artifact):
    segment: str
    honest_payments: int
    """Платежей без жалобы (метка HONEST) в окне истории: база бюджетов."""
    challenge_or_above_share: float
    """Доля платежей без жалобы с итогом CHALLENGE и выше."""
    cooling_off_or_above_share: float
    """Доля платежей без жалобы с итогом COOLING_OFF и выше."""
    hold_per_day: float
    saved_eur: float | None = None
    fraud_payments: int | None = None
    unreachable_budgets: list[str] = Field(default_factory=list)
    """Бюджеты сегмента (имена полей Budgets), которые на истории не выполняются ни при
    каком пороге: доля/число по итоговым решениям выше бюджета (1.1)."""
    payments: int | None = None
    """Платежей сегмента в окне истории (все метки) (1.2)."""
    threshold_source: str | None = None
    """Откуда пороги (1.2): segment — свой подбор; customer_type — общий подбор по сегментам того же типа
    клиента (сегмент мал); all — по всем сегментам; base — базовая конфигурация (данных мало везде);
    config — пороги заданы в конфигурации (simulate без отчёта подбора)."""
    fitted_on: list[str] = Field(default_factory=list)
    """Сегменты, чьи платежи использованы для подбора порогов этого сегмента (1.2)."""
    levels: list[ThresholdFitLevel] = Field(default_factory=list)
    """CHALLENGE, COOLING_OFF, HOLD: порог и почему он такой (1.2)."""
    budget: ThresholdFitBudget | None = None
    """Бюджеты сегмента: исходные, поправка на незаявленное мошенничество, эффективные (1.2)."""


class ThresholdFitReport(_Artifact):
    fitted_at: AwareDatetime
    feature_table_id: str
    segments: list[ThresholdFitSegment]
    warnings: list[str] = Field(default_factory=list)
    """Понятные предупреждения подбора: недостижимый бюджет и т. п. (1.1)."""


class DecisionConfig(_Artifact):
    """config/decision/<version>.json — бюджеты, пороги, правила, holdout, сценарии вопросов."""

    schema_version: str = Field(DECISION_CONFIG_SCHEMA_VERSION, description=(
        "Schema version — Version of the config file format. Internal."))
    version: str = Field(description=(
        "Config version — dc-NNNN number issued by the service; every change creates a new version."))
    """dc-NNNN"""
    created_at: AwareDatetime = Field(description=(
        "Created at — When this version was created."))
    status: ConfigStatus = Field(ConfigStatus.DRAFT, description=(
        "Status — Draft or active. Internal."))
    mode: DecisionMode = Field(DecisionMode.LIVE, description=(
        "Config mode — SHADOW: decisions are computed and logged, but the bank applies ALLOW. The final mode "
        "is SHADOW if it is set here, in the service mode or in the request."))
    """Режим конфигурации; запрос его не снимает (PaymentRequest.mode=SHADOW может только понизить до SHADOW)."""
    models: ModelVersions = Field(description=(
        "Model versions — Models the thresholds were fitted for; changed only by a model release."))
    """Пороги действуют только с этими версиями моделей."""
    holdout_share: Annotated[float, Field(ge=0, le=1, description=(
        "Holdout share — Fraction (0–1, usually 0.01–0.05) of payments where only fact-based rules (own "
        "account, watchlist) apply and the model decision is only logged. Gives unbiased labels for "
        "evaluation. Raising it improves evaluation but leaves more payments without model protection."))] = 0.01
    segments: list[SegmentPolicy] = Field(description=(
        "Segments — Payment groups with their own budgets, thresholds, materiality and pause. Order matters: "
        "the first match wins."))
    """Порядок важен: берётся первый подходящий сегмент."""
    own_account_action: PaymentAction = Field(PaymentAction.ALLOW, description=(
        "Own account transfer — Action for a transfer to the customer's own account; the model is not called."))
    materiality_exceptions: MaterialityExceptions = Field(default_factory=MaterialityExceptions, description=(
        "Materiality exceptions — When a small payment still gets the full ladder."))
    watchlist: WatchlistRule = Field(default_factory=WatchlistRule, description=(
        "Watchlist rule — What to do with payments to watchlisted payees."))
    challenge: ChallengePolicy = Field(description=(
        "Customer questions — Question flows, alarming answers and the answer deadline."))
    account_policy: AccountPolicy = Field(description=(
        "Mule accounts — Model 3 thresholds and alert capacity."))
    threshold_fit: ThresholdFitPolicy = Field(default_factory=ThresholdFitPolicy, description=(
        "Threshold fit — Score floors for stopping actions and the minimum segment size for its own fit. "
        "Applied at the next threshold fit."))
    """С 1.2; в старых файлах нет — значения по умолчанию."""
    based_on: str | None = Field(None, description=(
        "Based on — Version this one was derived from."))
    """Версия конфигурации, из которой собран черновик."""
    fit_report: ThresholdFitReport | None = Field(None, description=(
        "Fit report — Result of threshold fitting or simulation on history: intervention shares, HOLD per day, "
        "euros saved, unreachable budgets. Internal."))


def check_config_models(config: DecisionConfig, loaded: ModelVersions) -> None:
    """Конфигурация решений называет версии моделей. Несовпадение → ContractMismatch."""
    if config.models != loaded:
        raise ContractMismatch(
            f"decision_config {config.version}: built for {config.models.as_dict()}, "
            f"loaded {loaded.as_dict()}"
        )


def write_decision_config(path: Path, config: DecisionConfig) -> None:
    write_json(Path(path), config)


def read_decision_config(path: Path, expected_models: ModelVersions | None = None) -> DecisionConfig:
    cfg = read_json(Path(path), DecisionConfig, DECISION_CONFIG_SCHEMA_VERSION, "decision_config")
    if expected_models is not None:
        check_config_models(cfg, expected_models)
    return cfg


# ===========================================================================
# 5. Журнал решений
# ===========================================================================


class DecisionRecord(_Artifact):
    """Одна запись журнала решений (append-only). Снимок всего, что нужно для повтора решения."""

    schema_version: str = DECISION_LOG_SCHEMA_VERSION
    event_type: DecisionEventType = DecisionEventType.DECISION
    decision_id: str
    payment_id: str
    created_at: AwareDatetime
    request: LoggedPaymentRequest
    """Запрос; в журнал пишется без открытого IBAN (redact_payment_request), с 1.2."""
    feature_set_version: str
    features: FeatureVector
    """Снимок признаков на момент решения (NaN пишется как null)."""
    facts: PaymentFacts
    degraded: bool = False
    fraud: Prediction | None = None
    """None — модель не вызывалась (свой счёт)."""
    scam_type: Prediction | None = None
    segment: str | None = None
    threshold_action: PaymentAction | None = None
    """Решение по порогам до правил."""
    applied_rules: list[OverrideCode] = Field(default_factory=list)
    holdout: bool = False
    """Платёж в holdout: исполняются только правила на фактах, оценка модели только пишется."""
    model_action: PaymentAction | None = None
    """Что решила бы модель с правилами (для holdout отличается от decision.decision)."""
    decision: Decision
    models: ModelVersions | None = None
    decision_config_version: str | None = None
    challenge_answers: list[dict[str, Any]] = Field(default_factory=list)
    """Для event_type=CHALLENGE_ANSWERED: ответы (ChallengeAnswer.model_dump())."""

    @model_validator(mode="before")
    @classmethod
    def _request_as_dict(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("request"), PaymentRequest):
            req = data["request"]
            if not isinstance(req, LoggedPaymentRequest):
                data = {**data, "request": req.model_dump()}
        return data


def redact_payment_request(request: PaymentRequest, iban_hash_key: bytes) -> LoggedPaymentRequest:
    """Запрос для журнала: creditor_iban → creditor_iban_hash, creditor_country, creditor_bank_code."""
    raw = request.model_dump()
    iban = raw.pop("creditor_iban", None)
    has_raw_ids = any(raw.get(f) for f in (*SUPPLIER_ID_FIELDS, "supplier_registration_number"))
    if isinstance(request, LoggedPaymentRequest) and iban is None and not has_raw_ids \
            and (request.supplier_name_hash is not None or not request.creditor_name):
        return request
    if iban:
        raw.update(
            creditor_iban_hash=hash_iban(iban, iban_hash_key),
            creditor_country=iban_country(iban),
            creditor_bank_code=iban_bank_code(iban),
        )
    # Реквизиты поставщика → хеши; открытые значения в журнал не пишутся. Подкласс запроса
    # может называть рег. номер supplier_registration_number (принимаются оба имени).
    reg_no = raw.get("supplier_reg_no") or raw.get("supplier_registration_number")
    id_hash, name_hash = supplier_hashes(raw.get("supplier_tin"), raw.get("supplier_vat"), reg_no,
                                         raw.get("creditor_name"), iban_hash_key)
    raw.update(
        supplier_id_hash=id_hash or raw.get("supplier_id_hash"),
        supplier_name_hash=name_hash or raw.get("supplier_name_hash"),
        supplier_tin=None, supplier_vat=None, supplier_reg_no=None,
    )
    return LoggedPaymentRequest.model_validate({**raw, "creditor_iban": None})


def redact_decision_record(record: "DecisionRecord", iban_hash_key: bytes) -> "DecisionRecord":
    """Запись журнала без открытого IBAN (см. redact_payment_request)."""
    if record.request.creditor_iban is None:
        return record
    return record.model_copy(update={"request": redact_payment_request(record.request, iban_hash_key)})


def decision_log_file(log_dir: Path, created_at: datetime) -> Path:
    """Файл журнала за день: <log_dir>/<YYYY-MM-DD>.jsonl (по created_at в UTC)."""
    return Path(log_dir) / f"{created_at.date().isoformat()}.jsonl"


def append_decision_records(log_dir: Path, records: Iterable[DecisionRecord]) -> int:
    """Дописать записи в журнал (по файлу на день). Возвращает число записей."""
    n = 0
    for r in records:
        path = decision_log_file(log_dir, r.created_at)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(r.model_dump_json(by_alias=True) + "\n")
        n += 1
    return n


def read_decision_log(log_dir: Path) -> list[DecisionRecord]:
    """Прочитать весь журнал (все *.jsonl по порядку имён)."""
    out: list[DecisionRecord] = []
    for path in sorted(Path(log_dir).glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            check_schema_version(raw.get("schema_version"), DECISION_LOG_SCHEMA_VERSION, f"decision_log {path.name}:{line_no}")
            out.append(DecisionRecord.model_validate(raw))
    return out


# ===========================================================================
# 6. Метки
# ===========================================================================


class LabelRow(_Artifact):
    """Строка метки (data-spec.md, «Метки»; тело POST /v1/serving/labels)."""

    subject_type: SubjectType
    subject_id: str
    label: str
    """PaymentLabel для PAYMENT, AccountLabel для ACCOUNT (проверяется валидатором)."""
    scam_type: ScamType | None = None
    case_id: str | None = None
    event_time: AwareDatetime
    known_at: AwareDatetime
    source: LabelSource

    @model_validator(mode="after")
    def _check(self) -> "LabelRow":
        from ti.contracts.enums import AccountLabel, PaymentLabel

        allowed = PaymentLabel if self.subject_type == SubjectType.PAYMENT else AccountLabel
        if self.label not in {e.value for e in allowed}:
            raise ValueError(f"label {self.label!r} is not allowed for {self.subject_type}")
        if self.known_at < self.event_time:
            raise ValueError("known_at is earlier than event_time")
        return self


class LabelBatch(_Artifact):
    """Обёртка для JSON-схемы и для POST /v1/serving/labels пакетом."""

    schema_version: str = LABELS_SCHEMA_VERSION
    labels: list[LabelRow]


_LABEL_META_KEY = b"ti_schema_version"


def write_labels(path: Path, rows: Iterable[LabelRow]) -> int:
    """Записать метки в Parquet (схема сущности labels) с schema_version в метаданных файла."""
    cols = ["subject_type", "subject_id", "label", "scam_type", "case_id", "source", "event_time", "known_at"]
    records = []
    for r in rows:
        d = r.model_dump(mode="python")
        rec: dict[str, Any] = {}
        for c in cols:
            v = d[c]
            if isinstance(v, pd.Timestamp):
                v = v.to_pydatetime()
            rec[c] = getattr(v, "value", v) if v is not None and not isinstance(v, datetime) else v
        records.append(rec)
    table = pa.Table.from_pylist(records, schema=arrow_schema("labels", stored=True, columns=cols))
    path = Path(path)
    n = write_entity(path, table, "labels", stored=True)
    table = pq.read_table(path)
    meta = dict(table.schema.metadata or {})
    meta[_LABEL_META_KEY] = LABELS_SCHEMA_VERSION.encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    return n


def read_labels(path: Path) -> list[LabelRow]:
    """Прочитать метки из файла или из всех *.parquet папки."""
    path = Path(path)
    files = sort_numbered(path.glob("*.parquet")) if path.is_dir() else [path]
    out: list[LabelRow] = []
    for f in files:
        meta = pq.read_schema(f).metadata or {}
        found = meta.get(_LABEL_META_KEY)
        check_schema_version(found.decode() if found else None, LABELS_SCHEMA_VERSION, f"labels {f.name}")
        table = read_entity(f, "labels", stored=True)
        for rec in table.to_pylist():
            out.append(LabelRow.model_validate(rec))
    return out


def effective_labels(rows: Iterable[LabelRow], cutoff: datetime | None = None) -> dict[tuple[SubjectType, str], LabelRow]:
    """Действующая метка по субъекту: строка с самым поздним known_at (не позже cutoff)."""
    best: dict[tuple[SubjectType, str], LabelRow] = {}
    for r in rows:
        if cutoff is not None and r.known_at > cutoff:
            continue
        key = (r.subject_type, r.subject_id)
        if key not in best or r.known_at >= best[key].known_at:
            best[key] = r
    return best
