"""Шесть артефактов границ модулей: pydantic-модели, чтение и запись.

| Артефакт            | Модель                                   | Файлы                                   |
| ------------------- | ---------------------------------------- | --------------------------------------- |
| Версия датасета     | DatasetManifest (+ ValidationReport)     | <dir>/manifest.json, <dir>/<entity>.parquet, [control_cases.json] |
| Таблица признаков   | FeatureTableManifest                     | <dir>/manifest.json, <dir>/data.parquet |
| Пакет модели        | ModelPackageManifest, Calibrator, TrainingReport | <dir>/manifest.json, model.cbm, calibrator.json, report.json |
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
    arrow_schema,
    hash_iban,
    iban_bank_code,
    iban_country,
    read_entity,
    write_entity,
)
from ti.contracts.enums import (
    AccountAction,
    CalibrationMethod,
    ConfigStatus,
    CustomerType,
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
CALIBRATOR_FILE = "calibrator.json"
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
            f"feature_table {manifest.feature_table_id}: колонки данных {list(data.columns)} "
            f"не совпадают с manifest {manifest.columns}"
        )
    if len(data) != manifest.rows:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: rows={manifest.rows}, в данных {len(data)}")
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
        raise ContractMismatch(f"feature_table {m.feature_table_id}: колонки data.parquet не совпадают с manifest")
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
    calibration: CalibrationMethod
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


class IsotonicCurve(_Artifact):
    """Кусочно-линейная монотонная кривая: калиброванное = interp(raw, x, y)."""

    x: list[float]
    y: list[float]

    @model_validator(mode="after")
    def _same_len(self) -> "IsotonicCurve":
        if len(self.x) != len(self.y) or not self.x:
            raise ValueError("x и y должны быть непустыми и одной длины")
        return self


class PlattParams(_Artifact):
    """p = 1 / (1 + exp(a * raw + b))."""

    a: float
    b: float


class Calibrator(_Artifact):
    """calibrator.json. Для MULTICLASS — кривая на класс (one-vs-rest), затем нормировка на сумму 1."""

    schema_version: str = MODEL_PACKAGE_SCHEMA_VERSION
    method: CalibrationMethod
    isotonic: dict[str, IsotonicCurve] = Field(default_factory=dict)
    """Класс ("1" для бинарной) → кривая. Заполнено при method=ISOTONIC."""
    platt: dict[str, PlattParams] = Field(default_factory=dict)
    """Класс → параметры. Заполнено при method=PLATT."""
    fitted_on: str = "valid"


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


class CalibrationBin(_Artifact):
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
    """log_loss_not_worse | pr_auc_not_worse | calibration | future_feature | dominant_feature | leakage_without_feature"""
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
    """Сплит → метрики (после калибровки)."""
    calibration_curve: list[CalibrationBin] = Field(default_factory=list)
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
    for f in (MODEL_FILE, CALIBRATOR_FILE, REPORT_FILE):
        if not (package_dir / f).exists():
            raise ContractMismatch(f"model_package {m.version}: нет файла {f}")
    if expected_feature_set_version is not None:
        check_feature_set_version(m.feature_set_version, expected_feature_set_version, f"model_package {m.version}")
    return m


def write_calibrator(package_dir: Path, calibrator: Calibrator) -> None:
    write_json(Path(package_dir) / CALIBRATOR_FILE, calibrator)


def read_calibrator(package_dir: Path) -> Calibrator:
    return read_json(Path(package_dir) / CALIBRATOR_FILE, Calibrator, MODEL_PACKAGE_SCHEMA_VERSION, "calibrator")


def write_training_report(package_dir: Path, report: TrainingReport) -> None:
    write_json(Path(package_dir) / REPORT_FILE, report)


def read_training_report(package_dir: Path) -> TrainingReport:
    return read_json(Path(package_dir) / REPORT_FILE, TrainingReport, MODEL_PACKAGE_SCHEMA_VERSION, "training_report")


# ===========================================================================
# 4. Конфигурация решений
# ===========================================================================


class Budgets(_Artifact):
    challenge_or_above: Annotated[float, Field(ge=0, le=1)]
    """Доля честных платежей сегмента с CHALLENGE и выше."""
    cooling_off_or_above: Annotated[float, Field(ge=0, le=1)]
    """Доля честных платежей сегмента с COOLING_OFF и выше."""
    hold_cases_per_day: Annotated[float, Field(ge=0)]
    """Ёмкость аналитиков: HOLD в день."""


class Threshold(_Artifact):
    min: Annotated[float, Field(ge=0, le=1)]
    action: PaymentAction


class SegmentMatch(_Artifact):
    customer_types: list[CustomerType]
    protection_modes: list[ProtectionMode]


class SegmentPolicy(_Artifact):
    name: str
    """retail_payment | retail_enhanced | sme_payment"""
    match: SegmentMatch
    budgets: Budgets
    thresholds: list[Threshold]
    """По убыванию min; последний — {min: 0, action: ALLOW}. Решение = первый порог с risk_score >= min."""
    materiality_min_amount_eur: float
    """Ниже: решение не выше WARN (кроме MaterialityExceptions)."""
    cooling_off_hours: int
    notify_trusted_contact_from: PaymentAction = PaymentAction.COOLING_OFF

    @model_validator(mode="after")
    def _ordered(self) -> "SegmentPolicy":
        mins = [t.min for t in self.thresholds]
        if mins != sorted(mins, reverse=True) or not mins or mins[-1] != 0.0:
            raise ValueError(f"{self.name}: thresholds должны идти по убыванию min и заканчиваться min=0")
        return self


class MaterialityExceptions(_Artifact):
    """Когда потолок существенности не действует (models-and-features.md, слой решений, п. 3)."""

    institution_types: list[InstitutionType] = Field(
        default_factory=lambda: [InstitutionType.CRYPTO_VASP, InstitutionType.EMI]
    )
    foreign_payee: bool = True
    payee_mule_score_min: float = 0.5


class WatchlistRule(_Artifact):
    action: PaymentAction = PaymentAction.HOLD
    established_payee_action: PaymentAction = PaymentAction.COOLING_OFF
    """Давний получатель, счёт BoC, сумма ниже порога существенности."""


class AnswerOption(_Artifact):
    code: str
    alarming: bool = False
    """В YAML системного дизайна помечен «!»: тревожный ответ → ESCALATED и HOLD."""


class Question(_Artifact):
    question_id: str
    text: str
    answer_type: Literal["single_choice"] = "single_choice"
    answers: list[AnswerOption]


class ChallengePolicy(_Artifact):
    answers_can_lower: Literal[False] = False
    expires_after_minutes: int = 30
    alarming_answer_action: PaymentAction = PaymentAction.HOLD
    flows: dict[FlowId, list[Question]]
    scam_type_flows: dict[ScamType, FlowId]
    """Класс модели 2 → сценарий; PURCHASE и OTHER → general_scam."""
    default_flow: FlowId = FlowId.GENERAL_SCAM


class AccountThreshold(_Artifact):
    min: Annotated[float, Field(ge=0, le=1)]
    action: AccountAction


class AccountPolicy(_Artifact):
    thresholds: list[AccountThreshold]
    """По убыванию min. mule_score ниже последнего — без действия."""
    alerts_per_day: float = 20
    dismissed_suppress_days: int = 30


class ThresholdFitSegment(_Artifact):
    segment: str
    honest_payments: int
    challenge_or_above_share: float
    cooling_off_or_above_share: float
    hold_per_day: float
    saved_eur: float | None = None
    fraud_payments: int | None = None
    unreachable_budgets: list[str] = Field(default_factory=list)
    """Бюджеты сегмента (имена полей Budgets), которые на истории не выполняются ни при
    каком пороге: доля/число по итоговым решениям выше бюджета (1.1)."""


class ThresholdFitReport(_Artifact):
    fitted_at: AwareDatetime
    feature_table_id: str
    segments: list[ThresholdFitSegment]
    warnings: list[str] = Field(default_factory=list)
    """Понятные предупреждения подбора: недостижимый бюджет и т. п. (1.1)."""


class DecisionConfig(_Artifact):
    """config/decision/<version>.json — бюджеты, пороги, правила, holdout, сценарии вопросов."""

    schema_version: str = DECISION_CONFIG_SCHEMA_VERSION
    version: str
    """dc-NNNN"""
    created_at: AwareDatetime
    status: ConfigStatus = ConfigStatus.DRAFT
    mode: DecisionMode = DecisionMode.LIVE
    """Режим конфигурации; запрос его не снимает (PaymentRequest.mode=SHADOW может только понизить до SHADOW)."""
    models: ModelVersions
    """Пороги действуют только с этими версиями моделей."""
    holdout_share: Annotated[float, Field(ge=0, le=1)] = 0.01
    segments: list[SegmentPolicy]
    """Порядок важен: берётся первый подходящий сегмент."""
    own_account_action: PaymentAction = PaymentAction.ALLOW
    materiality_exceptions: MaterialityExceptions = Field(default_factory=MaterialityExceptions)
    watchlist: WatchlistRule = Field(default_factory=WatchlistRule)
    challenge: ChallengePolicy
    account_policy: AccountPolicy
    based_on: str | None = None
    """Версия конфигурации, из которой собран черновик."""
    fit_report: ThresholdFitReport | None = None


def check_config_models(config: DecisionConfig, loaded: ModelVersions) -> None:
    """Конфигурация решений называет версии моделей. Несовпадение → ContractMismatch."""
    if config.models != loaded:
        raise ContractMismatch(
            f"decision_config {config.version}: рассчитана на {config.models.as_dict()}, "
            f"загружены {loaded.as_dict()}"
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
    """Платёж в holdout: исполняются только жёсткие правила, оценка модели только пишется."""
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
    if isinstance(request, LoggedPaymentRequest) and iban is None:
        return request
    if iban:
        raw.update(
            creditor_iban_hash=hash_iban(iban, iban_hash_key),
            creditor_country=iban_country(iban),
            creditor_bank_code=iban_bank_code(iban),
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
    """Строка метки (data-spec.md, «Метки»; тело POST /v1/labels)."""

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
            raise ValueError(f"label {self.label!r} недопустима для {self.subject_type}")
        if self.known_at < self.event_time:
            raise ValueError("known_at раньше event_time")
        return self


class LabelBatch(_Artifact):
    """Обёртка для JSON-схемы и для POST /v1/labels пакетом."""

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
