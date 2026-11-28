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
    challenge_or_above: Annotated[float, Field(ge=0, le=1, description=(
        "Бюджет вопросов — Какую долю честных платежей сегмента можно остановить вопросами (CHALLENGE) "
        "или строже. Больше — модель вмешивается чаще и ловит больше мошенничества, но больше честных "
        "клиентов видят вопросы; меньше — меньше трения, но больше пропусков. Пороги пересчитываются из бюджета."
        "\n[en] Challenge budget — Share of honest payments in the segment that may get CHALLENGE or stricter. "
        "Higher catches more fraud but bothers more honest customers; lower means less friction and more misses. "
        "Thresholds are refitted from the budget."))]
    """Доля честных платежей сегмента с CHALLENGE и выше."""
    cooling_off_or_above: Annotated[float, Field(ge=0, le=1, description=(
        "Бюджет пауз — Какую долю честных платежей сегмента можно поставить на паузу (COOLING_OFF) или "
        "задержать. Не больше бюджета вопросов. Больше — больше пауз у честных клиентов; меньше — паузы только "
        "в самых рискованных случаях, остальное уходит в вопросы."
        "\n[en] Pause budget — Share of honest payments in the segment that may get COOLING_OFF or HOLD. "
        "Not above the challenge budget. Higher means more pauses for honest customers; lower keeps pauses "
        "for the riskiest payments only."))]
    """Доля честных платежей сегмента с COOLING_OFF и выше."""
    hold_cases_per_day: Annotated[float, Field(ge=0, description=(
        "Кейсов HOLD в день — Сколько задержанных платежей в день аналитики успевают разобрать. Больше — "
        "больше платежей задерживается до решения аналитика; меньше — HOLD только при очень высоком риске."
        "\n[en] HOLD cases per day — How many held payments per day analysts can review. Higher holds more "
        "payments for an analyst; lower keeps HOLD for very high risk only."))]
    """Ёмкость аналитиков: HOLD в день."""


class Threshold(_Artifact):
    min: Annotated[float, Field(ge=0, le=1, description=(
        "Нижняя граница оценки — С какой оценки риска (вероятности мошенничества) действует это действие."
        "\n[en] Score floor — From which risk score (fraud probability) this action applies."))]
    action: PaymentAction = Field(description=(
        "Действие — Что делать с платежом, чья оценка не ниже границы."
        "\n[en] Action — What to do with a payment whose score is at or above the floor."))


class SegmentMatch(_Artifact):
    customer_types: list[CustomerType] = Field(description=(
        "Типы клиентов — Какие типы клиентов попадают в сегмент."
        "\n[en] Customer types — Which customer types belong to the segment."))
    protection_modes: list[ProtectionMode] = Field(description=(
        "Режимы защиты — Какие режимы защиты клиента (обычный, усиленный) попадают в сегмент."
        "\n[en] Protection modes — Which customer protection modes (standard, enhanced) belong to the segment."))


class SegmentPolicy(_Artifact):
    name: str = Field(description=(
        "Имя сегмента — Название группы платежей со своими порогами и бюджетами; по нему адресуются настройки "
        "сегмента. Менять нельзя."
        "\n[en] Segment name — Name of the payment group with its own thresholds and budgets; segment settings "
        "are addressed by it. Read-only."))
    """retail_payment | retail_enhanced | sme_payment"""
    match: SegmentMatch = Field(description=(
        "Кто в сегменте — Тип клиента и режим защиты, по которым платёж попадает в сегмент. Берётся первый "
        "подходящий сегмент по порядку."
        "\n[en] Segment match — Customer type and protection mode that put a payment into the segment. "
        "The first matching segment wins."))
    budgets: Budgets = Field(description=(
        "Бюджеты трения — Сколько честных платежей сегмента можно беспокоить; из них подбираются пороги."
        "\n[en] Friction budgets — How many honest payments of the segment may be interrupted; thresholds are "
        "fitted from them."))
    thresholds: list[Threshold] = Field(description=(
        "Пороги — Лестница «оценка риска → действие» по убыванию границы; последняя ступень — граница 0. "
        "Решение = первая ступень, чья граница не выше оценки. Выше границы — реже вмешательство; ниже — чаще. "
        "Привязаны к шкале текущей модели fraud; обычно подбираются из бюджетов, ручная правка помечается."
        "\n[en] Thresholds — Ladder 'risk score → action', floors descending, the last floor is 0. The first "
        "step whose floor is at or below the score decides. Higher floors mean fewer interventions; lower mean "
        "more. Tied to the current fraud model scale; usually fitted from budgets, manual edits are flagged."))
    """По убыванию min; последний — {min: 0, action: ALLOW}. Решение = первый порог с risk_score >= min."""
    materiality_min_amount_eur: float = Field(description=(
        "Порог существенности — Ниже этой суммы решение не строже предупреждения (WARN), если нет исключений "
        "(крипто/EMI, зарубеж, подозрительный получатель). Больше — меньше пауз и вопросов на мелких суммах; "
        "меньше — строже к небольшим платежам."
        "\n[en] Materiality floor — Below this amount the decision is at most WARN unless an exception applies "
        "(crypto/EMI, foreign payee, suspicious payee). Higher means fewer pauses on small amounts; lower is "
        "stricter on small payments."))
    """Ниже: решение не выше WARN (кроме MaterialityExceptions)."""
    cooling_off_hours: int = Field(description=(
        "Длительность паузы — Сколько часов платёж на паузе (COOLING_OFF) ждёт, прежде чем клиент сможет его "
        "подтвердить. Больше — у жертвы больше времени опомниться, но честный клиент ждёт дольше; меньше — "
        "быстрее для честных, меньше защиты."
        "\n[en] Pause length — Hours a COOLING_OFF payment waits before the customer can confirm it. Longer "
        "gives a victim more time to reconsider but delays honest customers; shorter is faster, less protective."))
    notify_trusted_contact_from: PaymentAction = Field(PaymentAction.COOLING_OFF, description=(
        "Уведомлять доверенное лицо с — С какого действия сообщать доверенному лицу клиента (если оно указано). "
        "Строже — уведомления реже; мягче — чаще."
        "\n[en] Notify trusted contact from — From which action the customer's trusted contact (if any) is "
        "notified. Stricter action means fewer notifications; milder means more."))

    @model_validator(mode="after")
    def _ordered(self) -> "SegmentPolicy":
        mins = [t.min for t in self.thresholds]
        if mins != sorted(mins, reverse=True) or not mins or mins[-1] != 0.0:
            raise ValueError(f"{self.name}: thresholds должны идти по убыванию min и заканчиваться min=0")
        return self


class MaterialityExceptions(_Artifact):
    """Когда потолок существенности не действует (models-and-features.md, слой решений, п. 3)."""

    institution_types: list[InstitutionType] = Field(
        default_factory=lambda: [InstitutionType.CRYPTO_VASP, InstitutionType.EMI], description=(
            "Институты без потолка — Платежи в эти типы учреждений (крипто-провайдеры, EMI) проверяются по "
            "полной лестнице при любой сумме. Добавить тип — строже к нему; убрать — мелкие платежи туда не "
            "строже WARN."
            "\n[en] Institutions without cap — Payments to these institution types (crypto, EMI) get the full "
            "ladder at any amount. Adding a type is stricter for it; removing caps small payments at WARN."))
    foreign_payee: bool = Field(True, description=(
        "Зарубежный получатель без потолка — Включено: платежи получателю в другой стране проверяются по полной "
        "лестнице при любой сумме. Выключено — мелкие зарубежные платежи не строже WARN."
        "\n[en] Foreign payee without cap — On: payments to a payee in another country get the full ladder at "
        "any amount. Off: small foreign payments are capped at WARN."))
    payee_mule_score_min: float = Field(0.5, description=(
        "Подозрительный получатель без потолка — С какой оценки «счёт-дроп» (модель 3) у получателя потолок "
        "существенности не действует. Меньше — строже к мелким платежам на сомнительные счета; больше — мягче."
        "\n[en] Suspicious payee without cap — From which payee mule score (model 3) the materiality cap no "
        "longer applies. Lower is stricter on small payments to doubtful accounts; higher is milder."))


class WatchlistRule(_Artifact):
    action: PaymentAction = Field(PaymentAction.HOLD, description=(
        "Действие по watchlist — Что делать с платежом получателю из watchlist (подтверждённый дроп, внешний "
        "список) при любой сумме. Итог — строжайшее из этого и решения по порогам."
        "\n[en] Watchlist action — What to do with a payment to a watchlisted payee (confirmed mule, external "
        "list) at any amount. The result is the stricter of this and the threshold decision."))
    established_payee_action: PaymentAction = Field(PaymentAction.COOLING_OFF, description=(
        "Давний получатель из watchlist — Мягче для привычного получателя: счёт в нашем банке, платили до "
        "алерта, сумма ниже порога существенности. Строже — меньше риска, больше трения у постоянных платежей."
        "\n[en] Established watchlisted payee — Milder action for a familiar payee: account in our bank, paid "
        "before the alert, amount below materiality. Stricter means less risk, more friction on regular payments."))
    """Давний получатель, счёт BoC, сумма ниже порога существенности."""


class AnswerOption(_Artifact):
    code: str = Field(description=(
        "Код ответа — Вариант ответа, который видит и выбирает клиент."
        "\n[en] Answer code — Answer option shown to and chosen by the customer."))
    alarming: bool = Field(False, description=(
        "Тревожный ответ — Такой ответ повышает решение до действия для тревожных ответов (обычно HOLD)."
        "\n[en] Alarming answer — This answer raises the decision to the alarming-answer action (usually HOLD)."))
    """В YAML системного дизайна помечен «!»: тревожный ответ → ESCALATED и HOLD."""


class Question(_Artifact):
    question_id: str = Field(description=(
        "Код вопроса — Постоянный идентификатор вопроса в ответах клиента."
        "\n[en] Question id — Stable id of the question in customer answers."))
    text: str = Field(description=(
        "Текст вопроса — Что видит клиент."
        "\n[en] Question text — What the customer sees."))
    answer_type: Literal["single_choice"] = Field("single_choice", description=(
        "Тип ответа — Сейчас только выбор одного варианта."
        "\n[en] Answer type — Single choice only for now."))
    answers: list[AnswerOption] = Field(description=(
        "Варианты ответа — Список вариантов; тревожные помечены."
        "\n[en] Answer options — List of options; alarming ones are flagged."))


class ChallengePolicy(_Artifact):
    answers_can_lower: Literal[False] = Field(False, description=(
        "Ответы понижают решение — Всегда нет: ответы клиента могут только повысить решение (мошенники учат "
        "жертв правильным ответам). Менять нельзя."
        "\n[en] Answers can lower — Always false: customer answers can only raise the decision (fraudsters coach "
        "victims). Read-only."))
    expires_after_minutes: int = Field(30, description=(
        "Срок ответа — Сколько минут клиент может отвечать на вопросы; без ответа платёж отменяется. Больше — "
        "удобнее клиенту; меньше — платёж дольше не висит."
        "\n[en] Answer deadline — Minutes the customer has to answer; without answers the payment is cancelled. "
        "Longer is more convenient; shorter keeps payments from hanging."))
    alarming_answer_action: PaymentAction = Field(PaymentAction.HOLD, description=(
        "Действие при тревожном ответе — До чего повышается решение, если клиент выбрал тревожный ответ."
        "\n[en] Alarming answer action — What the decision is raised to when the customer picks an alarming answer."))
    flows: dict[FlowId, list[Question]] = Field(description=(
        "Сценарии вопросов — Наборы вопросов по типу схемы (романтика, «безопасный счёт», инвестиции…)."
        "\n[en] Question flows — Question sets per scam type (romance, safe account, investment…)."))
    scam_type_flows: dict[ScamType, FlowId] = Field(description=(
        "Тип схемы → сценарий — Какой сценарий вопросов показывать для типа схемы, который назвала модель 2."
        "\n[en] Scam type → flow — Which question flow to show for the scam type predicted by model 2."))
    """Класс модели 2 → сценарий; PURCHASE и OTHER → general_scam."""
    default_flow: FlowId = Field(FlowId.GENERAL_SCAM, description=(
        "Сценарий по умолчанию — Сценарий, если тип схемы неизвестен или модели 2 нет."
        "\n[en] Default flow — Flow used when the scam type is unknown or model 2 is unavailable."))


class AccountThreshold(_Artifact):
    min: Annotated[float, Field(ge=0, le=1, description=(
        "Нижняя граница оценки дропа — С какой оценки «счёт-дроп» действует это действие."
        "\n[en] Mule score floor — From which mule score this action applies."))]
    action: AccountAction = Field(description=(
        "Действие по счёту — Что предложить аналитику для счёта (наблюдение, задержка входящих, ограничение, "
        "заморозка)."
        "\n[en] Account action — What to suggest to the analyst (monitor, hold inbound, restrict, freeze)."))


class AccountPolicy(_Artifact):
    thresholds: list[AccountThreshold] = Field(description=(
        "Пороги по счетам-дропам — Лестница «оценка модели 3 → действие по счёту» по убыванию границы; ниже "
        "последней — без действия. Ниже границы — больше алертов; выше — меньше. Ограничение счёта — только "
        "решением аналитика."
        "\n[en] Mule thresholds — Ladder 'model 3 score → account action', floors descending; below the last — "
        "no action. Lower floors mean more alerts; higher mean fewer. Restrictions need an analyst decision."))
    """По убыванию min. mule_score ниже последнего — без действия."""
    alerts_per_day: float = Field(20, description=(
        "Алертов по счетам в день — Ёмкость аналитиков на алерты по дропам. Больше — больше алертов в очереди; "
        "меньше — только самые подозрительные."
        "\n[en] Mule alerts per day — Analyst capacity for mule alerts. Higher queues more alerts; lower keeps "
        "only the most suspicious."))
    dismissed_suppress_days: int = Field(30, description=(
        "Тишина после отклонения — Сколько дней после отклонённого алерта счёт не поднимается выше наблюдения "
        "(пока нет новой жалобы или общего устройства). Больше — меньше повторов; меньше — быстрее повторный алерт."
        "\n[en] Quiet period after dismissal — Days after a dismissed alert during which the account stays at "
        "most at MONITOR (unless a new complaint or shared device). Longer means fewer repeats."))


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

    schema_version: str = Field(DECISION_CONFIG_SCHEMA_VERSION, description=(
        "Версия схемы — Версия формата файла конфигурации. Служебное."
        "\n[en] Schema version — Version of the config file format. Internal."))
    version: str = Field(description=(
        "Версия конфигурации — Номер dc-NNNN; выдаёт сервис, каждая правка — новая версия."
        "\n[en] Config version — dc-NNNN number issued by the service; every change is a new version."))
    """dc-NNNN"""
    created_at: AwareDatetime = Field(description=(
        "Создана — Когда создана версия."
        "\n[en] Created at — When the version was created."))
    status: ConfigStatus = Field(ConfigStatus.DRAFT, description=(
        "Статус — Черновик или действующая. Служебное."
        "\n[en] Status — Draft or active. Internal."))
    mode: DecisionMode = Field(DecisionMode.LIVE, description=(
        "Режим конфигурации — SHADOW: решения считаются и пишутся, но банк применяет ALLOW. Итоговый режим — "
        "SHADOW, если он указан здесь, в режиме сервиса или в запросе."
        "\n[en] Config mode — SHADOW: decisions are computed and logged but the bank applies ALLOW. The final "
        "mode is SHADOW if set here, in the service mode or in the request."))
    """Режим конфигурации; запрос его не снимает (PaymentRequest.mode=SHADOW может только понизить до SHADOW)."""
    models: ModelVersions = Field(description=(
        "Версии моделей — С какими моделями рассчитаны пороги; меняются только выпуском моделей."
        "\n[en] Model versions — Models the thresholds were fitted for; changed only by a model release."))
    """Пороги действуют только с этими версиями моделей."""
    holdout_share: Annotated[float, Field(ge=0, le=1, description=(
        "Контрольная доля — Доля платежей, где действуют только жёсткие правила (свой счёт, watchlist), а "
        "решение модели только пишется в журнал. Даёт честные метки для обучения и оценки. Больше — точнее "
        "оценка, но больше платежей без защиты модели; меньше — наоборот."
        "\n[en] Holdout share — Share of payments where only hard rules (own account, watchlist) apply and the "
        "model decision is only logged. Gives unbiased labels. Higher means better evaluation but more payments "
        "without model protection."))] = 0.01
    segments: list[SegmentPolicy] = Field(description=(
        "Сегменты — Группы платежей со своими бюджетами, порогами, существенностью и паузой. Порядок важен: "
        "берётся первый подходящий."
        "\n[en] Segments — Payment groups with their own budgets, thresholds, materiality and pause. Order "
        "matters: the first match wins."))
    """Порядок важен: берётся первый подходящий сегмент."""
    own_account_action: PaymentAction = Field(PaymentAction.ALLOW, description=(
        "Перевод себе — Действие для перевода на собственный счёт клиента; модель не вызывается."
        "\n[en] Own account transfer — Action for a transfer to the customer's own account; no model call."))
    materiality_exceptions: MaterialityExceptions = Field(default_factory=MaterialityExceptions, description=(
        "Исключения из потолка существенности — Когда мелкий платёж всё равно проверяется по полной лестнице."
        "\n[en] Materiality exceptions — When a small payment still gets the full ladder."))
    watchlist: WatchlistRule = Field(default_factory=WatchlistRule, description=(
        "Правило watchlist — Что делать с платежами получателям из watchlist."
        "\n[en] Watchlist rule — What to do with payments to watchlisted payees."))
    challenge: ChallengePolicy = Field(description=(
        "Вопросы клиенту — Сценарии вопросов, тревожные ответы, срок ответа."
        "\n[en] Customer questions — Question flows, alarming answers, answer deadline."))
    account_policy: AccountPolicy = Field(description=(
        "Счета-дропы — Пороги и ёмкость алертов модели 3."
        "\n[en] Mule accounts — Model 3 thresholds and alert capacity."))
    based_on: str | None = Field(None, description=(
        "Основана на — Из какой версии получена эта."
        "\n[en] Based on — Which version this one was derived from."))
    """Версия конфигурации, из которой собран черновик."""
    fit_report: ThresholdFitReport | None = Field(None, description=(
        "Отчёт подбора — Итог подбора или симуляции порогов на истории: доли вмешательств, HOLD в день, "
        "спасённые евро, недостижимые бюджеты. Служебное."
        "\n[en] Fit report — Result of threshold fitting or simulation on history: intervention shares, HOLD per "
        "day, saved euros, unreachable budgets. Internal."))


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
