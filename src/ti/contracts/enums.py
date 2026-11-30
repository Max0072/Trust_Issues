"""Перечисления общего словаря. Значения совпадают с docs/spec/data-spec.md."""

from __future__ import annotations

from enum import StrEnum


class _Ordered(StrEnum):
    """Перечисление с порядком: порядок объявления = порядок строгости."""

    @property
    def rank(self) -> int:
        return list(type(self)).index(self)

    def at_least(self, other: "_Ordered") -> bool:
        """self не мягче other (например, decision.at_least(PaymentAction.COOLING_OFF))."""
        return self.rank >= other.rank

    @classmethod
    def max(cls, *items: "_Ordered"):
        """Самое строгое из переданных значений."""
        return max(items, key=lambda a: a.rank)

    @classmethod
    def min(cls, *items: "_Ordered"):
        """Самое мягкое из переданных значений."""
        return min(items, key=lambda a: a.rank)


# --- Действия ---------------------------------------------------------------


class PaymentAction(_Ordered):
    """Решение по платежу. Порядок: ALLOW < WARN < CHALLENGE < COOLING_OFF < HOLD."""

    ALLOW = "ALLOW"
    WARN = "WARN"
    CHALLENGE = "CHALLENGE"
    COOLING_OFF = "COOLING_OFF"
    HOLD = "HOLD"


class AccountAction(_Ordered):
    """Рекомендация по счёту-дропу. Порядок: MONITOR < HOLD_INBOUND < RESTRICT_OUTBOUND < FREEZE_AND_REPORT."""

    MONITOR = "MONITOR"
    HOLD_INBOUND = "HOLD_INBOUND"
    RESTRICT_OUTBOUND = "RESTRICT_OUTBOUND"
    FREEZE_AND_REPORT = "FREEZE_AND_REPORT"


class OverrideCode(StrEnum):
    """Какое правило на фактах слоя решений изменило решение по порогам (поле Decision.override)."""

    OWN_ACCOUNT = "OWN_ACCOUNT"  # перевод на собственный счёт → ALLOW
    MATERIALITY_CAP = "MATERIALITY_CAP"  # сумма ниже порога существенности → не выше WARN
    PAYEE_ON_WATCHLIST = "PAYEE_ON_WATCHLIST"  # получатель в watchlist → HOLD
    WATCHLIST_ESTABLISHED_PAYEE = "WATCHLIST_ESTABLISHED_PAYEE"  # давний получатель в watchlist → COOLING_OFF
    HOLDOUT = "HOLDOUT"  # платёж в holdout: действуют только правила на фактах
    CUSTOMER_ANSWER = "CUSTOMER_ANSWER"  # тревожный ответ клиента повысил решение


# --- Метки и схемы ----------------------------------------------------------


class SubjectType(StrEnum):
    PAYMENT = "PAYMENT"
    ACCOUNT = "ACCOUNT"


class PaymentLabel(StrEnum):
    FRAUD = "FRAUD"
    PROBABLE_FRAUD = "PROBABLE_FRAUD"
    HONEST = "HONEST"
    UNKNOWN = "UNKNOWN"
    FALSE_CLAIM = "FALSE_CLAIM"
    ATO = "ATO"
    DISPUTE = "DISPUTE"
    FRAUD_OTHER = "FRAUD_OTHER"


class AccountLabel(StrEnum):
    MULE = "MULE"
    NOT_MULE = "NOT_MULE"


class LabelSource(StrEnum):
    CUSTOMER_COMPLAINT = "CUSTOMER_COMPLAINT"
    ANALYST = "ANALYST"
    AML = "AML"
    MATURATION = "MATURATION"
    SERVING_EXPORT = "SERVING_EXPORT"
    """Set by the feedback rules of ``ti datasets export-serving``: UNKNOWN for a payment the rules keep out
    of training (it blocks maturation at commit), or PROBABLE_FRAUD for a cancellation after a warning
    when the policy asks for it."""


class CancelledAfterWarning(StrEnum):
    """What a customer's cancellation after a warning or pause becomes in training data (export-serving)."""

    EXCLUDE = "EXCLUDE"
    """Default: out of training unless an operator or the customer confirms fraud later."""
    PROBABLE_FRAUD = "PROBABLE_FRAUD"
    """PROBABLE_FRAUD: evidence, not ground truth; model 1 uses it only with include_probable_fraud."""


class ScamType(StrEnum):
    """Классы модели 2 (scam_type)."""

    SAFE_ACCOUNT = "SAFE_ACCOUNT"
    INVESTMENT = "INVESTMENT"
    ROMANCE = "ROMANCE"
    INVOICE = "INVOICE"
    PURCHASE = "PURCHASE"
    OTHER = "OTHER"


class ScamTypeGuess(StrEnum):
    """Поле Decision.scam_type_guess: классы модели 2 плюс UNKNOWN (модель 2 не вызывалась)."""

    SAFE_ACCOUNT = "SAFE_ACCOUNT"
    INVESTMENT = "INVESTMENT"
    ROMANCE = "ROMANCE"
    INVOICE = "INVOICE"
    PURCHASE = "PURCHASE"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class FraudLabel(StrEnum):
    """Transaction.fraud_label — разметка синтетики, сервис её не видит."""

    LEGIT = "LEGIT"
    FRAUD_SAFE_ACCOUNT = "FRAUD_SAFE_ACCOUNT"
    FRAUD_INVESTMENT = "FRAUD_INVESTMENT"
    FRAUD_ROMANCE = "FRAUD_ROMANCE"
    FRAUD_INVOICE = "FRAUD_INVOICE"
    FRAUD_OTHER = "FRAUD_OTHER"


# --- Модели и режимы --------------------------------------------------------


class ModelName(StrEnum):
    FRAUD = "fraud"  # модель 1
    SCAM_TYPE = "scam_type"  # модель 2
    MULE = "mule"  # модель 3


class ModelStatus(_Ordered):
    """Статус версии модели в реестре. RETIRED — прошлая рабочая версия."""

    CANDIDATE = "CANDIDATE"
    CHALLENGER = "CHALLENGER"
    CHAMPION = "CHAMPION"
    RETIRED = "RETIRED"


class ModelTask(StrEnum):
    BINARY = "BINARY"
    MULTICLASS = "MULTICLASS"


class DecisionMode(StrEnum):
    LIVE = "LIVE"
    SHADOW = "SHADOW"


class ConfigStatus(StrEnum):
    DRAFT = "DRAFT"  # черновик порогов под новую модель, ждёт одобрения
    PUBLISHED = "PUBLISHED"


class DatasetStatus(StrEnum):
    COMMITTED = "COMMITTED"
    REJECTED = "REJECTED"


class DatasetPurpose(StrEnum):
    """Назначение версии датасета (контур данных). Контуры независимы и друг друга не видят: одни и те же
    данные для обоих загружаются дважды (так делает ``ti bootstrap``)."""

    TRAINING = "TRAINING"
    """Только обучение, подбор порогов, мониторинг и автопереобучение; в историю движка решений не идёт."""
    SERVING = "SERVING"
    """Только история движка решений (онлайн-признаки, получатели, устройства, граф счетов, оценки модели 3
    для этих счетов); в обучение, пороги и мониторинг не идёт."""


class TrainingRunStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class TrainingStep(StrEnum):
    """Шаги запуска обучения в порядке выполнения (слой сборки, ``run_training``)."""

    ACCOUNT_FEATURES = "ACCOUNT_FEATURES"
    """Таблица признаков счетов."""
    PAYMENT_FEATURES = "PAYMENT_FEATURES"
    """Таблица признаков платежей."""
    MULE = "MULE"
    """Обучение модели 3 (mule)."""
    MULE_SCORES = "MULE_SCORES"
    """Оценка счетов out-of-fold моделями 3 и подстановка mule_score в таблицу платежей."""
    FRAUD = "FRAUD"
    """Обучение модели 1 (fraud)."""
    SCAM_TYPE = "SCAM_TYPE"
    """Обучение модели 2 (scam_type)."""
    THRESHOLDS = "THRESHOLDS"
    """Черновик порогов из бюджетов."""
    CONTROL_CASES = "CONTROL_CASES"
    """Контрольные случаи."""
    REPORT = "REPORT"
    """Отчёты моделей: контрольные случаи, предупреждения запуска."""


TRAINING_STEPS: tuple[TrainingStep, ...] = tuple(TrainingStep)
"""Все шаги по порядку; номер шага — позиция + 1."""
MODEL_TRAINING_STEPS: frozenset[TrainingStep] = frozenset(
    {TrainingStep.MULE, TrainingStep.MULE_SCORES, TrainingStep.FRAUD, TrainingStep.SCAM_TYPE}
)
"""Шаги, на которых обучается CatBoost: только у них есть итерации и ``eta_seconds``."""


class DatasetCommitStatus(StrEnum):
    """Состояние загрузки (GET /v1/training|serving/datasets/{upload_id})."""

    UPLOADING = "UPLOADING"
    """Загрузка открыта, commit не запускался."""
    COMMITTING = "COMMITTING"
    """Идёт проверка и запись версии датасета."""
    COMMITTED = "COMMITTED"
    FAILED = "FAILED"
    """Отклонена проверками или прервана."""


class MuleAlertStatus(StrEnum):
    OPEN = "OPEN"
    CONFIRMED = "CONFIRMED"
    DISMISSED = "DISMISSED"


class DecisionEventType(StrEnum):
    DECISION = "DECISION"
    CHALLENGE_ANSWERED = "CHALLENGE_ANSWERED"


# --- Сущности загрузки ------------------------------------------------------


class CustomerType(StrEnum):
    RETAIL = "RETAIL"
    SME = "SME"
    CORPORATE = "CORPORATE"


class KycRiskRating(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class EmploymentStatus(StrEnum):
    EMPLOYED = "EMPLOYED"
    SELF_EMPLOYED = "SELF_EMPLOYED"
    RETIRED = "RETIRED"
    STUDENT = "STUDENT"
    UNEMPLOYED = "UNEMPLOYED"


class IncomeBand(_Ordered):
    """Месячный доход. Признак income_band — rank (0..3); верхняя граница — INCOME_BAND_UPPER_EUR."""

    LT_1000 = "<1000"
    B_1000_2500 = "1000-2500"
    B_2500_5000 = "2500-5000"
    GE_5000 = "5000+"


# Верхняя граница месячного дохода для amount_vs_income и turnover_30d_vs_income.
# У 5000+ границы нет; берём 10000 как условную (решение фазы 1, см. docs/MODULES.md).
INCOME_BAND_UPPER_EUR: dict[IncomeBand, float] = {
    IncomeBand.LT_1000: 1000.0,
    IncomeBand.B_1000_2500: 2500.0,
    IncomeBand.B_2500_5000: 5000.0,
    IncomeBand.GE_5000: 10000.0,
}


class Channel(StrEnum):
    BRANCH = "BRANCH"
    MOBILE = "MOBILE"
    WEB = "WEB"


class ProtectionMode(StrEnum):
    STANDARD = "STANDARD"
    ENHANCED = "ENHANCED"


class AccountType(StrEnum):
    CURRENT = "CURRENT"
    SAVINGS = "SAVINGS"
    DEPOSIT = "DEPOSIT"
    BUSINESS = "BUSINESS"
    LOAN = "LOAN"
    CARD = "CARD"  # карточный счёт (в песочнице BoC — часто без IBAN); для признаков — как текущий


class Platform(StrEnum):
    IOS = "IOS"
    ANDROID = "ANDROID"
    WEB = "WEB"


class InstitutionType(StrEnum):
    BANK = "BANK"
    NEOBANK = "NEOBANK"
    EMI = "EMI"
    CRYPTO_VASP = "CRYPTO_VASP"
    UNKNOWN = "UNKNOWN"


class PayeeNameType(StrEnum):
    PERSON = "PERSON"
    COMPANY = "COMPANY"
    UNKNOWN = "UNKNOWN"


class Direction(StrEnum):
    DEBIT = "DEBIT"
    CREDIT = "CREDIT"


class PaymentType(StrEnum):
    SEPA_CT = "SEPA_CT"
    SEPA_INSTANT = "SEPA_INSTANT"
    INTERNAL = "INTERNAL"
    SWIFT = "SWIFT"
    CARD = "CARD"  # только в transactions; в PaymentRequest не используется


class TransactionCategory(StrEnum):
    UTILITIES = "UTILITIES"
    GROCERIES = "GROCERIES"
    SALARY = "SALARY"
    PENSION = "PENSION"
    RENT = "RENT"
    TRANSFER = "TRANSFER"
    SUPPLIER = "SUPPLIER"
    OTHER = "OTHER"
    OWN_TRANSFER = "OWN_TRANSFER"
    LOAN_DISBURSEMENT = "LOAN_DISBURSEMENT"
    CASH_WITHDRAWAL = "CASH_WITHDRAWAL"


class VopResult(StrEnum):
    MATCH = "MATCH"
    CLOSE_MATCH = "CLOSE_MATCH"
    NO_MATCH = "NO_MATCH"
    NOT_AVAILABLE = "NOT_AVAILABLE"


class PaymentOutcome(StrEnum):
    """Необязательная колонка payments.outcome: что стало с поручением."""

    EXECUTED = "EXECUTED"
    CANCELLED_BY_CUSTOMER = "CANCELLED_BY_CUSTOMER"
    HELD = "HELD"
    REJECTED = "REJECTED"


class FlowId(StrEnum):
    SAFE_ACCOUNT_SCAM = "safe_account_scam"
    INVESTMENT_SCAM = "investment_scam"
    ROMANCE_SCAM = "romance_scam"
    INVOICE_CHANGE = "invoice_change"
    GENERAL_SCAM = "general_scam"


class ChallengeOutcome(StrEnum):
    PROCEED = "PROCEED"
    CANCELLED_BY_CUSTOMER = "CANCELLED_BY_CUSTOMER"
    ESCALATED = "ESCALATED"
    EXPIRED = "EXPIRED"


class CheckSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
