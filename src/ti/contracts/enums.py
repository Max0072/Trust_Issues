"""Enumerations of the shared vocabulary. Values match docs/spec/data-spec.md."""

from __future__ import annotations

from enum import StrEnum


class _Ordered(StrEnum):
    """An ordered enumeration: declaration order = order of severity."""

    @property
    def rank(self) -> int:
        return list(type(self)).index(self)

    def at_least(self, other: "_Ordered") -> bool:
        """self is not milder than other (for example, decision.at_least(PaymentAction.COOLING_OFF))."""
        return self.rank >= other.rank

    @classmethod
    def max(cls, *items: "_Ordered"):
        """The strictest of the given values."""
        return max(items, key=lambda a: a.rank)

    @classmethod
    def min(cls, *items: "_Ordered"):
        """The mildest of the given values."""
        return min(items, key=lambda a: a.rank)


# --- Actions ----------------------------------------------------------------


class PaymentAction(_Ordered):
    """Decision on a payment. Order: ALLOW < WARN < CHALLENGE < COOLING_OFF < HOLD."""

    ALLOW = "ALLOW"
    WARN = "WARN"
    CHALLENGE = "CHALLENGE"
    COOLING_OFF = "COOLING_OFF"
    HOLD = "HOLD"


class AccountAction(_Ordered):
    """Recommendation for a mule account. Order: MONITOR < HOLD_INBOUND < RESTRICT_OUTBOUND < FREEZE_AND_REPORT."""

    MONITOR = "MONITOR"
    HOLD_INBOUND = "HOLD_INBOUND"
    RESTRICT_OUTBOUND = "RESTRICT_OUTBOUND"
    FREEZE_AND_REPORT = "FREEZE_AND_REPORT"


class OverrideCode(StrEnum):
    """Which fact-based decision layer rule changed the threshold decision (the Decision.override field)."""

    OWN_ACCOUNT = "OWN_ACCOUNT"  # transfer to the customer's own account → ALLOW
    MATERIALITY_CAP = "MATERIALITY_CAP"  # amount below the materiality threshold → no higher than WARN
    PAYEE_ON_WATCHLIST = "PAYEE_ON_WATCHLIST"  # payee on the watchlist → HOLD
    WATCHLIST_ESTABLISHED_PAYEE = "WATCHLIST_ESTABLISHED_PAYEE"  # long-standing payee on the watchlist → COOLING_OFF
    HOLDOUT = "HOLDOUT"  # payment in holdout: only fact-based rules apply
    CUSTOMER_ANSWER = "CUSTOMER_ANSWER"  # a concerning customer answer escalated the decision


# --- Labels and schemes -----------------------------------------------------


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
    """Classes of model 2 (scam_type)."""

    SAFE_ACCOUNT = "SAFE_ACCOUNT"
    INVESTMENT = "INVESTMENT"
    ROMANCE = "ROMANCE"
    INVOICE = "INVOICE"
    PURCHASE = "PURCHASE"
    OTHER = "OTHER"


class ScamTypeGuess(StrEnum):
    """The Decision.scam_type_guess field: the classes of model 2 plus UNKNOWN (model 2 was not called)."""

    SAFE_ACCOUNT = "SAFE_ACCOUNT"
    INVESTMENT = "INVESTMENT"
    ROMANCE = "ROMANCE"
    INVOICE = "INVOICE"
    PURCHASE = "PURCHASE"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


class FraudLabel(StrEnum):
    """Transaction.fraud_label: labelling of the synthetic data; the service does not see it."""

    LEGIT = "LEGIT"
    FRAUD_SAFE_ACCOUNT = "FRAUD_SAFE_ACCOUNT"
    FRAUD_INVESTMENT = "FRAUD_INVESTMENT"
    FRAUD_ROMANCE = "FRAUD_ROMANCE"
    FRAUD_INVOICE = "FRAUD_INVOICE"
    FRAUD_OTHER = "FRAUD_OTHER"


# --- Models and modes -------------------------------------------------------


class ModelName(StrEnum):
    FRAUD = "fraud"  # model 1
    SCAM_TYPE = "scam_type"  # model 2
    MULE = "mule"  # model 3


class ModelStatus(_Ordered):
    """Status of a model version in the registry. RETIRED is a former live version."""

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
    DRAFT = "DRAFT"  # draft thresholds for a new model, awaiting approval
    PUBLISHED = "PUBLISHED"


class DatasetStatus(StrEnum):
    COMMITTED = "COMMITTED"
    REJECTED = "REJECTED"


class DatasetPurpose(StrEnum):
    """Purpose of a dataset version (data circuit). The circuits are independent and do not see each other: the same
    data for both is uploaded twice (this is what ``ti bootstrap`` does)."""

    TRAINING = "TRAINING"
    """Only training, threshold fitting, monitoring and automatic retraining; does not go into the decision engine history."""
    SERVING = "SERVING"
    """Only the decision engine history (online features, payees, devices, the account graph, model 3 scores
    for these accounts); does not go into training, thresholds or monitoring."""


class TrainingRunStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class TrainingStep(StrEnum):
    """Steps of a training run in execution order (assembly layer, ``run_training``)."""

    ACCOUNT_FEATURES = "ACCOUNT_FEATURES"
    """Account feature table."""
    PAYMENT_FEATURES = "PAYMENT_FEATURES"
    """Payment feature table."""
    MULE = "MULE"
    """Training model 3 (mule)."""
    MULE_SCORES = "MULE_SCORES"
    """Scoring accounts with out-of-fold model 3 instances and filling mule_score into the payment table."""
    FRAUD = "FRAUD"
    """Training model 1 (fraud)."""
    SCAM_TYPE = "SCAM_TYPE"
    """Training model 2 (scam_type)."""
    THRESHOLDS = "THRESHOLDS"
    """Draft thresholds from the budgets."""
    CONTROL_CASES = "CONTROL_CASES"
    """Control cases."""
    REPORT = "REPORT"
    """Model reports: control cases, run warnings."""


TRAINING_STEPS: tuple[TrainingStep, ...] = tuple(TrainingStep)
"""All steps in order; the step number is position + 1."""
MODEL_TRAINING_STEPS: frozenset[TrainingStep] = frozenset(
    {TrainingStep.MULE, TrainingStep.MULE_SCORES, TrainingStep.FRAUD, TrainingStep.SCAM_TYPE}
)
"""Steps that train CatBoost: only they have iterations and ``eta_seconds``."""


class DatasetCommitStatus(StrEnum):
    """Upload state (GET /v1/training|serving/datasets/{upload_id})."""

    UPLOADING = "UPLOADING"
    """The upload is open; commit has not been started."""
    COMMITTING = "COMMITTING"
    """The dataset version is being validated and written."""
    COMMITTED = "COMMITTED"
    FAILED = "FAILED"
    """Rejected by the checks or interrupted."""


class MuleAlertStatus(StrEnum):
    OPEN = "OPEN"
    CONFIRMED = "CONFIRMED"
    DISMISSED = "DISMISSED"


class DecisionEventType(StrEnum):
    DECISION = "DECISION"
    CHALLENGE_ANSWERED = "CHALLENGE_ANSWERED"


# --- Upload entities --------------------------------------------------------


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
    """Monthly income. The income_band feature is the rank (0..3); the upper bound is INCOME_BAND_UPPER_EUR."""

    LT_1000 = "<1000"
    B_1000_2500 = "1000-2500"
    B_2500_5000 = "2500-5000"
    GE_5000 = "5000+"


# Upper bound of monthly income for amount_vs_income and turnover_30d_vs_income.
# 5000+ has no bound; we take 10000 as a nominal one (phase 1 decision, see docs/MODULES.md).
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
    CARD = "CARD"  # card account (in the BoC sandbox often without IBAN); treated as a current account for features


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
    CARD = "CARD"  # only in transactions; not used in PaymentRequest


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
    """Optional payments.outcome column: what happened to the payment order."""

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
