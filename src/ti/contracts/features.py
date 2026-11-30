"""Feature registry (models-and-features.md) and feature table columns.

Feature types in the feature table and in the FeatureVector:

* ``number`` — float64, missing = NaN;
* ``bool``   — float64 with values 0.0 / 1.0, missing = NaN ("unknown" ≠ "no");
* ``category`` — string, missing = null. At the CatBoost input null is replaced with
  :data:`CAT_MISSING` (training and models do this identically).

The order of features in the lists is the column order in the table and in the model input.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, computed_field

from ti.contracts.enums import SubjectType
from ti.contracts.reasons import ReasonCode as R

FEATURE_SET_VERSION = "fs-1.3"
"""Feature set version. Changes on any change to the list, meaning or type of a feature.

fs-1.1: supplier features supplier_* and iban_new_for_known_supplier (models 1 and 2); analyst_dismissed_days
removed from the model 3 features (it was computed from NOT_MULE labels, class 0 of its target).

fs-1.2: reported_fraud_count removed from the model 3 features as label leakage: the MULE label is derived
from the same FRAUD complaints against the account, and in real life complaints arrive after the money is cashed out.
The counter remains a service column of the account table (:data:`ACCOUNT_SIGNAL_COLUMNS`) and does not go into the model.

fs-1.3: familiarity with the payee comes from the payment history rather than the payees record. New features
payee_prior_payments_180d and days_since_first_payment_to_payee (only accepted payments known at
that moment: cancelled and rejected ones do not count). payee_is_new = there is neither a past accepted payment
to this IBAN nor an established payee record (older than PAYEE_RECORD_ESTABLISHED_DAYS). device_age_hours is
measured from the earliest of Device.first_seen_at and the customer's past operations from this device."""

CAT_MISSING = "__NA__"
"""Value of a categorical feature for CatBoost when the feature is unknown."""


class FeatureKind(StrEnum):
    NUMBER = "number"
    BOOL = "bool"
    CATEGORY = "category"


class FeatureSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: FeatureKind
    group: str
    reason_code: R | None
    """Reason code that the SHAP contribution is mapped to; None means context, not shown to the customer."""
    description: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def categorical(self) -> bool:
        return self.kind == FeatureKind.CATEGORY


def _f(name: str, kind: str, group: str, code: R | None, description: str) -> FeatureSpec:
    return FeatureSpec(name=name, kind=FeatureKind(kind), group=group, reason_code=code, description=description)


N, BO, C = "number", "bool", "category"

# ---------------------------------------------------------------------------
# Models 1 and 2: payment features
# ---------------------------------------------------------------------------
PAYMENT_FEATURES: tuple[FeatureSpec, ...] = (
    # Payment
    _f("amount_eur_log", N, "payment", R.AMOUNT_X_P95, "log1p(amount in EUR)"),
    _f("amount_x_p95", N, "payment", R.AMOUNT_X_P95, "Amount / p95 of outgoing over 180 days, not blended with the segment"),
    _f("amount_vs_max", N, "payment", R.AMOUNT_X_P95, "Amount / historical maximum outgoing"),
    _f("amount_share_of_balance", N, "payment", R.AMOUNT_X_P95, "Amount / debit account balance at payment time"),
    _f("amount_vs_income", N, "payment", R.AMOUNT_X_P95, "Amount / upper bound of monthly income (INCOME_BAND_UPPER_EUR)"),
    _f("is_round_amount", BO, "payment", None, "Amount is a multiple of 100 EUR"),
    _f("payment_type", C, "payment", R.INSTANT_PAYMENT, "SEPA_INSTANT / SEPA_CT / SWIFT / INTERNAL"),
    _f("currency_differs", BO, "payment", None, "Payment currency differs from account currency"),
    _f("remittance_keywords", C, "payment", R.SUSPICIOUS_REFERENCE,
       "Reference keyword group: INVESTMENT / SAFE_ACCOUNT / COLLATERAL / TAX / NONE"),
    _f("remittance_empty", BO, "payment", R.SUSPICIOUS_REFERENCE, "Reference is empty"),
    _f("remittance_name_mismatch", BO, "payment", R.SUSPICIOUS_REFERENCE, "Reference does not fit the recipient"),
    _f("channel", C, "payment", None, "MOBILE / WEB / BRANCH"),
    _f("channel_unusual", BO, "payment", R.UNUSUAL_BEHAVIOUR, "Channel differs from the customer's primary_channel"),
    _f("hour_vs_usual", N, "payment", R.UNUSUAL_BEHAVIOUR, "Share of the customer's outgoing over 180 days at this hour of day"),
    _f("minutes_since_login", N, "payment", R.UNUSUAL_BEHAVIOUR, "Minutes from session login to payment"),
    # Payee
    _f("payee_is_new", BO, "payee", R.NEW_PAYEE,
       "No past accepted payment by the customer to this IBAN and no payee record older than 7 days"),
    _f("minutes_since_payee_added", N, "payee", R.NEW_PAYEE, "Minutes since Payee.created_at; NaN — no record"),
    _f("payee_prior_payments_60d", N, "payee", R.REPEAT_GROWING_PAYEE, "Customer's payments to this IBAN over 60 days"),
    _f("payee_prior_payments_180d", N, "payee", R.NEW_PAYEE,
       "Customer's accepted payments to this IBAN over 180 days before now (excluding cancelled and rejected)"),
    _f("days_since_first_payment_to_payee", N, "payee", R.NEW_PAYEE,
       "Days since the customer's first accepted payment to this IBAN; NaN if never paid"),
    _f("payee_amount_growth", N, "payee", R.REPEAT_GROWING_PAYEE, "Amount / median of past payments to this IBAN over 180 days; empty if fewer than 3"),
    _f("payee_institution_type", C, "payee", R.CRYPTO_OR_EMI_PAYEE, "BANK / NEOBANK / EMI / CRYPTO_VASP / UNKNOWN: the customer's payee record, else any record of this IBAN, "
       "else the recipient bank type (bank_code) if all its known records are CRYPTO_VASP or all are EMI"),
    _f("payee_bank_code", C, "payee", R.CRYPTO_OR_EMI_PAYEE, "Bank code from IBAN (iban_bank_code)"),
    _f("payee_country", C, "payee", R.FIRST_FOREIGN_TRANSFER, "Recipient IBAN country"),
    _f("payee_country_differs", BO, "payee", R.FIRST_FOREIGN_TRANSFER, "Recipient country differs from residence country"),
    _f("first_foreign_180d", BO, "payee", R.FIRST_FOREIGN_TRANSFER, "First foreign transfer in 180 days"),
    _f("vop_result", C, "payee", R.VOP_MISMATCH_OVERRIDDEN, "MATCH / CLOSE_MATCH / NO_MATCH / NOT_AVAILABLE"),
    _f("vop_overridden", BO, "payee", R.VOP_MISMATCH_OVERRIDDEN, "Customer confirmed the transfer despite the mismatch"),
    _f("payee_name_type", C, "payee", None, "PERSON / COMPANY / UNKNOWN"),
    _f("payee_boc_senders_7d", N, "payee", R.PAYEE_MANY_SENDERS, "Distinct BoC customers who paid this IBAN over 7 days"),
    _f("payee_boc_senders_30d", N, "payee", R.PAYEE_MANY_SENDERS, "Same over 30 days"),
    _f("payee_new_senders_48h", N, "payee", R.PAYEE_MANY_SENDERS, "Senders over 48 h who first paid within 30 days"),
    _f("payee_mule_score", N, "payee", R.PAYEE_MULE_SCORE, "mule_score of the recipient account (model 3), max over 24 h"),
    # Supplier (key: TIN / VAT / registration number, otherwise the normalised payee name; NaN means no key).
    # Only the customer's executed payments (a posting or outcome = EXECUTED) visible at that moment are counted.
    _f("supplier_known", BO, "supplier", None, "Customer has paid this supplier before (executed payments)"),
    _f("supplier_prior_payments_count", N, "supplier", None, "Customer's executed payments to this supplier"),
    _f("supplier_days_since_first_payment", N, "supplier", None,
       "Days since the first executed payment to the supplier; NaN if never paid"),
    _f("supplier_distinct_ibans_count", N, "supplier", R.SUPPLIER_IBAN_CHANGED,
       "Distinct IBANs in executed payments to the supplier"),
    _f("iban_new_for_known_supplier", BO, "supplier", R.SUPPLIER_IBAN_CHANGED,
       "Supplier is known but has not been paid to this IBAN yet"),
    _f("supplier_iban_changed_days_ago", N, "supplier", R.SUPPLIER_IBAN_CHANGED,
       "Days since the first payment to the newest of the supplier's past IBANs; NaN if there was one IBAN"),
    # Customer
    _f("age", N, "customer", R.VULNERABILITY, "Age in years"),
    _f("protection_mode", C, "customer", R.VULNERABILITY, "STANDARD / ENHANCED"),
    _f("self_declared_vulnerability", BO, "customer", R.VULNERABILITY, "Customer requested extra protection"),
    _f("previous_fraud_victim", BO, "customer", R.VULNERABILITY, "Has been a fraud victim"),
    _f("digital_days", N, "customer", R.VULNERABILITY, "Days since digital_since; NaN if never logged in"),
    _f("customer_type", C, "customer", None, "RETAIL / SME / CORPORATE"),
    _f("employment_status", C, "customer", None, "EMPLOYED / SELF_EMPLOYED / RETIRED / STUDENT / UNEMPLOYED"),
    _f("income_band", N, "customer", None, "IncomeBand.rank: 0..3"),
    _f("kyc_risk_rating", C, "customer", None, "LOW / MEDIUM / HIGH"),
    _f("customer_tenure_days", N, "customer", None, "Days since customer_since"),
    _f("account_age_days", N, "customer", None, "Days since debit account opened_at"),
    _f("has_trusted_contact", BO, "customer", None, "Trusted contact assigned"),
    # History (180-day window, transfers only, excluding CARD)
    _f("history_days", N, "history", None, "Days of customer history"),
    _f("n_payees_180d", N, "history", R.NEW_PAYEE, "Unique recipients over 180 days"),
    _f("n_payments_180d", N, "history", R.NEW_PAYEE, "Outgoing transfers over 180 days"),
    _f("p95_amount", N, "history", R.AMOUNT_X_P95, "p95 of outgoing over 180 days, EUR"),
    _f("out_count_30d", N, "history", R.NEW_PAYEE, "Outgoing over 30 days"),
    _f("new_payees_30d", N, "history", R.NEW_PAYEE, "New recipients over 30 days"),
    _f("max_balance_share_hist", N, "history", R.AMOUNT_X_P95, "Max share of balance in a single payment over 180 days"),
    _f("supplier_share", N, "history", None, "Share of outgoing in category SUPPLIER"),
    # Money movement
    _f("savings_moved_7d", N, "money_movement", R.SAVINGS_DRAINED, "EUR from SAVINGS/DEPOSIT to current account over 7 days"),
    _f("loan_or_overdraft_7d", N, "money_movement", R.NEW_LOAN, "EUR LOAN_DISBURSEMENT / overdraft over 7 days"),
    _f("amount_to_new_payees_24h", N, "money_movement", R.SPLIT_PAYMENTS, "EUR to new recipients over 24 h, including this one"),
    _f("count_to_new_payees_24h", N, "money_movement", R.SPLIT_PAYMENTS, "Distinct new recipients (IBAN) over 24 h, including this one"),
    # Session and device
    _f("device_age_hours", N, "session", R.NEW_DEVICE_24H,
       "Hours since the device first appeared for the customer: Device.first_seen_at or a past operation from it"),
    _f("device_platform", C, "session", R.NEW_DEVICE_24H, "IOS / ANDROID / WEB"),
    _f("device_is_trusted", BO, "session", R.NEW_DEVICE_24H, "Device bound and verified"),
    _f("on_active_call", BO, "session", R.ON_ACTIVE_CALL, "Active call; NaN = unknown"),
    _f("call_detection_available", BO, "session", None, "Platform can detect calls (ANDROID)"),
    _f("remote_access_active", BO, "session", R.REMOTE_ACCESS, "Remote access now; NaN = unknown"),
    _f("screen_sharing_active", BO, "session", R.REMOTE_ACCESS, "Screen sharing; NaN = unknown"),
    _f("limit_raised_hours_ago", N, "session", R.LIMIT_RAISED, "Hours since limit_changed_at; NaN if never changed"),
    _f("password_reset_7d", BO, "session", R.UNUSUAL_BEHAVIOUR, "Password reset within 7 days"),
    _f("payee_added_in_session", BO, "session", R.UNUSUAL_BEHAVIOUR, "Recipient added in this session"),
    _f("iban_pasted", BO, "session", R.UNUSUAL_BEHAVIOUR, "IBAN pasted, not typed"),
    _f("ip_country_differs", BO, "session", R.UNUSUAL_BEHAVIOUR, "IP country differs from residence country"),
    _f("vpn_or_proxy", BO, "session", R.UNUSUAL_BEHAVIOUR, "Session via VPN or proxy"),
    _f("session_duration_s", N, "session", R.UNUSUAL_BEHAVIOUR, "Session duration, s (post-MVP: usually NaN)"),
    _f("amount_pasted", BO, "session", R.UNUSUAL_BEHAVIOUR, "Amount pasted (post-MVP: usually NaN)"),
    # External scores
    _f("bank_fraud_score", N, "external", R.BANK_FRAUD_SCORE, "Bank fraud-system score 0–1"),
    _f("sender_mule_score", N, "external", R.SENDER_MULE_SCORE, "mule_score of the sender account (model 3)"),
)

# ---------------------------------------------------------------------------
# Model 3: BoC account features
# ---------------------------------------------------------------------------
ACCOUNT_FEATURES: tuple[FeatureSpec, ...] = (
    _f("new_senders_48h", N, "flow", R.MANY_NEW_SENDERS_48H, "Senders over 48 h who first paid within 30 days"),
    _f("passthrough_ratio_24h", N, "flow", R.PASSTHROUGH_FLOW,
       "Paid out to new recipients (excl. customer-cancelled) / received over 24 h, ≤ 1; NaN if received < max(1000, 50% of balance)"),
    _f("dwell_minutes", N, "flow", R.PASSTHROUGH_FLOW, "Median minutes between inflow and payout over 24 h"),
    _f("inflow_24h", N, "flow", R.PASSTHROUGH_FLOW, "Inflow over 24 h, EUR"),
    _f("inflow_vs_balance", N, "flow", R.PASSTHROUGH_FLOW, "Inflow over 24 h / balance before inflow"),
    _f("outflow_new_payees_count", N, "flow", R.PASSTHROUGH_FLOW, "New payout recipients over 24 h"),
    _f("outflow_crypto_share", N, "flow", R.PASSTHROUGH_FLOW, "Share of 24 h payouts to CRYPTO_VASP and EMI"),
    _f("cash_withdrawal_share", N, "flow", R.PASSTHROUGH_FLOW, "Share of 24 h payouts as cash (CASH_WITHDRAWAL)"),
    _f("inflow_round_share", N, "flow", R.VICTIM_INFLOWS, "Share of round amounts among incoming over 7 days"),
    _f("inflow_remittance_keywords", N, "flow", R.VICTIM_INFLOWS, "Share of incoming over 7 days with scheme keywords in the reference"),
    _f("account_age_days", N, "profile", R.NEW_ACCOUNT, "Days since opened_at"),
    _f("dormant_then_active", N, "profile", R.NEW_ACCOUNT, "Days without activity before current activity"),
    _f("turnover_30d_vs_income", N, "profile", R.TURNOVER_KYC_MISMATCH, "Inflow over 30 days / upper bound of income"),
    _f("shared_device_clients", N, "links", R.SHARED_DEVICE, "Other customers on the same devices or IP"),
    _f("hops_to_known_mule", N, "links", R.MULE_NETWORK, "Distance to a known mule; NaN if not computed"),
    _f("contact_change_days", N, "profile", R.ACCOUNT_TAKEOVER, "Days since phone/e-mail/device change; NaN in v1 (no AccountEvent)"),
    _f("age", N, "context", None, "Owner's age"),
    _f("employment_status", C, "context", None, "Owner's employment"),
    _f("income_band", N, "context", None, "IncomeBand.rank: 0..3"),
    _f("customer_type", C, "context", None, "RETAIL / SME / CORPORATE"),
)

FEATURES_BY_SUBJECT: dict[SubjectType, tuple[FeatureSpec, ...]] = {
    SubjectType.PAYMENT: PAYMENT_FEATURES,
    SubjectType.ACCOUNT: ACCOUNT_FEATURES,
}


def feature_names(subject: SubjectType) -> list[str]:
    return [f.name for f in FEATURES_BY_SUBJECT[subject]]


def categorical_feature_names(subject: SubjectType) -> list[str]:
    return [f.name for f in FEATURES_BY_SUBJECT[subject] if f.categorical]


def feature_spec(subject: SubjectType, name: str) -> FeatureSpec:
    for f in FEATURES_BY_SUBJECT[subject]:
        if f.name == name:
            return f
    raise KeyError(f"{subject}: no feature {name}")


# ---------------------------------------------------------------------------
# Service columns of the feature tables (not features: they do not go into the model)
# ---------------------------------------------------------------------------

AS_OF_COLUMN = "as_of"
"""The moment the features are computed for (UTC). For a payment = requested_at."""

PAYMENT_KEY_COLUMNS: tuple[str, ...] = (
    "payment_id",
    "customer_id",
    "debtor_account_id",
    "payee_account_id",  # the payee's account_id if it is a BoC account, otherwise null
    "payee_iban_hash",
    AS_OF_COLUMN,
)
ACCOUNT_KEY_COLUMNS: tuple[str, ...] = ("account_id", "customer_id", AS_OF_COLUMN)

FACT_PREFIX = "fact_"
"""Columns fact_<PaymentFacts field>: payment facts for the decision layer (threshold fitting, simulation)."""

PAYMENT_LABEL_COLUMNS: tuple[str, ...] = (
    "label",  # PaymentLabel | null: the label in effect at labels_cutoff
    "scam_type",  # ScamType | null
    "label_known_at",  # datetime | null
)
ACCOUNT_LABEL_COLUMNS: tuple[str, ...] = (
    "label",  # AccountLabel | null (MULE / NOT_MULE, direct or derived)
    "label_derived",  # bool: the label is derived from payment labels (FRAUD to the account / FRAUD_OTHER from the account)
    "label_event_time",  # datetime | null: start of the mule activity
    "label_known_at",  # datetime | null
)

PAYMENT_WEIGHT_COLUMNS: tuple[str, ...] = (
    "holdout",  # bool | null — payments.holdout (export-serving): let through regardless of the score
    "holdout_share",  # float | null — holdout_share that applied to that decision
)
"""Service columns of the payment table (in extra_columns) when the dataset carries payments.holdout: not
features; training turns them into sample weights (TrainingParams.holdout_weight_cap)."""

ACCOUNT_SIGNAL_COLUMNS: tuple[str, ...] = (
    "reported_fraud_count",  # float: FRAUD cases on payments to this account known at as_of (known_at <= as_of)
)
"""Service columns of the account table (in extra_columns): computed by the same SQL as the features, they do not
go into the model. reported_fraud_count is the "new complaint" signal for lifting alert suppression (mule.build_alerts);
as a feature it would be leakage: the MULE label is derived from the same complaints."""

MULE_SCORE_COLUMN = "mule_score"
"""Column of the scored account table (output of mule.score_accounts and training.mule_oof_scores)."""

KEY_COLUMNS_BY_SUBJECT: dict[SubjectType, tuple[str, ...]] = {
    SubjectType.PAYMENT: PAYMENT_KEY_COLUMNS,
    SubjectType.ACCOUNT: ACCOUNT_KEY_COLUMNS,
}
LABEL_COLUMNS_BY_SUBJECT: dict[SubjectType, tuple[str, ...]] = {
    SubjectType.PAYMENT: PAYMENT_LABEL_COLUMNS,
    SubjectType.ACCOUNT: ACCOUNT_LABEL_COLUMNS,
}

# Model 1 features that come from model 3 (filled in by features.attach_mule_scores).
MULE_DERIVED_PAYMENT_FEATURES: tuple[str, ...] = ("payee_mule_score", "sender_mule_score")
