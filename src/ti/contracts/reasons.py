"""Reason code catalog: code → text template (the ``_ru`` field names are historical).

The "feature → reason code" mapping is defined in the feature registry (``FeatureSpec.reason_code``,
module ti.contracts.features). The models module sums TreeSHAP contributions per code and
takes the three largest positive ones; the text is built by :func:`render_reason_text`.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Mapping

from pydantic import BaseModel, ConfigDict


class ReasonCode(StrEnum):
    # --- payment (models 1 and 2) ---
    AMOUNT_X_P95 = "AMOUNT_X_P95"
    INSTANT_PAYMENT = "INSTANT_PAYMENT"
    SUSPICIOUS_REFERENCE = "SUSPICIOUS_REFERENCE"
    UNUSUAL_BEHAVIOUR = "UNUSUAL_BEHAVIOUR"
    NEW_PAYEE = "NEW_PAYEE"
    REPEAT_GROWING_PAYEE = "REPEAT_GROWING_PAYEE"
    CRYPTO_OR_EMI_PAYEE = "CRYPTO_OR_EMI_PAYEE"
    FIRST_FOREIGN_TRANSFER = "FIRST_FOREIGN_TRANSFER"
    VOP_MISMATCH_OVERRIDDEN = "VOP_MISMATCH_OVERRIDDEN"
    PAYEE_MANY_SENDERS = "PAYEE_MANY_SENDERS"
    PAYEE_MULE_SCORE = "PAYEE_MULE_SCORE"
    VULNERABILITY = "VULNERABILITY"
    SAVINGS_DRAINED = "SAVINGS_DRAINED"
    NEW_LOAN = "NEW_LOAN"
    SPLIT_PAYMENTS = "SPLIT_PAYMENTS"
    NEW_DEVICE_24H = "NEW_DEVICE_24H"
    ON_ACTIVE_CALL = "ON_ACTIVE_CALL"
    REMOTE_ACCESS = "REMOTE_ACCESS"
    LIMIT_RAISED = "LIMIT_RAISED"
    BANK_FRAUD_SCORE = "BANK_FRAUD_SCORE"
    SENDER_MULE_SCORE = "SENDER_MULE_SCORE"
    SUPPLIER_IBAN_CHANGED = "SUPPLIER_IBAN_CHANGED"
    # --- account (model 3) ---
    MANY_NEW_SENDERS_48H = "MANY_NEW_SENDERS_48H"
    PASSTHROUGH_FLOW = "PASSTHROUGH_FLOW"
    VICTIM_INFLOWS = "VICTIM_INFLOWS"
    NEW_ACCOUNT = "NEW_ACCOUNT"
    REPORTED_FRAUD = "REPORTED_FRAUD"
    TURNOVER_KYC_MISMATCH = "TURNOVER_KYC_MISMATCH"
    SHARED_DEVICE = "SHARED_DEVICE"
    MULE_NETWORK = "MULE_NETWORK"
    ACCOUNT_TAKEOVER = "ACCOUNT_TAKEOVER"
    # --- decision layer rules (not from a model; weight = 1.0) ---
    PAYEE_ON_WATCHLIST = "PAYEE_ON_WATCHLIST"
    CUSTOMER_ANSWER = "CUSTOMER_ANSWER"
    UNUSUAL_COMBINATION = "UNUSUAL_COMBINATION"
    """General reason: the decision is above ALLOW, but no condition of a specific reason is met (the risk
    added up from many small contributions). Only in that case; weight = 0.0, no single feature stands out."""


class ReasonTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ReasonCode
    text_ru: str
    """Template with a ``{value}`` placeholder (the value of the ``value_feature`` feature)."""
    value_feature: str | None = None
    fallback_ru: str
    """Text used when there is no value (NaN/None) or the template has no placeholder."""


def _t(code: ReasonCode, fallback: str, text: str | None = None, value_feature: str | None = None) -> ReasonTemplate:
    return ReasonTemplate(code=code, text_ru=text or fallback, value_feature=value_feature, fallback_ru=fallback)


R = ReasonCode
REASON_CATALOG: dict[ReasonCode, ReasonTemplate] = {
    t.code: t
    for t in (
        _t(R.AMOUNT_X_P95, "This amount is much higher than you usually pay",
           "This amount is {value:.0f} times your usual", "amount_x_p95"),
        _t(R.INSTANT_PAYMENT, "Instant payment: the money leaves within seconds"),
        _t(R.SUSPICIOUS_REFERENCE, "The payment reference is typical of fraud schemes"),
        _t(R.UNUSUAL_BEHAVIOUR, "Unusual activity while making this payment"),
        _t(R.NEW_PAYEE, "First payment to this recipient"),
        _t(R.REPEAT_GROWING_PAYEE, "Growing payments to the same recipient"),
        _t(R.CRYPTO_OR_EMI_PAYEE, "The recipient is a crypto exchange or payment institution"),
        _t(R.FIRST_FOREIGN_TRANSFER, "Your first payment abroad"),
        _t(R.VOP_MISMATCH_OVERRIDDEN, "The recipient's name didn't match the account holder"),
        _t(R.PAYEE_MANY_SENDERS, "Many different customers have paid this recipient recently",
           "{value:.0f} different bank customers paid this recipient in the last 7 days", "payee_boc_senders_7d"),
        _t(R.PAYEE_MULE_SCORE, "The recipient's account looks like a mule account"),
        _t(R.VULNERABILITY, "Customer is in a higher fraud-risk group"),
        _t(R.SAVINGS_DRAINED, "Savings were moved recently",
           "{value:,.0f} EUR moved from savings in the last 7 days", "savings_moved_7d"),
        _t(R.NEW_LOAN, "A loan or overdraft was received recently"),
        _t(R.SPLIT_PAYMENTS, "Payments to several new recipients within a day",
           "New recipients in the last day: {value:.0f}", "count_to_new_payees_24h"),
        _t(R.NEW_DEVICE_24H, "Payment from a new device"),
        _t(R.ON_ACTIVE_CALL, "You're on a call while making this payment"),
        _t(R.REMOTE_ACCESS, "Remote access or screen sharing is active"),
        _t(R.LIMIT_RAISED, "Your transfer limit was raised recently"),
        _t(R.BANK_FRAUD_SCORE, "High score from the bank's fraud system"),
        _t(R.SENDER_MULE_SCORE, "The sender's account looks like a mule account"),
        _t(R.SUPPLIER_IBAN_CHANGED, "Familiar supplier but a new recipient account: the details may have been changed"),
        _t(R.MANY_NEW_SENDERS_48H, "Many new senders in 48 hours",
           "{value:.0f} new senders in 48 hours", "new_senders_48h"),
        _t(R.PASSTHROUGH_FLOW, "Money quickly moves on from the account",
           "{value:.0%} of incoming funds moved on within 24 hours", "passthrough_ratio_24h"),
        _t(R.VICTIM_INFLOWS, "Incoming payments look like transfers from victims"),
        _t(R.NEW_ACCOUNT, "New or long-inactive account",
           "Account opened {value:.0f} days ago", "account_age_days"),
        _t(R.REPORTED_FRAUD, "Fraud complaints have already been made about this account"),
        _t(R.TURNOVER_KYC_MISMATCH, "Turnover doesn't match the income stated in KYC"),
        _t(R.SHARED_DEVICE, "Device used by several customers"),
        _t(R.MULE_NETWORK, "Account linked to known mules"),
        _t(R.ACCOUNT_TAKEOVER, "Contact details or device changed recently"),
        _t(R.PAYEE_ON_WATCHLIST, "Recipient is on the list of confirmed mule accounts"),
        _t(R.CUSTOMER_ANSWER, "Concerning answer to the questions"),
        _t(R.UNUSUAL_COMBINATION, "This combination of payment details is unusual for you"),
    )
}


def _is_missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


_AMOUNT_AT_P95 = "This amount is in line with your largest usual payments"
_AMOUNT_WITHIN_USUAL = "This amount is within your usual range"


def _times_text(value: float) -> str | None:
    """"1.5 times", "4 times", "171 times"; below 1.05 returns None (not "1 times")."""
    if value < 1.05:
        return None
    if value < 10:
        r = round(value, 1)
        if r != int(r):
            return f"{r:.1f} times"
        n = int(r)
    else:
        n = int(round(value))
    return f"{n} times"


def render_reason_text(code: ReasonCode | str, features: Mapping[str, object] | None = None) -> str:
    """Reason text for the customer and the analyst. Without the feature value, the fallback text.

    AMOUNT_X_P95: a multiple below 10 gets one decimal ("1.5 times"), above that a whole number; from 1 to 1.05,
    "in line with your largest usual payments"; below 1, "within your usual range" (in that case the reason
    is not issued, see ti.models.contributions_to_reasons)."""
    tpl = REASON_CATALOG[ReasonCode(code)]
    if tpl.value_feature is None or features is None:
        return tpl.fallback_ru
    value = features.get(tpl.value_feature)
    if _is_missing(value):
        return tpl.fallback_ru
    if tpl.code == ReasonCode.AMOUNT_X_P95:
        try:
            times = _times_text(float(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return tpl.fallback_ru
        if times:
            return f"This amount is {times} your usual"
        return _AMOUNT_AT_P95 if float(value) >= 1.0 else _AMOUNT_WITHIN_USUAL  # type: ignore[arg-type]
    if tpl.code == ReasonCode.PAYEE_MANY_SENDERS and isinstance(value, (int, float)) and float(value) < 2:
        return tpl.fallback_ru  # "many" means over 30 days or 48 h; not "0 customers paid in 7 days"
    try:
        return tpl.text_ru.format(value=float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return tpl.fallback_ru
