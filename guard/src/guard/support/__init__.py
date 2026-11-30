"""guard.support — the customer's "speed up the pause" request.

A customer in COOLING_OFF asks for a review. The request itself lifts nothing: it creates a
REVIEW_REQUEST case with raised priority (a repeated request returns the same case). Only an
operator decides: release / keep / hold (guard.contracts.ALLOWED_DECISIONS). Scammers coach victims
to call support and insist, so there is no automatic lifting of the pause.
"""

from __future__ import annotations

from datetime import datetime

from guard.contracts import (
    CASE_SUBJECT,
    Case,
    CaseKind,
    CaseStatus,
    Conflict,
    StoppedPayment,
)

REVIEW_PRIORITY = 80
"""Above a regular HOLD case (60), below an alarming answer (100)."""


def review_case(
    payment: StoppedPayment,
    *,
    in_cooling_off: bool,
    existing: Case | None,
    new_case_id: str,
    now: datetime,
    reason: str = "",
) -> tuple[Case, bool]:
    """Review case on the customer's request. The second value: whether a new case was created.

    ``in_cooling_off`` — the payment is currently paused (computed by lifecycle); otherwise Conflict (409).
    ``existing`` — an open REVIEW_REQUEST case of this payment: that same case is returned.
    """
    if existing is not None and existing.status != CaseStatus.RESOLVED:
        return existing, False
    if not in_cooling_off:
        raise Conflict("a review can only be requested during the pause (COOLING_OFF)")
    summary = f"customer asks to speed up the pause: {payment.amount:.2f} {payment.currency}"
    if payment.confirm_from is not None:
        summary += f", paused until {payment.confirm_from.isoformat()}"
    if reason:
        summary += f". Customer: {reason[:500]}"
    case = Case(
        case_id=new_case_id, kind=CaseKind.REVIEW_REQUEST, subject=CASE_SUBJECT[CaseKind.REVIEW_REQUEST],
        payment_id=payment.payment_id, decision_id=payment.decision_id, priority=REVIEW_PRIORITY,
        created_at=now, updated_at=now, event_time=payment.requested_at, risk_score=payment.risk_score,
        reasons=list(payment.reasons), scam_type_guess=payment.scam_type_guess, summary=summary,
        amount=payment.amount, currency=payment.currency, core_decision=payment.core_decision,
        payment_action=payment.action,
    )
    return case, True
