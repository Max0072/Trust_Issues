"""guard.support — запрос клиента «ускорить паузу».

Клиент на COOLING_OFF просит проверку. Запрос сам ничего не снимает: он создаёт кейс
REVIEW_REQUEST с повышенным приоритетом (повторный запрос — тот же кейс). Решает только
оператор: release / keep / hold (guard.contracts.ALLOWED_DECISIONS). Мошенники учат жертв
звонить в поддержку и настаивать, поэтому автоматического снятия паузы нет.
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
"""Выше обычного кейса HOLD (60), ниже тревожного ответа (100)."""


def review_case(
    payment: StoppedPayment,
    *,
    in_cooling_off: bool,
    existing: Case | None,
    new_case_id: str,
    now: datetime,
    reason: str = "",
) -> tuple[Case, bool]:
    """Кейс проверки по запросу клиента. Второе — создан ли новый кейс.

    ``in_cooling_off`` — платёж сейчас на паузе (вычисляет lifecycle); иначе Conflict (409).
    ``existing`` — открытый кейс REVIEW_REQUEST этого платежа: возвращается он же.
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
