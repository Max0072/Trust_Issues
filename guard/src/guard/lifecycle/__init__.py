"""guard.lifecycle — состояние остановленного платежа.

Чистые функции от (запись, текущее время): записаны «можно подтвердить с» (confirm_from) и
«действует до» (expires_at), состояние вычисляется при запросе. Фоновых процессов нет:
истечение фиксируется лениво (``expire_if_due``) при следующем обращении или маршрутом
оператора ``POST /v1/payments/expire-due``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from guard.contracts import (
    ChallengeInfo,
    Conflict,
    CoreDecision,
    FinalState,
    LifecyclePolicy,
    OutcomeRejection,
    PaymentAction,
    PaymentEvent,
    PaymentOp,
    PaymentRequest,
    PaymentStatus,
    StoppedPayment,
)

PA = PaymentAction

_FINAL_STATUS = {
    FinalState.CONFIRMED: PaymentStatus.CONFIRMED,
    FinalState.CANCELLED: PaymentStatus.CANCELLED,
    FinalState.EXPIRED: PaymentStatus.EXPIRED,
    FinalState.REJECTED: PaymentStatus.REJECTED,
}


def is_stopping(action: PaymentAction) -> bool:
    """ALLOW — платёж проходит без состояния; всё остальное заводит запись."""
    return action != PA.ALLOW


def _challenge_ttl(core: CoreDecision, info: ChallengeInfo | None, policy: LifecyclePolicy) -> int:
    if core.expires_after_minutes is not None:
        return core.expires_after_minutes
    if info is not None and info.expires_after_minutes is not None:
        return info.expires_after_minutes
    return policy.challenge_ttl_min


def _timing(p: StoppedPayment, action: PaymentAction, now: datetime, policy: LifecyclePolicy,
            ttl_min: int) -> dict[str, object]:
    """confirm_from / expires_at для действия ``action`` начиная с ``now``."""
    if action == PA.WARN:
        # Предупреждение тоже не бессрочно: без подтверждения платёж истекает и исход уходит в ядро
        return {"confirm_from": now, "expires_at": now + timedelta(hours=policy.confirm_window_hours)}
    if action == PA.CHALLENGE:
        return {"confirm_from": None, "expires_at": now + timedelta(minutes=ttl_min)}
    if action == PA.COOLING_OFF:
        hours = p.cooling_off_hours if p.cooling_off_hours is not None else policy.default_cooling_off_hours
        start = now + timedelta(hours=hours)
        return {"confirm_from": start, "expires_at": start + timedelta(hours=policy.confirm_window_hours)}
    if action == PA.HOLD:
        return {"confirm_from": None, "expires_at": None}
    raise ValueError(f"action {action} does not stop the payment")


def _with_core_timing(timing: dict[str, object], action: PaymentAction, core: CoreDecision,
                      policy: LifecyclePolicy) -> dict[str, object]:
    """Сроки из ответа ядра важнее вычисленных guard: ``expires_at`` для вопросов и паузы,
    ``can_confirm_from`` для паузы (крайний срок тогда — от него, если ядро его не дало)."""
    out = dict(timing)
    if action == PA.CHALLENGE and core.expires_at is not None:
        out["expires_at"] = core.expires_at
    elif action == PA.COOLING_OFF:
        if core.can_confirm_from is not None:
            out["confirm_from"] = core.can_confirm_from
            out["expires_at"] = core.expires_at or core.can_confirm_from + timedelta(hours=policy.confirm_window_hours)
        elif core.expires_at is not None:
            out["expires_at"] = core.expires_at
    return out


def _record(p: StoppedPayment, at: datetime, event: str, actor: str, operator: str | None = None,
            case_id: str | None = None) -> StoppedPayment:
    """Добавить событие в историю; состояние — как оно вычисляется в момент события."""
    ev = PaymentEvent(at=at, event=event, actor=actor, status=status(p, at), action=p.action,  # type: ignore[arg-type]
                      operator=operator, case_id=case_id)
    return p.model_copy(update={"history": [*p.history, ev]})


def open_payment(request: PaymentRequest, core: CoreDecision, info: ChallengeInfo | None,
                 policy: LifecyclePolicy, now: datetime) -> StoppedPayment | None:
    """Новая запись по ответу ядра; None, если applied_action = ALLOW (платёж проходит).

    Вопросы — из ответа ядра, иначе из ``info`` (конфигурация решений). Открытый IBAN не хранится.
    """
    action = core.applied_action
    if not is_stopping(action):
        return None
    d = core.decision
    if d.action.flow_id is None:
        questions = []
    elif core.questions is not None:
        questions = list(core.questions)
    else:
        questions = list(info.questions) if info is not None else []
    p = StoppedPayment(
        payment_id=request.payment_id, decision_id=d.decision_id, customer_id=request.customer_id,
        debtor_account_id=request.debtor_account_id, amount=request.amount, currency=request.currency,
        requested_at=request.requested_at, created_at=now, updated_at=now,
        creditor_name=request.creditor_name or None, creditor_country=core.creditor_country,
        creditor_iban_last4=core.creditor_iban_last4,
        core_decision=d.decision, action=action, mode=d.mode, risk_score=d.risk_score,
        reasons=list(d.reasons), scam_type_guess=d.scam_type_guess, flow_id=d.action.flow_id,
        cooling_off_hours=d.action.cooling_off_hours, notify_trusted_contact=bool(d.action.notify_trusted_contact),
        questions=questions,
    )
    timing = _with_core_timing(_timing(p, action, now, policy, _challenge_ttl(core, info, policy)), action, core, policy)
    return _record(p.model_copy(update=timing), now, "opened", "core")


def status(p: StoppedPayment, now: datetime) -> PaymentStatus:
    if p.final is not None:
        return _FINAL_STATUS[p.final]
    if p.expires_at is not None and now >= p.expires_at:
        return PaymentStatus.EXPIRED
    if p.action == PA.HOLD:
        return PaymentStatus.HOLD
    if p.confirm_from is None:
        return PaymentStatus.AWAITING_ANSWERS
    if now < p.confirm_from:
        return PaymentStatus.COOLING_OFF
    if p.action == PA.WARN:
        return PaymentStatus.WARNED
    return PaymentStatus.READY_TO_CONFIRM


def can_confirm(p: StoppedPayment, now: datetime) -> bool:
    return status(p, now) in (PaymentStatus.WARNED, PaymentStatus.READY_TO_CONFIRM)


def can_answer(p: StoppedPayment, now: datetime) -> bool:
    """Ответы принимаются один раз, пока платёж не завершён и не в HOLD."""
    st = status(p, now)
    return (p.flow_id is not None and not p.answers
            and st in (PaymentStatus.AWAITING_ANSWERS, PaymentStatus.COOLING_OFF, PaymentStatus.READY_TO_CONFIRM))


def can_request_review(p: StoppedPayment, now: datetime) -> bool:
    return status(p, now) == PaymentStatus.COOLING_OFF


def _finish(p: StoppedPayment, final: FinalState, at: datetime, now: datetime) -> StoppedPayment:
    return p.model_copy(update={"final": final, "final_at": at, "updated_at": now, "outcome_reported": False})


def expire_if_due(p: StoppedPayment, now: datetime) -> tuple[StoppedPayment, bool]:
    """Зафиксировать истечение срока (EXPIRED с final_at = expires_at). Второе — изменилась ли запись."""
    if p.final is None and p.expires_at is not None and now >= p.expires_at and p.action != PA.HOLD:
        return _record(_finish(p, FinalState.EXPIRED, p.expires_at, now), p.expires_at, "expired", "guard"), True
    return p, False


def confirm(p: StoppedPayment, now: datetime) -> StoppedPayment:
    """Подтверждение клиента. Раньше срока паузы, без ответов, в HOLD — Conflict (409)."""
    st = status(p, now)
    if st == PaymentStatus.CONFIRMED:
        return p
    if st == PaymentStatus.COOLING_OFF:
        assert p.confirm_from is not None
        raise Conflict(f"Pause: you can confirm no earlier than {p.confirm_from.isoformat()}")
    if st == PaymentStatus.AWAITING_ANSWERS:
        raise Conflict("Please answer the questions first")
    if st == PaymentStatus.HOLD:
        raise Conflict("The payment is on hold pending a review by our team")
    if st not in (PaymentStatus.WARNED, PaymentStatus.READY_TO_CONFIRM):
        raise Conflict(f"The payment is already completed: {st.value}")
    return _record(_finish(p, FinalState.CONFIRMED, now, now), now, "confirmed", "client")


def cancel(p: StoppedPayment, now: datetime) -> StoppedPayment:
    """Отмена клиентом — из любого незавершённого состояния."""
    st = status(p, now)
    if st == PaymentStatus.CANCELLED:
        return p
    if p.final is not None or st == PaymentStatus.EXPIRED:
        raise Conflict(f"The payment is already completed: {st.value}")
    return _record(_finish(p, FinalState.CANCELLED, now, now), now, "cancelled", "client")


def apply_core_update(p: StoppedPayment, core: CoreDecision, answers: list, policy: LifecyclePolicy,
                      now: datetime) -> tuple[StoppedPayment, bool]:
    """Ответ ядра после ответов клиента. Второе — ядро подняло решение (тревожный ответ).

    Решение не понижается: если ядро не подняло его, CHALLENGE становится «можно подтвердить»,
    пауза COOLING_OFF идёт своим сроком.
    """
    new_action = PA.max(p.action, core.applied_action)
    raised = new_action.rank > p.action.rank
    d = core.decision
    upd: dict[str, object] = {
        "core_decision": d.decision, "decision_id": d.decision_id, "risk_score": d.risk_score,
        "reasons": list(d.reasons), "answers": list(answers), "updated_at": now, "action": new_action,
    }
    if d.action.cooling_off_hours is not None:
        upd["cooling_off_hours"] = d.action.cooling_off_hours
    q = p.model_copy(update=upd)
    if raised:
        ttl = core.expires_after_minutes if core.expires_after_minutes is not None else policy.challenge_ttl_min
        q = q.model_copy(update=_with_core_timing(_timing(q, new_action, now, policy, ttl), new_action, core, policy))
    elif p.action == PA.CHALLENGE:
        q = q.model_copy(update={"confirm_from": now})
    return _record(q, now, "raised_by_answers" if raised else "answered", "client"), raised


def applied_by_case(p: StoppedPayment, case_id: str) -> bool:
    """Решение кейса ``case_id`` уже применено к платежу (повтор resolve после сбоя)."""
    return any(e.case_id == case_id for e in p.history)


def apply_operator(p: StoppedPayment, op: PaymentOp, policy: LifecyclePolicy, now: datetime,
                   operator: str | None = None, case_id: str | None = None) -> StoppedPayment:
    """Решение оператора: release — подтвердить можно сразу; keep — без изменений;
    hold — платёж переходит в HOLD; reject — отклонён. ``case_id`` пишется в событие истории."""
    if op == PaymentOp.KEEP:
        return p
    p, _ = expire_if_due(p, now)
    if p.final is not None:
        raise Conflict(f"The payment is already completed: {p.final.value}")
    if op == PaymentOp.RELEASE:
        expires = p.expires_at if p.expires_at is not None else now + timedelta(hours=policy.confirm_window_hours)
        if p.action == PA.HOLD:
            expires = now + timedelta(hours=policy.confirm_window_hours)
        action = p.action if p.action != PA.HOLD else PA.COOLING_OFF
        q = p.model_copy(update={"confirm_from": now, "expires_at": expires, "action": action,
                                 "released_by_operator": True, "updated_at": now})
        return _record(q, now, "operator_release", "operator", operator, case_id)
    if op == PaymentOp.HOLD:
        q = p.model_copy(update={"action": PA.HOLD, "confirm_from": None, "expires_at": None, "updated_at": now})
        return _record(q, now, "operator_hold", "operator", operator, case_id)
    if op == PaymentOp.REJECT:
        return _record(_finish(p, FinalState.REJECTED, now, now), now, "operator_reject", "operator", operator,
                       case_id)
    raise ValueError(op)


def mark_reported(p: StoppedPayment) -> StoppedPayment:
    return p.model_copy(update={"outcome_reported": True, "outcome_rejected": None})


def mark_outcome_rejected(p: StoppedPayment, core_status: int, message: str, now: datetime) -> StoppedPayment:
    """Ядро отклонило исход (4xx): не доставлен, повтора нет; причина видна в карточке."""
    return p.model_copy(update={"outcome_reported": False, "updated_at": now,
                                "outcome_rejected": OutcomeRejection(core_status=core_status, message=message[:500],
                                                                     at=now)})


def needs_outcome(p: StoppedPayment) -> bool:
    """Исход ещё нужно отправить: итог есть, не доставлен и ядро его не отклоняло."""
    return p.final is not None and not p.outcome_reported and p.outcome_rejected is None
