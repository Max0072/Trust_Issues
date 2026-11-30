"""guard.lifecycle — state of a stopped payment.

Pure functions of (record, current time): "can confirm from" (confirm_from) and
"valid until" (expires_at) are stored, the state is computed on request. No background processes:
expiry is recorded lazily (``expire_if_due``) on the next access or by the operator route
``POST /v1/payments/expire-due``.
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
    """ALLOW — the payment passes with no state; anything else creates a record."""
    return action != PA.ALLOW


def _challenge_ttl(core: CoreDecision, info: ChallengeInfo | None, policy: LifecyclePolicy) -> int:
    if core.expires_after_minutes is not None:
        return core.expires_after_minutes
    if info is not None and info.expires_after_minutes is not None:
        return info.expires_after_minutes
    return policy.challenge_ttl_min


def _timing(p: StoppedPayment, action: PaymentAction, now: datetime, policy: LifecyclePolicy,
            ttl_min: int) -> dict[str, object]:
    """confirm_from / expires_at for action ``action`` starting at ``now``."""
    if action == PA.WARN:
        # A warning is not open-ended either: without confirmation the payment expires and the outcome goes to the core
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
    """Deadlines from the core response win over those computed by guard: ``expires_at`` for questions and pause,
    ``can_confirm_from`` for the pause (the deadline then counts from it if the core did not give one)."""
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
    """Append an event to the history; the state is as computed at the moment of the event."""
    ev = PaymentEvent(at=at, event=event, actor=actor, status=status(p, at), action=p.action,  # type: ignore[arg-type]
                      operator=operator, case_id=case_id)
    return p.model_copy(update={"history": [*p.history, ev]})


def open_payment(request: PaymentRequest, core: CoreDecision, info: ChallengeInfo | None,
                 policy: LifecyclePolicy, now: datetime) -> StoppedPayment | None:
    """New record from the core response; None if applied_action = ALLOW (the payment passes).

    Questions come from the core response, otherwise from ``info`` (decision config). The plain IBAN is not stored.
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
    """Answers are accepted once, while the payment is not final and not in HOLD."""
    st = status(p, now)
    return (p.flow_id is not None and not p.answers
            and st in (PaymentStatus.AWAITING_ANSWERS, PaymentStatus.COOLING_OFF, PaymentStatus.READY_TO_CONFIRM))


def can_request_review(p: StoppedPayment, now: datetime) -> bool:
    return status(p, now) == PaymentStatus.COOLING_OFF


def _finish(p: StoppedPayment, final: FinalState, at: datetime, now: datetime) -> StoppedPayment:
    return p.model_copy(update={"final": final, "final_at": at, "updated_at": now, "outcome_reported": False})


def expire_if_due(p: StoppedPayment, now: datetime) -> tuple[StoppedPayment, bool]:
    """Record deadline expiry (EXPIRED with final_at = expires_at). The second value: whether the record changed."""
    if p.final is None and p.expires_at is not None and now >= p.expires_at and p.action != PA.HOLD:
        return _record(_finish(p, FinalState.EXPIRED, p.expires_at, now), p.expires_at, "expired", "guard"), True
    return p, False


def confirm(p: StoppedPayment, now: datetime) -> StoppedPayment:
    """Customer confirmation. Before the pause ends, without answers, or in HOLD → Conflict (409)."""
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
    """Cancellation by the customer — from any non-final state."""
    st = status(p, now)
    if st == PaymentStatus.CANCELLED:
        return p
    if p.final is not None or st == PaymentStatus.EXPIRED:
        raise Conflict(f"The payment is already completed: {st.value}")
    return _record(_finish(p, FinalState.CANCELLED, now, now), now, "cancelled", "client")


def apply_core_update(p: StoppedPayment, core: CoreDecision, answers: list, policy: LifecyclePolicy,
                      now: datetime) -> tuple[StoppedPayment, bool]:
    """Core response after the customer's answers. Second value: whether the core raised the decision (alarming answer).

    The decision is never lowered: if the core did not raise it, CHALLENGE becomes "can confirm",
    a COOLING_OFF pause runs its own course.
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
    """Case ``case_id``'s decision is already applied to the payment (resolve retry after a failure)."""
    return any(e.case_id == case_id for e in p.history)


def apply_operator(p: StoppedPayment, op: PaymentOp, policy: LifecyclePolicy, now: datetime,
                   operator: str | None = None, case_id: str | None = None) -> StoppedPayment:
    """Operator decision: release — can be confirmed right away; keep — no change;
    hold — the payment moves to HOLD; reject — rejected. ``case_id`` is written into the history event."""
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
    """The core rejected the outcome (4xx): not delivered, no retry; the reason is visible on the case card."""
    return p.model_copy(update={"outcome_reported": False, "updated_at": now,
                                "outcome_rejected": OutcomeRejection(core_status=core_status, message=message[:500],
                                                                     at=now)})


def needs_outcome(p: StoppedPayment) -> bool:
    """The outcome still has to be sent: the payment is final, the outcome undelivered and not rejected by the core."""
    return p.final is not None and not p.outcome_reported and p.outcome_rejected is None
