"""guard.cases — a single operator queue.

Sources: a HOLD payment, an alarming customer answer, a core alert about a mule account (POST /v1/cases),
the customer's "speed up the pause" request (case built by guard.support). Pure functions: create, assign,
resolve a case, and derive from the decision the payment action, the label and the watchlist entry for the core.
"""

from __future__ import annotations

from datetime import datetime

from guard.contracts import (
    ALLOWED_DECISIONS,
    CASE_SUBJECT,
    AccountLabel,
    Case,
    CaseKind,
    CaseStatus,
    Conflict,
    Forbidden,
    GuardError,
    LabelRow,
    MuleAlert,
    OperatorDecision,
    PaymentLabel,
    PaymentOp,
    ResolutionEffects,
    Resolution,
    ScamTypeGuess,
    StoppedPayment,
    WatchlistEntry,
)

D = OperatorDecision

BASE_PRIORITY: dict[CaseKind, int] = {
    CaseKind.ALARMING_ANSWER: 100,
    CaseKind.REVIEW_REQUEST: 80,
    CaseKind.PAYMENT_HOLD: 60,
    CaseKind.MULE_ALERT: 40,
}
"""Higher means more urgent. A "speed up the pause" request ranks above a regular HOLD: the customer is on the line."""

_MULE_ACTION_BUMP = {"MONITOR": 0, "HOLD_INBOUND": 5, "RESTRICT_OUTBOUND": 10, "FREEZE_AND_REPORT": 20}

_SCAM_TYPES = {"SAFE_ACCOUNT", "INVESTMENT", "ROMANCE", "INVOICE", "PURCHASE", "OTHER"}


def payment_case(case_id: str, kind: CaseKind, payment: StoppedPayment, now: datetime) -> Case:
    """A payment case: HOLD, alarming answer, or a "speed up the pause" request."""
    if CASE_SUBJECT[kind].value != "PAYMENT":
        raise ValueError(f"{kind} is not a payment case")
    return Case(
        case_id=case_id, kind=kind, subject=CASE_SUBJECT[kind], payment_id=payment.payment_id,
        decision_id=payment.decision_id, priority=BASE_PRIORITY[kind], created_at=now, updated_at=now,
        event_time=payment.requested_at, risk_score=payment.risk_score, reasons=list(payment.reasons),
        scam_type_guess=payment.scam_type_guess, amount=payment.amount, currency=payment.currency,
        core_decision=payment.core_decision, payment_action=payment.action,
        summary=f"{payment.amount:.2f} {payment.currency}, core decision {payment.core_decision.value}",
    )


def mule_case(case_id: str, alert: MuleAlert, now: datetime, priority: int | None = None) -> Case:
    """A case for a core alert about a mule account."""
    pr = priority if priority is not None else (
        BASE_PRIORITY[CaseKind.MULE_ALERT] + _MULE_ACTION_BUMP.get(alert.recommended_action.value, 0))
    return Case(
        case_id=case_id, kind=CaseKind.MULE_ALERT, subject=CASE_SUBJECT[CaseKind.MULE_ALERT],
        account_id=alert.account_id, alert_id=alert.alert_id, priority=pr, created_at=now, updated_at=now,
        event_time=alert.created_at, mule_score=alert.mule_score, reasons=list(alert.reasons),
        recommended_action=alert.recommended_action.value, linked_victims=list(alert.linked_victims),
        summary=f"mule_score {alert.mule_score:.2f}, recommendation {alert.recommended_action.value}",
    )


def assign(case: Case, assignee: str, now: datetime) -> Case:
    if case.status == CaseStatus.RESOLVED:
        raise Conflict(f"case {case.case_id} already resolved")
    return case.model_copy(update={"assignee": assignee, "status": CaseStatus.IN_PROGRESS, "updated_at": now})


def check_decision(case: Case, decision: OperatorDecision) -> None:
    if case.status == CaseStatus.RESOLVED:
        raise Conflict(f"case {case.case_id} already resolved")
    if decision not in ALLOWED_DECISIONS[case.kind]:
        allowed = ", ".join(sorted(d.value for d in ALLOWED_DECISIONS[case.kind]))
        raise GuardError(f"decision {decision.value} is not allowed for case {case.kind.value}; allowed: {allowed}")


def check_operator(case: Case, operator: str, takeover: bool) -> str | None:
    """A case can be resolved by its assignee; an unassigned case by any operator. Someone else's case only
    with ``takeover=True`` (otherwise Forbidden, 403). Returns whom the case was taken over from."""
    if case.assignee is None or case.assignee == operator:
        return None
    if not takeover:
        raise Forbidden(f"case {case.case_id} is assigned to {case.assignee}; only they can resolve it, "
                        "or pass takeover=true (it will be recorded in the journal)")
    return case.assignee


def resolve(case: Case, decision: OperatorDecision, operator: str, comment: str, now: datetime,
            takeover_from: str | None = None) -> Case:
    check_decision(case, decision)
    res = Resolution(decision=decision, operator=operator, comment=comment, at=now, takeover_from=takeover_from)
    assignee = operator if takeover_from is not None else (case.assignee or operator)
    return case.model_copy(update={"status": CaseStatus.RESOLVED, "resolution": res, "updated_at": now,
                                   "assignee": assignee})


def auto_close(case: Case, reason: str, now: datetime) -> Case:
    """Close a case without an operator decision: the payment was cancelled by the customer or expired."""
    if case.status == CaseStatus.RESOLVED:
        return case
    res = Resolution(operator="guard", comment=reason, at=now, auto=True)
    return case.model_copy(update={"status": CaseStatus.RESOLVED, "resolution": res, "updated_at": now})


_PAYMENT_OP = {
    D.RELEASE: PaymentOp.RELEASE,
    D.KEEP: PaymentOp.KEEP,
    D.HOLD: PaymentOp.HOLD,
    D.FRAUD_CONFIRMED: PaymentOp.REJECT,
    D.HONEST_CONFIRMED: PaymentOp.RELEASE,
}


def effects(case: Case, decision: OperatorDecision, now: datetime, scam_type: str | None = None) -> ResolutionEffects:
    """What follows from the decision. Labels: fraud_confirmed → FRAUD (+ payee to the watchlist by
    payment_id), honest_confirmed → HONEST, mule_confirmed → MULE (+ account to the watchlist),
    not_mule → NOT_MULE. ``release`` does not count as a label."""
    check_decision(case, decision)
    if case.kind == CaseKind.MULE_ALERT:
        assert case.account_id is not None
        label = AccountLabel.MULE if decision == D.MULE_CONFIRMED else AccountLabel.NOT_MULE
        row = LabelRow(subject_type="ACCOUNT", subject_id=case.account_id, label=label.value, case_id=case.case_id,
                       event_time=min(case.event_time, now), known_at=now, source="AML")
        wl = None
        if decision == D.MULE_CONFIRMED:
            wl = WatchlistEntry(account_id=case.account_id, reason="MULE_CONFIRMED", case_id=case.case_id,
                                added_at=now)
        return ResolutionEffects(label=row, watchlist=wl)

    assert case.payment_id is not None
    label_row = None
    if decision in (D.FRAUD_CONFIRMED, D.HONEST_CONFIRMED):
        value = PaymentLabel.FRAUD if decision == D.FRAUD_CONFIRMED else PaymentLabel.HONEST
        st = scam_type
        if st is None and decision == D.FRAUD_CONFIRMED and case.scam_type_guess not in (None, ScamTypeGuess.UNKNOWN):
            st = case.scam_type_guess.value  # type: ignore[union-attr]
        if st is not None and st not in _SCAM_TYPES:
            raise GuardError(f"unknown scam_type {st!r}")
        label_row = LabelRow(subject_type="PAYMENT", subject_id=case.payment_id, label=value.value,
                             scam_type=st if value == PaymentLabel.FRAUD else None, case_id=case.case_id,
                             event_time=min(case.event_time, now), known_at=now, source="ANALYST")
    wl = None
    if decision == D.FRAUD_CONFIRMED:
        # Payee to the watchlist by payment: the core finds the IBAN (hash) by payment_id in the decision journal
        wl = WatchlistEntry(payment_id=case.payment_id, decision_id=case.decision_id, reason="FRAUD_CONFIRMED",
                            case_id=case.case_id, added_at=now)
    return ResolutionEffects(payment_op=_PAYMENT_OP[decision], label=label_row, watchlist=wl)

