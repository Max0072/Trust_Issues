"""guard.cases: creation, assignment, decisions and what goes to the core."""

from __future__ import annotations

from datetime import timedelta

import pytest

from guard import cases
from guard.contracts import (
    CaseKind,
    CaseStatus,
    Conflict,
    GuardError,
    MuleAlert,
    OperatorDecision as D,
    PaymentAction as PA,
    PaymentOp,
)
from helpers import T0, stopped_payment


def payment():
    return stopped_payment(PA.HOLD)


def alert(action: str = "FREEZE_AND_REPORT") -> MuleAlert:
    return MuleAlert.model_validate({"alert_id": "ma_1", "account_id": "acc_mule", "created_at": T0.isoformat(),
                                     "mule_score": 0.93, "recommended_action": action,
                                     "model_version": "mule-0001"})


def test_payment_case_and_priority() -> None:
    hold = cases.payment_case("case_1", CaseKind.PAYMENT_HOLD, payment(), T0)
    alarm = cases.payment_case("case_2", CaseKind.ALARMING_ANSWER, payment(), T0)
    assert hold.payment_id == "pay_1" and alarm.priority > hold.priority
    assert (hold.amount, hold.currency, hold.core_decision) == (48000.0, "EUR", PA.HOLD)
    assert "CY14" not in hold.model_dump_json()
    with pytest.raises(ValueError):
        cases.payment_case("case_3", CaseKind.MULE_ALERT, payment(), T0)


def test_mule_case_priority_by_action() -> None:
    assert cases.mule_case("c", alert(), T0).priority > cases.mule_case("c", alert("MONITOR"), T0).priority
    assert cases.mule_case("c", alert(), T0, priority=7).priority == 7


def test_assign_and_resolve() -> None:
    c = cases.assign(cases.payment_case("case_1", CaseKind.PAYMENT_HOLD, payment(), T0), "olga", T0)
    assert c.status == CaseStatus.IN_PROGRESS and c.assignee == "olga"
    r = cases.resolve(c, D.FRAUD_CONFIRMED, "olga", "called the customer", T0)
    assert r.status == CaseStatus.RESOLVED and r.resolution.decision == D.FRAUD_CONFIRMED
    with pytest.raises(Conflict):
        cases.resolve(r, D.RELEASE, "olga", "", T0)
    with pytest.raises(Conflict):
        cases.assign(r, "ivan", T0)


def test_decisions_by_kind() -> None:
    review = cases.payment_case("c", CaseKind.REVIEW_REQUEST, payment(), T0)
    with pytest.raises(GuardError):
        cases.effects(review, D.FRAUD_CONFIRMED, T0)
    with pytest.raises(GuardError):
        cases.effects(cases.mule_case("m", alert(), T0), D.RELEASE, T0)


def test_effects_payment() -> None:
    c = cases.payment_case("case_1", CaseKind.PAYMENT_HOLD, payment(), T0)
    now = T0 + timedelta(hours=1)
    fx = cases.effects(c, D.FRAUD_CONFIRMED, now)
    assert fx.payment_op == PaymentOp.REJECT and fx.label.label == "FRAUD" and fx.label.scam_type == "SAFE_ACCOUNT"
    assert (fx.watchlist.payment_id, fx.watchlist.decision_id, fx.watchlist.account_id) == ("pay_1", "dec_pay_1", None)
    assert fx.watchlist.reason == "FRAUD_CONFIRMED" and fx.watchlist.case_id == "case_1"
    assert fx.label.subject_id == "pay_1" and fx.label.known_at == now and fx.label.case_id == "case_1"
    fx = cases.effects(c, D.HONEST_CONFIRMED, now)
    assert fx.payment_op == PaymentOp.RELEASE and fx.label.label == "HONEST" and fx.label.scam_type is None
    assert fx.watchlist is None
    fx = cases.effects(c, D.RELEASE, now)
    assert fx.payment_op == PaymentOp.RELEASE and fx.label is None  # release ≠ HONEST
    assert cases.effects(c, D.HOLD, now).payment_op == PaymentOp.HOLD
    assert cases.effects(c, D.KEEP, now).payment_op == PaymentOp.KEEP
    assert cases.effects(c, D.FRAUD_CONFIRMED, now, scam_type="ROMANCE").label.scam_type == "ROMANCE"
    with pytest.raises(GuardError):
        cases.effects(c, D.FRAUD_CONFIRMED, now, scam_type="NOPE")


def test_effects_account() -> None:
    m = cases.mule_case("case_9", alert(), T0)
    fx = cases.effects(m, D.MULE_CONFIRMED, T0)
    assert fx.label.label == "MULE" and fx.label.subject_type == "ACCOUNT" and fx.label.subject_id == "acc_mule"
    assert fx.watchlist.account_id == "acc_mule" and fx.watchlist.payment_id is None and fx.payment_op is None
    fx = cases.effects(m, D.NOT_MULE, T0)
    assert fx.label.label == "NOT_MULE" and fx.watchlist is None


def test_check_operator_and_takeover() -> None:
    from guard.contracts import Forbidden

    c = cases.payment_case("case_1", CaseKind.PAYMENT_HOLD, payment(), T0)
    assert cases.check_operator(c, "olga", False) is None  # unassigned — anyone
    c = cases.assign(c, "ivan", T0)
    assert cases.check_operator(c, "ivan", False) is None
    with pytest.raises(Forbidden):
        cases.check_operator(c, "olga", False)
    assert cases.check_operator(c, "olga", True) == "ivan"
    r = cases.resolve(c, D.KEEP, "olga", "", T0, takeover_from="ivan")
    assert r.assignee == "olga" and r.resolution.takeover_from == "ivan"


def test_case_remembers_payment_action_and_auto_close() -> None:
    c = cases.payment_case("case_1", CaseKind.PAYMENT_HOLD, payment(), T0)
    assert c.payment_action == PA.HOLD
    closed = cases.auto_close(c, "payment cancelled by the customer", T0)
    assert closed.status == CaseStatus.RESOLVED and closed.resolution.auto and closed.resolution.decision is None
    assert cases.auto_close(closed, "other", T0) is closed
