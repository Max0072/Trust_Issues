"""guard.lifecycle: every transition on a fake clock."""

from __future__ import annotations

from datetime import timedelta

import pytest

from guard import lifecycle as lc
from guard.contracts import (
    ChallengeAnswer,
    Conflict,
    CoreDecision,
    FinalState,
    LifecyclePolicy,
    PaymentAction as PA,
    PaymentOp,
    PaymentRequest,
    PaymentStatus as S,
)
from helpers import T0, make_decision, request_body

POLICY = LifecyclePolicy(challenge_ttl_min=30, default_cooling_off_hours=24, confirm_window_hours=48)
REQ = PaymentRequest.model_validate(request_body())


def opened(action: PA, *, applied: PA | None = None, expires: int | None = None, hours: int | None = None):
    d = make_decision(REQ.payment_id, action, cooling_off_hours=hours)
    return lc.open_payment(REQ, CoreDecision(decision=d, applied_action=applied or action,
                                             expires_after_minutes=expires), None, POLICY, T0)


def test_allow_has_no_state() -> None:
    assert opened(PA.ALLOW) is None
    assert opened(PA.COOLING_OFF, applied=PA.ALLOW) is None  # SHADOW


def test_stored_record_has_no_iban() -> None:
    p = opened(PA.HOLD)
    assert "CY14" not in p.model_dump_json() and "0004" not in p.model_dump_json()
    assert p.creditor_name == "Student Mule" and p.creditor_country is None and p.creditor_iban_last4 is None
    assert [(e.event, e.actor, e.status) for e in p.history] == [("opened", "core", S.HOLD)]


def test_core_timing_and_questions_win() -> None:
    from guard.contracts import ChallengeInfo, ClientQuestion

    q = ClientQuestion(question_id="purpose", text="What is this transfer for?", options=["own_account", "other"])
    info = ChallengeInfo(flow_id="safe_account_scam", expires_after_minutes=5,
                         questions=[ClientQuestion(question_id="called_by", text="?", options=["nobody"])])
    d = make_decision(REQ.payment_id, PA.CHALLENGE)
    p = lc.open_payment(REQ, CoreDecision(decision=d, applied_action=PA.CHALLENGE, questions=[q],
                                          expires_at=T0 + timedelta(minutes=7)), info, POLICY, T0)
    assert [x.question_id for x in p.questions] == ["purpose"] and p.expires_at == T0 + timedelta(minutes=7)
    p = lc.open_payment(REQ, CoreDecision(decision=d, applied_action=PA.CHALLENGE), info, POLICY, T0)
    assert [x.question_id for x in p.questions] == ["called_by"] and p.expires_at == T0 + timedelta(minutes=5)

    d = make_decision(REQ.payment_id, PA.COOLING_OFF)
    cf = T0 + timedelta(hours=2)
    p = lc.open_payment(REQ, CoreDecision(decision=d, applied_action=PA.COOLING_OFF, can_confirm_from=cf,
                                          creditor_country="CY", creditor_iban_last4="0004"), None, POLICY, T0)
    assert p.confirm_from == cf and p.expires_at == cf + timedelta(hours=48)
    assert (p.creditor_country, p.creditor_iban_last4) == ("CY", "0004")


def test_history_follows_transitions() -> None:
    p = opened(PA.COOLING_OFF)
    p = lc.apply_operator(p, PaymentOp.RELEASE, POLICY, T0 + timedelta(minutes=5), "olga")
    p = lc.confirm(p, T0 + timedelta(minutes=6))
    assert [(e.event, e.status, e.operator) for e in p.history] == [
        ("opened", S.COOLING_OFF, None), ("operator_release", S.READY_TO_CONFIRM, "olga"),
        ("confirmed", S.CONFIRMED, None)]
    q, _ = lc.expire_if_due(opened(PA.CHALLENGE), T0 + timedelta(hours=1))
    assert q.history[-1].event == "expired" and q.history[-1].at == T0 + timedelta(minutes=30)


def test_warn_confirm_immediately() -> None:
    p = opened(PA.WARN)
    assert lc.status(p, T0) == S.WARNED and lc.can_confirm(p, T0)
    q = lc.confirm(p, T0)
    assert lc.status(q, T0) == S.CONFIRMED and q.final == FinalState.CONFIRMED and lc.needs_outcome(q)
    assert lc.confirm(q, T0) is q  # repeat


def test_challenge_waits_and_expires() -> None:
    p = opened(PA.CHALLENGE)
    assert lc.status(p, T0) == S.AWAITING_ANSWERS and p.expires_at == T0 + timedelta(minutes=30)
    with pytest.raises(Conflict):
        lc.confirm(p, T0)
    later = T0 + timedelta(minutes=30)
    assert lc.status(p, later) == S.EXPIRED
    q, changed = lc.expire_if_due(p, later + timedelta(hours=5))
    assert changed and q.final == FinalState.EXPIRED and q.final_at == p.expires_at
    with pytest.raises(Conflict):
        lc.cancel(q, later)


def test_challenge_ttl_from_core_then_setting() -> None:
    assert opened(PA.CHALLENGE, expires=5).expires_at == T0 + timedelta(minutes=5)


def test_challenge_answered_then_confirm() -> None:
    p = opened(PA.CHALLENGE)
    ans = [ChallengeAnswer(question_id="called_by", value="nobody", answered_at=T0)]
    core = CoreDecision(decision=make_decision(REQ.payment_id, PA.CHALLENGE), applied_action=PA.CHALLENGE)
    t = T0 + timedelta(minutes=2)
    q, raised = lc.apply_core_update(p, core, ans, POLICY, t)
    assert not raised and lc.status(q, t) == S.READY_TO_CONFIRM and not lc.can_answer(q, t)
    assert lc.confirm(q, t).final == FinalState.CONFIRMED


def test_alarming_answer_raises_to_hold() -> None:
    p = opened(PA.CHALLENGE)
    core = CoreDecision(decision=make_decision(REQ.payment_id, PA.HOLD), applied_action=PA.HOLD)
    q, raised = lc.apply_core_update(p, core, [], POLICY, T0)
    assert raised and lc.status(q, T0) == S.HOLD and q.expires_at is None
    assert lc.status(q, T0 + timedelta(days=365)) == S.HOLD  # no deadline


def test_cooling_off_too_early_then_ok_then_deadline() -> None:
    p = opened(PA.COOLING_OFF, hours=24)
    assert lc.status(p, T0) == S.COOLING_OFF and lc.can_request_review(p, T0)
    with pytest.raises(Conflict, match="no earlier than"):
        lc.confirm(p, T0 + timedelta(hours=23, minutes=59))
    t = T0 + timedelta(hours=24)
    assert lc.status(p, t) == S.READY_TO_CONFIRM and not lc.can_request_review(p, t)
    deadline = T0 + timedelta(hours=24 + 48)
    assert p.expires_at == deadline and lc.status(p, deadline) == S.EXPIRED
    assert lc.confirm(p, t).final == FinalState.CONFIRMED


def test_cooling_off_default_hours() -> None:
    d = make_decision(REQ.payment_id, PA.COOLING_OFF).model_copy()
    d = d.model_copy(update={"action": d.action.model_copy(update={"cooling_off_hours": None})})
    p = lc.open_payment(REQ, CoreDecision(decision=d, applied_action=PA.COOLING_OFF), None, POLICY, T0)
    assert p.confirm_from == T0 + timedelta(hours=24)


def test_hold_and_operator_ops() -> None:
    p = opened(PA.HOLD)
    assert lc.status(p, T0) == S.HOLD
    with pytest.raises(Conflict):
        lc.confirm(p, T0)
    r = lc.apply_operator(p, PaymentOp.RELEASE, POLICY, T0)
    assert lc.status(r, T0) == S.READY_TO_CONFIRM and r.released_by_operator
    assert lc.apply_operator(p, PaymentOp.KEEP, POLICY, T0) is p
    rej = lc.apply_operator(p, PaymentOp.REJECT, POLICY, T0)
    assert lc.status(rej, T0) == S.REJECTED and lc.needs_outcome(rej)
    with pytest.raises(Conflict):
        lc.apply_operator(rej, PaymentOp.RELEASE, POLICY, T0)


def test_operator_release_and_hold_on_cooling_off() -> None:
    p = opened(PA.COOLING_OFF)
    r = lc.apply_operator(p, PaymentOp.RELEASE, POLICY, T0 + timedelta(minutes=10))
    assert lc.can_confirm(r, T0 + timedelta(minutes=10)) and r.expires_at == p.expires_at
    h = lc.apply_operator(p, PaymentOp.HOLD, POLICY, T0)
    assert lc.status(h, T0 + timedelta(days=30)) == S.HOLD


def test_cancel_any_open_state() -> None:
    for a in (PA.WARN, PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD):
        q = lc.cancel(opened(a), T0)
        assert lc.status(q, T0) == S.CANCELLED
        assert lc.cancel(q, T0) is q
    with pytest.raises(Conflict):
        lc.cancel(lc.confirm(opened(PA.WARN), T0), T0)


def test_mark_reported() -> None:
    q = lc.mark_reported(lc.cancel(opened(PA.WARN), T0))
    assert not lc.needs_outcome(q)


def test_warn_has_deadline_and_expires() -> None:
    """WARN is not open-ended: unconfirmed, it expires after confirm_window_hours; the outcome goes to the core."""
    p = opened(PA.WARN)
    assert p.expires_at == T0 + timedelta(hours=48)
    later = T0 + timedelta(hours=48)
    assert lc.status(p, later) == S.EXPIRED and not lc.can_confirm(p, later)
    q, changed = lc.expire_if_due(p, later)
    assert changed and q.final == FinalState.EXPIRED and lc.needs_outcome(q)


def test_operator_event_carries_case_id() -> None:
    p = lc.apply_operator(opened(PA.HOLD), PaymentOp.RELEASE, POLICY, T0, "olga", "case_000007")
    assert p.history[-1].case_id == "case_000007"
    assert lc.applied_by_case(p, "case_000007") and not lc.applied_by_case(p, "case_000008")


def test_outcome_rejected_is_not_reported_and_not_retried() -> None:
    q = lc.cancel(opened(PA.WARN), T0)
    r = lc.mark_outcome_rejected(q, 409, "a different outcome is already recorded", T0)
    assert not r.outcome_reported and r.outcome_rejected.core_status == 409
    assert not lc.needs_outcome(r)
