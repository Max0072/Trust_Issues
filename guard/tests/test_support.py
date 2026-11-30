"""guard.support: the "speed up the pause" request only creates a case and lifts nothing."""

from __future__ import annotations

import pytest

from guard import support
from guard.contracts import (
    CaseKind,
    CaseStatus,
    Conflict,
    PaymentAction as PA,
)
from helpers import T0, stopped_payment


def cooling():
    return stopped_payment(PA.COOLING_OFF)


def test_review_creates_case_with_elevated_priority() -> None:
    p = cooling()
    case, created = support.review_case(p, in_cooling_off=True, existing=None, new_case_id="case_1", now=T0)
    assert created and case.kind == CaseKind.REVIEW_REQUEST and case.priority == support.REVIEW_PRIORITY
    assert case.payment_id == p.payment_id and case.status == CaseStatus.OPEN


def test_repeat_returns_same_case() -> None:
    p = cooling()
    case, _ = support.review_case(p, in_cooling_off=True, existing=None, new_case_id="case_1", now=T0)
    again, created = support.review_case(p, in_cooling_off=True, existing=case, new_case_id="case_2", now=T0)
    assert not created and again.case_id == "case_1"


def test_only_during_pause() -> None:
    with pytest.raises(Conflict):
        support.review_case(cooling(), in_cooling_off=False, existing=None, new_case_id="c", now=T0)


def test_review_case_remembers_payment_action() -> None:
    case, _ = support.review_case(cooling(), in_cooling_off=True, existing=None, new_case_id="case_1", now=T0)
    assert case.payment_action == PA.COOLING_OFF
