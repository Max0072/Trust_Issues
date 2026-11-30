"""guard.core_client on a fake httpx transport: paths, bodies, errors, response parsing."""

from __future__ import annotations

import json

import httpx
import pytest

from guard.contracts import (
    ChallengeAnswer,
    CoreRejected,
    CoreUnavailable,
    FlowId,
    LabelRow,
    PaymentAction as PA,
    PaymentRequest,
    WatchlistEntry,
)
from guard.core_client import HttpCoreClient, parse_decision
from helpers import T0, make_decision, request_body


def client_with(handler) -> tuple[HttpCoreClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    http = httpx.Client(base_url="http://core", transport=httpx.MockTransport(h))
    return HttpCoreClient("http://core", "core-key", client=http), seen


def decision_json(action: PA = PA.COOLING_OFF, **extra) -> dict:
    """Core response without applied_action (old core), unless the field is passed explicitly."""
    data = make_decision("pay_1", action).model_dump(mode="json")
    data.pop("applied_action", None)
    return {**data, **extra}


def test_decide_sends_key_and_parses() -> None:
    c, seen = client_with(lambda r: httpx.Response(200, json=decision_json(applied_action="ALLOW")))
    d = c.decide(PaymentRequest.model_validate(request_body()))
    assert seen[0].url.path == "/v1/serving/decisions" and seen[0].headers["X-API-Key"] == "core-key"
    assert d.decision.decision == PA.COOLING_OFF and d.applied_action == PA.ALLOW and d.applied_action_from_core


def test_parse_without_applied_action() -> None:
    assert parse_decision(decision_json()).applied_action == PA.COOLING_OFF
    assert parse_decision(decision_json(mode="SHADOW")).applied_action == PA.ALLOW
    assert parse_decision(decision_json(expires_after=5)).expires_after_minutes == 5
    with pytest.raises(CoreUnavailable):
        parse_decision({**decision_json(), "decision": "BLOCK"})


def test_answers_outcome_labels_watchlist_paths() -> None:
    c, seen = client_with(lambda r: httpx.Response(200, json=decision_json() if "answers" in r.url.path else {}))
    c.answer("dec_1", [ChallengeAnswer(question_id="q", value="v", answered_at=T0)])
    c.report_outcome("pay_1", "EXECUTED", T0)
    c.send_label(LabelRow(subject_type="ACCOUNT", subject_id="acc", label="MULE", event_time=T0, known_at=T0,
                          source="AML"))
    c.add_watchlist(WatchlistEntry(account_id="acc", reason="MULE_CONFIRMED", case_id="case_1", added_at=T0))
    c.add_watchlist(WatchlistEntry(payment_id="pay_1", decision_id="dec_1", reason="FRAUD_CONFIRMED",
                                   case_id="case_2", added_at=T0))
    paths = [r.url.path for r in seen]
    assert paths == ["/v1/serving/decisions/dec_1/answers", "/v1/serving/payments/pay_1/outcome", "/v1/serving/labels", "/v1/serving/watchlist",
                     "/v1/serving/watchlist"]
    assert json.loads(seen[1].content)["outcome"] == "EXECUTED"
    assert json.loads(seen[2].content)["labels"][0]["label"] == "MULE"
    acc, pay = json.loads(seen[3].content), json.loads(seen[4].content)
    assert acc == {"account_id": "acc", "source": "GUARD_OPERATOR", "reason": "MULE_CONFIRMED", "case_id": "case_1",
                   "added_at": "2026-11-27T14:05:00Z"}
    assert pay == {"payment_id": "pay_1", "source": "GUARD_OPERATOR", "reason": "FRAUD_CONFIRMED",
                   "case_id": "case_2", "added_at": "2026-11-27T14:05:00Z"}  # core: exactly one subject
    with pytest.raises(ValueError):
        WatchlistEntry(reason="X", case_id="c", added_at=T0)
    with pytest.raises(ValueError):
        WatchlistEntry(account_id="a", payment_id="p", reason="X", case_id="c", added_at=T0)


def test_parse_questions_and_deadlines_from_decision() -> None:
    q = [{"question_id": "called_by", "text": "Did someone call you?",
          "answers": [{"code": "nobody", "alarming": False}, {"code": "bank_police_support", "alarming": True}]}]
    d = parse_decision(decision_json(PA.CHALLENGE, questions=q, expires_at="2026-11-27T14:35:00Z",
                                     creditor_country="cy", creditor_iban_last4="0004"))
    assert [x.options for x in d.questions] == [["nobody", "bank_police_support"]]
    assert "alarming" not in d.model_dump_json() and d.expires_at.isoformat() == "2026-11-27T14:35:00+00:00"
    assert (d.creditor_country, d.creditor_iban_last4) == ("CY", "0004")
    base = decision_json(PA.COOLING_OFF)
    base["action"] = {**base["action"], "can_confirm_from": "2026-11-28T14:05:00Z",
                      "questions": [{"question_id": "purpose", "text": "What is this transfer for?", "options": ["own_account", "!x"]}]}
    d = parse_decision(base)
    assert d.can_confirm_from.isoformat().startswith("2026-11-28T14:05") and d.questions[0].options == ["own_account", "x"]
    d = parse_decision(decision_json(PA.COOLING_OFF))
    assert (d.questions, d.expires_at, d.can_confirm_from, d.creditor_country) == (None, None, None, None)


def test_errors() -> None:
    c, _ = client_with(lambda r: httpx.Response(404, json={"error": "not_found", "message": "no decision"}))
    with pytest.raises(CoreRejected, match="no decision") as e:
        c.report_outcome("pay_1", "EXECUTED", T0)
    assert e.value.core_status == 404
    c, _ = client_with(lambda r: httpx.Response(500, json={}))
    with pytest.raises(CoreUnavailable):
        c.decide(PaymentRequest.model_validate(request_body()))

    def boom(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout", request=r)
    c, _ = client_with(boom)
    with pytest.raises(CoreUnavailable, match="in time"):
        c.decide(PaymentRequest.model_validate(request_body()))

    def refused(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)
    c, _ = client_with(refused)
    with pytest.raises(CoreUnavailable):
        c.send_label(LabelRow(subject_type="ACCOUNT", subject_id="a", label="MULE", event_time=T0, known_at=T0,
                              source="AML"))
    assert c.challenge_info(FlowId.SAFE_ACCOUNT_SCAM) is None


def test_challenge_info_hides_alarming_flag() -> None:
    cfg = {"challenge": {"expires_after_minutes": 15, "flows": {"safe_account_scam": [
        {"question_id": "called_by", "text": "Did someone call you?",
         "answers": [{"code": "nobody", "alarming": False}, {"code": "bank_police_support", "alarming": True}]}]}}}
    c, seen = client_with(lambda r: httpx.Response(200, json=cfg))
    info = c.challenge_info(FlowId.SAFE_ACCOUNT_SCAM)
    assert seen[0].url.path == "/v1/settings/decision-config" and info.expires_after_minutes == 15
    assert info.questions[0].options == ["nobody", "bank_police_support"]
    assert "alarming" not in info.model_dump_json()
    c, _ = client_with(lambda r: httpx.Response(404, json={"message": "no configuration"}))
    assert c.challenge_info(FlowId.SAFE_ACCOUNT_SCAM) is None
