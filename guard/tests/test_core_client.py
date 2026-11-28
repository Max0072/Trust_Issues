"""guard.core_client на подставном транспорте httpx: пути, тела, ошибки, разбор ответа."""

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
    """Ответ ядра без applied_action (старое ядро), если поле не передано явно."""
    data = make_decision("pay_1", action).model_dump(mode="json")
    data.pop("applied_action", None)
    return {**data, **extra}


def test_decide_sends_key_and_parses() -> None:
    c, seen = client_with(lambda r: httpx.Response(200, json=decision_json(applied_action="ALLOW")))
    d = c.decide(PaymentRequest.model_validate(request_body()))
    assert seen[0].url.path == "/v1/decision" and seen[0].headers["X-API-Key"] == "core-key"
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
    paths = [r.url.path for r in seen]
    assert paths == ["/v1/decision/dec_1/answers", "/v1/payments/pay_1/outcome", "/v1/labels", "/v1/watchlist"]
    assert json.loads(seen[1].content)["outcome"] == "EXECUTED"
    assert json.loads(seen[2].content)["labels"][0]["label"] == "MULE"
    assert "iban_hash" not in json.loads(seen[3].content)


def test_errors() -> None:
    c, _ = client_with(lambda r: httpx.Response(404, json={"error": "not_found", "message": "нет решения"}))
    with pytest.raises(CoreRejected, match="нет решения") as e:
        c.report_outcome("pay_1", "EXECUTED", T0)
    assert e.value.core_status == 404
    c, _ = client_with(lambda r: httpx.Response(500, json={}))
    with pytest.raises(CoreUnavailable):
        c.decide(PaymentRequest.model_validate(request_body()))

    def boom(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout", request=r)
    c, _ = client_with(boom)
    with pytest.raises(CoreUnavailable, match="вовремя"):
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
        {"question_id": "called_by", "text": "Вам звонили?",
         "answers": [{"code": "nobody", "alarming": False}, {"code": "bank_police_support", "alarming": True}]}]}}}
    c, seen = client_with(lambda r: httpx.Response(200, json=cfg))
    info = c.challenge_info(FlowId.SAFE_ACCOUNT_SCAM)
    assert seen[0].url.path == "/v1/decision-config" and info.expires_after_minutes == 15
    assert info.questions[0].options == ["nobody", "bank_police_support"]
    assert "alarming" not in info.model_dump_json()
    c, _ = client_with(lambda r: httpx.Response(404, json={"message": "нет конфигурации"}))
    assert c.challenge_info(FlowId.SAFE_ACCOUNT_SCAM) is None
