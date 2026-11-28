"""JiniusClient на подставном транспорте: токен, ремиттансы, история, ошибки без секретов."""

from __future__ import annotations

import json
import logging

import pytest

from ti.sources.jinius import (
    JiniusClient,
    JiniusConfigError,
    JiniusError,
    JiniusPaymentStatus,
    JiniusSettings,
    parse_remittance,
)


def test_settings_from_env():
    s = JiniusSettings.from_env({"JINIUS_CLIENT_ID": "id", "JINIUS_CLIENT_SECRET": "sec",
                                 "JINIUS_BASE_URL": "https://x.test/v3/"})
    assert s.root == "https://x.test" and "sec" not in repr(s)
    with pytest.raises(JiniusConfigError) as e:
        JiniusSettings.from_env({"JINIUS_CLIENT_ID": "id"})
    assert "JINIUS_CLIENT_SECRET" in str(e.value)


def test_token_cached_and_refreshed(transport, J):
    now = [0.0]
    client = JiniusClient(JiniusSettings("https://jinius.test", "cid", J.SECRET), transport, clock=lambda: now[0])
    t1 = client.token()
    assert client.token() == t1 and transport.token_calls == 1
    body = transport.calls[0]["body"].decode()
    assert "grant_type=client_credentials" in body and "client_id=cid" in body
    now[0] = 280.0  # меньше 30 с до конца жизни токена
    assert client.token() != t1 and transport.token_calls == 2


def test_retry_once_on_401(client, transport):
    seen = []

    def route(call):
        seen.append(call["headers"]["Authorization"])
        return (401, {"StatusCode": 401, "Detail": "expired"}) if len(seen) == 1 else (200, {"status": "Submitted"})

    transport.routes[("GET", "/v3/remittances/P-1")] = route
    assert client.remittance_status("P-1") == {"status": "Submitted"}
    assert transport.token_calls == 2 and seen[0] != seen[1]


def test_empty_list_404_is_empty(client, transport):
    transport.routes[("GET", "/v3/remittances/sent/payments")] = (404, b"")
    assert client.sent_payments(batchNo="X") == []
    assert transport.calls[-1]["query"] == {"batchNo": "X"}


def test_submit_and_validate_multipart(client, transport, J):
    f = parse_remittance(J.remittance([J.line("R-1", J.IBAN_OLD)]))
    transport.routes[("POST", "/v3/remittances")] = (202, {"processingStatusId": "PS-42"})
    transport.routes[("POST", "/v3/remittances/filevalidation")] = (200, {"status": "ValidationSuccessful"})
    assert client.validate_remittance(f)["status"] == "ValidationSuccessful"
    assert client.submit_remittance(f, execution_method="Mass") == "PS-42"
    call = transport.calls[-1]
    assert call["headers"]["Content-Type"].startswith("multipart/form-data; boundary=")
    assert call["headers"]["Authorization"].startswith("Bearer ")
    body = call["body"]
    assert b'name="file"; filename="remittance.json"' in body and b'name="RemittanceExecutionMethod"' in body
    payload = body.split(b"\r\n\r\n", 2)[2].rsplit(b"\r\n--", 1)[0]
    assert json.loads(payload)["groupHeader"]["remittanceAdviceId"] == "TI-TEST-1"


def test_sent_payments_parsed(client, transport, J):
    transport.routes[("GET", "/v3/remittances/sent/payments")] = (200, {"items": [
        J.sent("A", J.IBAN_OLD), J.sent("B", J.IBAN_NEW, status="RejectedByUser"), {"junk": 1}]})
    ps = client.sent_payments()
    assert [(p.payment_reference, p.status) for p in ps] == [
        ("A", JiniusPaymentStatus.PAID), ("B", JiniusPaymentStatus.REJECTED_BY_USER)]
    assert ps[0].iban == J.IBAN_OLD and ps[0].supplier_vat == "23807060A"


def test_errors_and_logs_have_no_secrets_or_iban(client, transport, J, caplog):
    transport.routes[("GET", "/v3/remittances/payments/R-1")] = (
        400, {"StatusCode": 400, "Detail": f"InvalidField iban {J.IBAN_OLD}"})
    with caplog.at_level(logging.DEBUG, logger="ti.sources.jinius"):
        with pytest.raises(JiniusError) as e:
            client.payment("R-1")
    msg = str(e.value) + caplog.text
    assert e.value.status == 400 and "InvalidField" in msg
    for leak in (J.IBAN_OLD, J.SECRET, J.TOKEN):
        assert leak not in msg


def test_token_error(transport, J):
    transport.routes[("POST", "/oauth/token")] = (401, {"error": "unauthorized_client"})
    client = JiniusClient(JiniusSettings("https://jinius.test", "cid", J.SECRET), transport)
    with pytest.raises(JiniusError) as e:
        client.token()
    assert e.value.status == 401 and J.SECRET not in str(e.value)
