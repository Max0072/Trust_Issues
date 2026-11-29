"""POST /demo/reset: guard (and through it the core) first, then the bank's own memory; refusal → JSON error."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from demo_bank.server import Settings, create_app

BANK = "bank-key-for-tests"
OPER = "operator-key-for-tests"


def _app(status: int, body: dict, calls: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json=body)

    return create_app(Settings(guard_url="http://guard.test", bank_key=BANK, operator_key=OPER),
                      transport=httpx.MockTransport(handler))


def test_reset_calls_guard_with_bank_key_and_clears_own_memory() -> None:
    calls: list[httpx.Request] = []
    app = _app(200, {"reset": True, "removed": {"cases": 2}}, calls)
    app.state.bank.executions["pay_1"] = {"status": "EXECUTED"}
    with TestClient(app) as c:
        r = c.post("/demo/reset")
    assert r.status_code == 200, r.text
    assert r.json()["guard"]["removed"]["cases"] == 2 and r.json()["bank"]["executions"] == 1
    assert calls[0].url.path == "/v1/demo/reset" and calls[0].headers["x-api-key"] == BANK
    assert app.state.bank.executions == {}


def test_reset_refused_downstream_is_a_clear_error_and_keeps_memory() -> None:
    calls: list[httpx.Request] = []
    app = _app(404, {"error": "not_found", "message": "Not Found"}, calls)
    app.state.bank.executions["pay_1"] = {"status": "EXECUTED"}
    with TestClient(app) as c:
        r = c.post("/demo/reset")
    assert r.status_code == 502 and r.json()["error"] == "reset_refused" and r.json()["guard_status"] == 404
    assert app.state.bank.executions == {"pay_1": {"status": "EXECUTED"}}


def test_reset_with_fake_guard() -> None:
    app = create_app(Settings(fake=True))
    with TestClient(app) as c:
        fake = app.state.fake
        seeded = len(fake.cases)
        fake.payments["p"] = {}
        r = c.post("/demo/reset")
        assert r.status_code == 200 and r.json()["guard"]["removed"]["payments"] == 1
        assert fake.payments == {} and len(fake.cases) == seeded
