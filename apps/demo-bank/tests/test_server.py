"""Server tests: proxy to guard, key substitution, fake mode."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from demo_bank.fake import FakeGuard
from demo_bank.server import Settings, create_app, route_key

BANK = "bank-key-for-tests"
OPER = "operator-key-for-tests"


def payment(pid: str = "demo_1", amount: float = 48000.0) -> dict:
    return {
        "payment_id": pid, "customer_id": "cust_maria", "debtor_account_id": "acc_maria_cur", "amount": amount,
        "currency": "EUR", "creditor_iban": "LT601010012345678901", "creditor_name": "Secure Account Services",
        "remittance_info": "safe account", "payment_type": "SEPA_INSTANT", "vop_result": "MATCH",
        "vop_overridden": False, "channel": "MOBILE", "device_id": "dev_1",
        "session": {"session_id": "s1", "login_at": "2026-11-28T10:00:00Z", "payee_added_in_session": True},
        "requested_at": "2026-11-28T10:04:00Z",
    }


# ---------------------------------------------------------------------------
# Proxy
# ---------------------------------------------------------------------------


class Recorder:
    def __init__(self, status: int = 200, body: dict | None = None) -> None:
        self.calls: list[httpx.Request] = []
        self.status, self.body = status, body or {"ok": True}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        return httpx.Response(self.status, json=self.body)


@pytest.fixture
def proxied():
    rec = Recorder()
    app = create_app(Settings(guard_url="http://guard.test", bank_key=BANK, operator_key=OPER),
                     transport=httpx.MockTransport(rec))
    with TestClient(app) as c:
        yield c, rec


def test_bank_routes_get_bank_key_and_browser_key_is_dropped(proxied):
    c, rec = proxied
    r = c.post("/api/payments", json=payment(), headers={"X-API-Key": "from-browser"})
    assert r.status_code == 200 and r.json() == {"ok": True}
    req = rec.calls[-1]
    assert req.url == "http://guard.test/payments"
    assert req.headers["x-api-key"] == BANK
    assert json.loads(req.content)["payment_id"] == "demo_1"
    for path in ("/api/payments/demo_1/confirm", "/api/payments/demo_1/cancel",
                 "/api/payments/demo_1/review-request", "/api/payments/demo_1/answers"):
        c.post(path, json={})
        assert rec.calls[-1].headers["x-api-key"] == BANK
    c.get("/api/payments/demo_1")
    assert rec.calls[-1].method == "GET" and rec.calls[-1].headers["x-api-key"] == BANK


def test_operator_routes_get_operator_key_and_x_operator(proxied):
    c, rec = proxied
    c.get("/api/cases?status=OPEN&kind=PAYMENT_HOLD&limit=10", headers={"X-Operator": "anna", "X-API-Key": BANK})
    req = rec.calls[-1]
    assert req.url.path == "/cases" and req.url.params["status"] == "OPEN" and req.url.params["limit"] == "10"
    assert req.headers["x-api-key"] == OPER
    assert req.headers["x-operator"] == "anna"
    for method, path in (("GET", "/api/cases/case_00001"), ("POST", "/api/cases/case_00001/assign"),
                         ("POST", "/api/cases/case_00001/resolve"), ("GET", "/api/operator-log")):
        c.request(method, path, json={} if method == "POST" else None, headers={"X-Operator": "anna"})
        assert rec.calls[-1].headers["x-api-key"] == OPER, path


def test_unknown_routes_are_not_forwarded(proxied):
    c, rec = proxied
    for path in ("/api/v1/decision", "/api/cases/x/delete", "/api/payments/a/b/c", "/api/../admin", "/api/payments/bad id"):
        assert c.post(path, json={}).status_code == 404, path
    assert c.post("/api/cases", json={}).status_code != 404  # creating MULE_ALERT cases is a guard operator route
    n = len(rec.calls)
    c.get("/api/healthz")
    assert len(rec.calls) == n + 1 and "x-api-key" not in rec.calls[-1].headers


def test_keys_never_reach_the_browser(proxied):
    c, _ = proxied
    pages = [c.get("/").text, c.get("/demo/config").text, c.get("/static/app.js").text, c.get("/static/i18n.js").text]
    for text in pages:
        assert BANK not in text and OPER not in text


def test_guard_status_and_body_are_passed_through():
    rec = Recorder(409, {"error": "conflict", "message": "nope"})
    app = create_app(Settings(guard_url="http://guard.test", bank_key=BANK, operator_key=OPER),
                     transport=httpx.MockTransport(rec))
    with TestClient(app) as c:
        r = c.post("/api/payments/demo_1/confirm")
        assert r.status_code == 409 and r.json()["error"] == "conflict"


def test_guard_down_gives_502():
    def boom(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    app = create_app(Settings(guard_url="http://guard.test", bank_key=BANK, operator_key=OPER),
                     transport=httpx.MockTransport(boom))
    with TestClient(app) as c:
        r = c.get("/api/payments/demo_1")
        assert r.status_code == 502 and r.json()["error"] == "guard_unavailable"


def test_no_bank_side_memory(proxied):
    c, _ = proxied
    c.post("/api/payments", json=payment("demo_mem"))
    assert c.get("/demo/payments/demo_mem").status_code == 404  # the operator card comes from guard only


def test_route_key_table():
    s = Settings(bank_key="b", operator_key="o")
    assert route_key("payments", s) == ("bank", "b")
    assert route_key("payments/p1/review-request", s) == ("bank", "b")
    assert route_key("cases/c1/resolve", s) == ("operator", "o")
    assert route_key("operator-log", s) == ("operator", "o")
    assert route_key("healthz", s) == ("public", None)
    assert route_key("v1/labels", s) is None


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("DEMO_GUARD_URL", "http://g:9/")
    monkeypatch.setenv("DEMO_GUARD_BANK_KEY", "b")
    monkeypatch.setenv("DEMO_GUARD_OPERATOR_KEY", "o")
    monkeypatch.setenv("DEMO_FAKE", "1")
    monkeypatch.setenv("DEMO_FAKE_MODE", "shadow")
    s = Settings.from_env()
    assert (s.guard_url, s.bank_key, s.operator_key, s.fake, s.fake_mode) == ("http://g:9", "b", "o", True, "SHADOW")


# ---------------------------------------------------------------------------
# Fake mode
# ---------------------------------------------------------------------------


@pytest.fixture
def fake():
    app = create_app(Settings(fake=True, fake_cooling_off_s=60))
    with TestClient(app) as c:
        yield c, app.state.fake


OP = {"X-Operator": "anna"}


def test_fake_config_flag(fake):
    c, _ = fake
    assert c.get("/demo/config").json()["fake"] is True
    assert c.get("/api/healthz").json() == {"status": "ok", "fake": True, "core_mode": None, "core_mode_at": None}
    c.post("/api/payments", json=payment("m1", 100))
    assert c.get("/api/healthz").json()["core_mode"] == "LIVE"


@pytest.mark.parametrize("scenario,status", [("ALLOW", "ALLOWED"), ("WARN", "WARNED"), ("CHALLENGE", "AWAITING_ANSWERS"),
                                              ("COOLING_OFF", "COOLING_OFF"), ("HOLD", "HOLD")])
def test_fake_scenarios_by_header(fake, scenario, status):
    c, _ = fake
    r = c.post("/api/payments", json=payment(f"p_{scenario}", 100), headers={"X-Demo-Scenario": scenario})
    assert r.status_code == 200
    v = r.json()
    assert v["status"] == status and v["applied_action"] == scenario
    if scenario != "ALLOW":
        assert c.get(f"/api/payments/p_{scenario}").json()["status"] == status


def test_fake_scenario_by_amount(fake):
    c, _ = fake
    got = [c.post("/api/payments", json=payment(f"a{i}", a)).json()["status"]
           for i, a in enumerate((100, 900, 4200, 15000, 48000))]
    assert got == ["ALLOWED", "WARNED", "AWAITING_ANSWERS", "COOLING_OFF", "HOLD"]


def test_fake_repeat_payment_is_idempotent(fake):
    c, _ = fake
    a = c.post("/api/payments", json=payment("rep", 15000)).json()
    b = c.post("/api/payments", json=payment("rep", 15000)).json()
    assert a["decision_id"] == b["decision_id"]


def test_fake_warn_confirm(fake):
    c, _ = fake
    v = c.post("/api/payments", json=payment("w", 900)).json()
    assert v["can_confirm"] and [r["code"] for r in v["show"]["reasons"]] == ["NEW_PAYEE", "INSTANT_PAYMENT"]
    assert set(v["show"]["reasons"][0]) == {"code", "text"} and "notify_trusted_contact" not in v["show"]
    v = c.post("/api/payments/w/confirm").json()
    assert v["status"] == "CONFIRMED" and v["passes"] is True
    assert c.post("/api/payments/w/cancel").status_code == 409


def test_fake_challenge_honest_and_alarming(fake):
    c, g = fake
    v = c.post("/api/payments", json=payment("ch", 4200)).json()
    qs = v["show"]["questions"]
    assert v["can_answer"] and [q["question_id"] for q in qs] == ["called_by", "purpose", "helper"]
    assert all(not o.startswith("!") for q in qs for o in q["options"])
    now = "2026-11-28T10:05:00Z"
    ok = c.post("/api/payments/ch/answers", json={"answers": [
        {"question_id": "called_by", "value": "no", "answered_at": now},
        {"question_id": "purpose", "value": "family", "answered_at": now},
        {"question_id": "helper", "value": "no", "answered_at": now}]}).json()
    assert ok["status"] == "READY_TO_CONFIRM" and ok["can_confirm"]
    assert c.post("/api/payments/ch/answers", json={"answers": [{"question_id": "helper", "value": "no",
                                                                   "answered_at": now}]}).status_code == 409

    c.post("/api/payments", json=payment("ch2", 4200))
    bad = c.post("/api/payments/ch2/answers", json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": now}]}).json()
    assert bad["status"] == "HOLD" and bad["case_ids"]
    case = c.get(f"/api/cases/{bad['case_ids'][0]}", headers=OP).json()["case"]
    assert case["kind"] == "ALARMING_ANSWER" and case["reasons"][0]["code"] == "CUSTOMER_ANSWER"


def test_fake_cooling_off_countdown_review_and_release(fake):
    c, g = fake
    t0 = datetime.now(timezone.utc)
    g.clock = lambda: t0
    v = c.post("/api/payments", json=payment("co", 15000)).json()
    assert v["status"] == "COOLING_OFF" and not v["can_confirm"] and v["can_request_review"]
    assert datetime.fromisoformat(v["show"]["confirm_from"].replace("Z", "+00:00")) == t0 + timedelta(seconds=60)
    assert c.post("/api/payments/co/confirm").status_code == 409

    r = c.post("/api/payments/co/review-request").json()
    assert r["created"] is True and r["payment"]["review_case_id"] == r["case_id"]
    assert c.post("/api/payments/co/review-request").json()["created"] is False
    cid = r["case_id"]
    case = c.get(f"/api/cases/{cid}", headers=OP).json()
    assert case["case"]["kind"] == "REVIEW_REQUEST" and case["payment"]["status"] == "COOLING_OFF"
    assert c.post(f"/api/cases/{cid}/resolve", json={"decision": "fraud_confirmed"}, headers=OP).status_code == 400

    assert c.post(f"/api/cases/{cid}/assign", json={}, headers=OP).json()["status"] == "IN_PROGRESS"
    res = c.post(f"/api/cases/{cid}/resolve", json={"decision": "release", "comment": "called client"}, headers=OP).json()
    assert res["case"]["status"] == "RESOLVED" and res["payment"]["status"] == "READY_TO_CONFIRM"
    assert c.post("/api/payments/co/confirm").json()["status"] == "CONFIRMED"

    log = c.get("/api/operator-log", params={"case_id": cid}, headers=OP).json()["items"]
    assert [e["action"] for e in log] == ["resolve", "assign"] and log[0]["comment"] == "called client"


def test_fake_cooling_off_ends_by_time_and_expires(fake):
    c, g = fake
    t0 = datetime.now(timezone.utc)
    g.clock = lambda: t0
    c.post("/api/payments", json=payment("co2", 15000))
    g.clock = lambda: t0 + timedelta(seconds=61)
    assert c.get("/api/payments/co2").json()["status"] == "READY_TO_CONFIRM"
    g.clock = lambda: t0 + timedelta(days=3)
    assert c.get("/api/payments/co2").json()["status"] == "EXPIRED"


def test_fake_hold_case_fraud_rejects(fake):
    c, _ = fake
    v = c.post("/api/payments", json=payment("ho", 48000)).json()
    assert v["status"] == "HOLD" and not v["can_confirm"]
    cases = c.get("/api/cases", params={"kind": "PAYMENT_HOLD"}, headers=OP).json()
    assert cases["total"] == 1
    cid = cases["items"][0]["case_id"]
    res = c.post(f"/api/cases/{cid}/resolve", json={"decision": "fraud_confirmed"}, headers=OP).json()
    assert res["payment"]["status"] == "REJECTED" and res["sent"] == {"label": "FRAUD", "watchlist": True}
    assert c.get("/api/cases", params={"status": "RESOLVED"}, headers=OP).json()["total"] == 1


def test_fake_operator_needs_x_operator_and_queue_order(fake):
    c, _ = fake
    c.post("/api/payments", json=payment("q1", 48000))
    assert c.post("/api/cases/case_00001/assign", json={}).status_code == 400
    items = c.get("/api/cases", headers=OP).json()["items"]
    assert [i["kind"] for i in items][:2] == ["PAYMENT_HOLD", "MULE_ALERT"]  # seeded mule alert, lower priority
    mule = next(i for i in items if i["kind"] == "MULE_ALERT")
    r = c.post(f"/api/cases/{mule['case_id']}/resolve", json={"decision": "mule_confirmed"}, headers=OP).json()
    assert r["sent"] == {"label": "MULE", "watchlist": True}


def test_fake_guard_unit_bad_input():
    g = FakeGuard(seed=False)
    assert g.handle("POST", "payments", {}, b"not json")[0] == 422
    assert g.handle("GET", "payments/none", {}, b"")[0] == 404
    assert g.handle("GET", "nothing", {}, b"")[0] == 404


def test_fake_case_card_is_structured(fake):
    c, _ = fake
    c.post("/api/payments", json=payment("cc", 4200))
    now = "2026-11-28T10:05:00Z"
    c.post("/api/payments/cc/answers", json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": now}]})
    items = c.get("/api/cases", params={"kind": "ALARMING_ANSWER"}, headers=OP).json()["items"]
    assert (items[0]["amount"], items[0]["currency"], items[0]["core_decision"]) == (4200.0, "EUR", "HOLD")
    d = c.get(f"/api/cases/{items[0]['case_id']}", headers=OP).json()
    card = d["card"]
    assert (card["amount"], card["currency"], card["creditor_name"]) == (4200.0, "EUR", "Secure Account Services")
    assert (card["creditor_country"], card["creditor_iban_masked"]) == ("LT", "•••• 8901")
    assert "LT601010012345678901" not in json.dumps(d)
    assert card["answers"][0]["question_id"] == "called_by" and card["reasons"][0]["code"] == "CUSTOMER_ANSWER"
    assert [(e["event"], e["status"]) for e in card["history"]] == [
        ("opened", "AWAITING_ANSWERS"), ("raised_by_answers", "HOLD")]


def test_fake_shadow_mode_passes_payments():
    app = create_app(Settings(fake=True, fake_mode="SHADOW"))
    with TestClient(app) as c:
        v = c.post("/api/payments", json=payment("sh", 48000)).json()
        assert (v["status"], v["decision"], v["applied_action"], v["mode"]) == ("ALLOWED", "HOLD", "ALLOW", "SHADOW")
        assert c.get("/api/healthz").json()["core_mode"] == "SHADOW"
        assert c.get("/api/cases", params={"kind": "PAYMENT_HOLD"}, headers=OP).json()["total"] == 0


def test_ui_has_no_false_claims_or_text_parsing(fake):
    c, _ = fake
    js = c.get("/static/app.js").text + c.get("/static/i18n.js").text
    html = c.get("/").text
    assert "trusted contact know" not in js and "will contact you" not in js
    assert "amountFromSummary" not in js and "REASON_TEXT_RU" not in js and ".summary" not in js
    assert not any("\u0400" <= ch <= "\u04ff" for ch in js)  # no Russian texts to match against
    assert "Shadow mode: decisions are logged, payments pass" in html and 'id="mode-badge"' in html
