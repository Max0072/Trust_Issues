"""Server tests: per-screen proxy to guard, key substitution, payment execution in the bank, fake mode."""

from __future__ import annotations

import json
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import httpx
import pytest
from fastapi.testclient import TestClient

from demo_bank import bank as bank_mod
from demo_bank.fake import FakeGuard
from demo_bank.server import Settings, create_app, route_key
from ti.sources import boc

BANK = "bank-key-for-tests"
OPER = "operator-key-for-tests"


SAFE_IBAN = "CY82002000000000770000000005"
"""Alex's account: the payee of the "safe account" control case (demo dataset, despina_safe_account)."""


def payment(pid: str = "demo_1", amount: float = 48000.0, customer: str = "test_outsider") -> dict:
    """A "safe account"-like transfer. By default from a customer the bank's database does not know, so the fake
    guard decides by amount (``fake.pick``); ``customer="demo_despina"`` — the bank's customer, decided by its rules."""
    return {
        "payment_id": pid, "customer_id": customer, "debtor_account_id": "demo_acc_despina_cur", "amount": amount,
        "currency": "EUR", "creditor_iban": SAFE_IBAN, "creditor_name": "Alex Ioannou",
        "remittance_info": None, "payment_type": "INTERNAL", "vop_result": "MATCH",
        "vop_overridden": False, "channel": "MOBILE", "device_id": "demo_dev_despina",
        "session": {"session_id": "s1", "login_at": "2026-11-28T10:00:00Z", "payee_added_in_session": True,
                    "iban_pasted": True, "on_active_call": True},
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
    r = c.post("/api/bank/v1/payments", json=payment(), headers={"X-API-Key": "from-browser"})
    assert r.status_code == 200 and r.json() == {"ok": True}
    req = rec.calls[-1]
    assert req.url == "http://guard.test/v1/payments"
    assert req.headers["x-api-key"] == BANK
    assert json.loads(req.content)["payment_id"] == "demo_1"
    for path in ("/api/bank/v1/payments/demo_1/confirm", "/api/bank/v1/payments/demo_1/cancel",
                 "/api/bank/v1/payments/demo_1/review-request", "/api/bank/v1/payments/demo_1/answers"):
        c.post(path, json={})
        assert rec.calls[-1].headers["x-api-key"] == BANK
    c.get("/api/bank/v1/payments/demo_1")
    assert rec.calls[-1].method == "GET" and rec.calls[-1].headers["x-api-key"] == BANK


def test_operator_routes_get_operator_key_and_server_side_operator_name(proxied):
    c, rec = proxied
    c.get("/api/operator/v1/cases?status=OPEN&kind=PAYMENT_HOLD&limit=10", headers={"X-Operator": "anna", "X-API-Key": BANK})
    req = rec.calls[-1]
    assert req.url.path == "/v1/cases" and req.url.params["status"] == "OPEN" and req.url.params["limit"] == "10"
    assert req.headers["x-api-key"] == OPER
    assert req.headers["x-operator"] == "demo.operator"  # from DEMO_OPERATOR_NAME, never from the browser
    for method, path in (("GET", "/api/operator/v1/cases/case_00001"), ("POST", "/api/operator/v1/cases/case_00001/assign"),
                         ("POST", "/api/operator/v1/cases/case_00001/resolve"), ("GET", "/api/operator/v1/operator-log")):
        c.request(method, path, json={} if method == "POST" else None, headers={"X-Operator": "mallory"})
        assert rec.calls[-1].headers["x-api-key"] == OPER, path
        assert rec.calls[-1].headers["x-operator"] == "demo.operator", path


def test_operator_name_setting():
    rec = Recorder()
    app = create_app(Settings(guard_url="http://guard.test", operator_key=OPER, operator_name="ops.kim"),
                     transport=httpx.MockTransport(rec))
    with TestClient(app) as c:
        assert c.get("/demo/config").json()["operator"] == "ops.kim"
        c.get("/api/operator/v1/cases")
        assert rec.calls[-1].headers["x-operator"] == "ops.kim"


def test_each_screen_reaches_only_its_own_guard_routes(proxied):
    c, rec = proxied
    n = len(rec.calls)
    # client screen: no operator routes
    for method, path in (("GET", "/api/bank/v1/cases"), ("POST", "/api/bank/v1/cases/case_00001/resolve"),
                         ("GET", "/api/bank/v1/operator-log")):
        assert c.request(method, path, json={} if method == "POST" else None).status_code == 404, path
    # operator screen: no bank routes
    for method, path in (("POST", "/api/operator/v1/payments"), ("POST", "/api/operator/v1/payments/demo_1/confirm"),
                         ("GET", "/api/operator/v1/payments/demo_1")):
        assert c.request(method, path, json={} if method == "POST" else None).status_code == 404, path
    # the old shared prefix is gone
    assert c.post("/api/v1/payments", json=payment()).status_code == 404
    assert c.get("/api/v1/cases").status_code == 404
    assert len(rec.calls) == n


def test_creating_cases_through_the_proxy_is_forbidden(proxied):
    c, rec = proxied
    n = len(rec.calls)
    alert = {"alert": {"alert_id": "a1", "account_id": "acc_x", "mule_score": 0.99}}
    assert c.post("/api/operator/v1/cases", json=alert).status_code == 404
    assert c.post("/api/bank/v1/cases", json=alert).status_code == 404
    assert len(rec.calls) == n
    c.get("/api/operator/v1/cases")  # listing is still allowed
    assert rec.calls[-1].method == "GET"


def test_unknown_routes_are_not_forwarded(proxied):
    c, rec = proxied
    for path in ("/api/v1/serving/decisions", "/api/bank/v1/serving/decisions", "/api/operator/v1/cases/x/delete",
                 "/api/bank/v1/payments/a/b/c", "/api/../admin", "/api/bank/v1/payments/bad id", "/api/admin/v1/payments"):
        assert c.post(path, json={}).status_code == 404, path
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
        r = c.post("/api/bank/v1/payments/demo_1/confirm")
        assert r.status_code == 409 and r.json()["error"] == "conflict"
        assert "execution" not in r.json()


def test_guard_down_gives_502():
    def boom(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    app = create_app(Settings(guard_url="http://guard.test", bank_key=BANK, operator_key=OPER),
                     transport=httpx.MockTransport(boom))
    with TestClient(app) as c:
        r = c.get("/api/bank/v1/payments/demo_1")
        assert r.status_code == 502 and r.json()["error"] == "guard_unavailable"


def test_operator_card_comes_from_guard_only(proxied):
    c, _ = proxied
    c.post("/api/bank/v1/payments", json=payment("demo_mem"))
    assert c.get("/demo/payments/demo_mem").status_code == 404


def test_route_key_table():
    s = Settings(bank_key="b", operator_key="o")
    assert route_key("bank", "POST", "v1/payments", s) == "b"
    assert route_key("bank", "POST", "v1/payments/p1/review-request", s) == "b"
    assert route_key("bank", "POST", "v1/cases/c1/resolve", s) is None
    assert route_key("operator", "POST", "v1/cases/c1/resolve", s) == "o"
    assert route_key("operator", "GET", "v1/operator-log", s) == "o"
    assert route_key("operator", "GET", "v1/cases", s) == "o"
    assert route_key("operator", "POST", "v1/cases", s) is None
    assert route_key("operator", "GET", "v1/payments/p1", s) is None
    assert route_key("bank", "GET", "healthz", s) == ""
    assert route_key("bank", "POST", "v1/labels", s) is None
    assert route_key("operator", "GET", "v1/payments/unscreened", s) == "o"
    assert route_key("operator", "POST", "v1/payments/unscreened", s) is None
    assert route_key("bank", "GET", "v1/payments/unscreened", s) is None


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("DEMO_GUARD_URL", "http://g:9/")
    monkeypatch.setenv("DEMO_GUARD_BANK_KEY", "b")
    monkeypatch.setenv("DEMO_GUARD_OPERATOR_KEY", "o")
    monkeypatch.setenv("DEMO_FAKE", "1")
    monkeypatch.setenv("DEMO_FAKE_MODE", "shadow")
    monkeypatch.delenv("DEMO_OPERATOR_NAME", raising=False)
    for k in bank_mod.ENV_NAMES:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BOC_CLIENT_ID", "cid")
    s = Settings.from_env()
    assert (s.guard_url, s.bank_key, s.operator_key, s.fake, s.fake_mode) == ("http://g:9", "b", "o", True, "SHADOW")
    assert s.operator_name == "demo.operator" and s.boc_env == {"BOC_CLIENT_ID": "cid"}
    monkeypatch.setenv("DEMO_OPERATOR_NAME", " ops.kim ")
    assert Settings.from_env().operator_name == "ops.kim"


# ---------------------------------------------------------------------------
# Fake mode
# ---------------------------------------------------------------------------


@pytest.fixture
def fake():
    app = create_app(Settings(fake=True, fake_cooling_off_s=60))
    with TestClient(app) as c:
        yield c, app.state.fake


OP = {"X-Operator": "anna"}


def test_customers_come_from_the_bank_database(fake):
    """The default database is demo-clients-53: the three personas pinned first, then 50 more customers."""
    c, _ = fake
    cfg = c.get("/demo/config").json()
    assert "personas" not in cfg and cfg["customers_total"] == 53 and cfg["default_customer"] == "demo_despina"
    page = c.get("/demo/customers", params={"limit": 100}).json()
    assert page["total"] == 53 and len(page["items"]) == 53
    assert [(i["customer_id"], i["name"], i["full_name"], i["note"], i["pinned"]) for i in page["items"][:3]] == [
        ("demo_despina", "Despina", "Despina Georgiou", "78, retired", True),
        ("demo_andreas", "Andreas", "Andreas Constantinou", "41, self employed", True),
        ("demo_alex", "Alex", "Alex Ioannou", "20, student", True)]
    assert not any(i["pinned"] for i in page["items"][3:])
    despina = page["items"][0]
    assert (despina["age"], despina["occupation"], despina["segment"], despina["balance"], despina["payees"]) == (
        78, "retired", "RETAIL", 53946.08, 7)
    assert {i["segment"] for i in page["items"]} == {"RETAIL", "SME"}
    assert c.get("/demo/customers", params={"q": "sme"}).json()["total"] == 10
    assert c.get("/demo/customers", params={"q": "student"}).json()["total"] == 6
    two = c.get("/demo/customers", params={"limit": 2, "offset": 2}).json()
    assert (two["total"], two["items"][0]["customer_id"]) == (53, "demo_alex")
    assert c.get("/demo/customers/nobody").status_code == 404


def test_pinned_customers_setting(monkeypatch):
    from demo_bank.bankdb import BankDB

    db = BankDB(pinned=("demo_alex", "nobody"))
    items = db.customers(limit=100)["items"]
    assert items[0]["customer_id"] == "demo_alex" and items[0]["pinned"] and not items[1]["pinned"]
    monkeypatch.setenv("DEMO_PINNED_CUSTOMERS", "a, b")
    assert Settings.from_env().pinned == ("a", "b")


def test_profile_summary_quick_amounts_and_payee_details(fake):
    """The "who is this" card and the amount shortcuts come from the customer's payments to others."""
    c, _ = fake
    m = c.get("/demo/customers/demo_despina").json()
    assert m["payer"] == {"payments": 36, "median_amount": 70.6, "p95_amount": 123.0, "per_month": 6.3,
                            "channel": "MOBILE", "device_platform": "ANDROID"}
    assert m["quick_amounts"] == {"usual": 70.6, "large": 360.0, "almost_all": 48000.0}
    top = m["payees"][0]
    assert {k: top[k] for k in ("country", "bank_bic", "last_amount", "last_paid_at")} == {
        "country": "CY", "bank_bic": "ERBKCY2N", "last_amount": 43.21, "last_paid_at": "2026-11-19T11:52:15Z"}


def test_profile_account_balance_payees_from_data(fake):
    c, _ = fake
    p = c.get("/demo/customers/demo_andreas").json()
    assert p["account"] == {"account_id": "demo_acc_andreas_biz", "name": "Business account", "iban_last4": "0002",
                            "currency": "EUR", "balance": 55763.59}  # last balance_after of the account
    assert p["device_id"] == "demo_dev_andreas"
    top = p["payees"][0]
    assert (top["name"], top["iban"], top["payments"]) == ("Kition Olive Supplies Ltd", "CY10005000000000908453624619", 16)
    # Alex never paid the supplier: not one of his payees at all
    alex = c.get("/demo/customers/demo_alex").json()
    assert all("Kition" not in q["name"] for q in alex["payees"])
    saved = next(q for q in alex["payees"] if q["name"] == "Ticket Point Ltd")
    assert saved["payments"] == 0  # saved in the bank, never paid


def _tpl(p: dict, key: str) -> dict:
    return next(t for t in p["templates"] if t["key"] == key)


def test_templates_are_filled_from_the_customers_history(fake):
    c, _ = fake
    a = c.get("/demo/customers/demo_andreas").json()
    payees = {q["iban"]: q["payments"] for q in a["payees"]}
    usual = _tpl(a, "usual")["form"]
    assert (usual["name"], usual["iban"], usual["amount"]) == ("Kition Olive Supplies Ltd", "CY10005000000000908453624619",
                                                               11961.0)  # median of his 16 payments to it
    new = _tpl(a, "new_iban")["form"]
    assert new["name"] == usual["name"] and new["iban"] != usual["iban"] and payees.get(new["iban"], 0) == 0
    assert new["signals"]["iban_pasted"] is True
    buy = _tpl(a, "purchase")["form"]
    assert payees.get(buy["iban"], 0) == 0
    inv = _tpl(a, "investment")["form"]
    assert inv["name"] == "CoinVault Markets" and 0 < inv["amount"] <= a["account"]["balance"]
    safe = _tpl(a, "safe_account")["form"]
    assert safe["signals"]["on_active_call"] is True and safe["type"] == "INTERNAL"
    assert 0.8 * a["account"]["balance"] < safe["amount"] <= a["account"]["balance"]
    for t in a["templates"]:
        assert t["available"] and t["form"]["amount"] <= a["account"]["balance"]
    m = c.get("/demo/customers/demo_despina").json()
    assert (_tpl(m, "safe_account")["form"]["name"], _tpl(m, "safe_account")["form"]["amount"]) == ("Alex Ioannou", 48000.0)


def test_template_without_data_is_unavailable_with_reason(tmp_path):
    import shutil

    import pandas as pd

    from demo_bank.bankdb import BankDB, DEFAULT_DIR

    for f in DEFAULT_DIR.iterdir():
        shutil.copy(f, tmp_path / f.name)
    for name in ("payments", "transactions"):
        d = pd.read_parquet(tmp_path / f"{name}.parquet")
        d.iloc[0:0].to_parquet(tmp_path / f"{name}.parquet")
    p = BankDB(tmp_path).profile("demo_alex")
    t = {x["key"]: x for x in p["templates"]}
    assert not t["usual"]["available"] and "No past payments" in t["usual"]["reason"]
    assert not t["new_iban"]["available"] and t["usual"]["form"] is None
    assert p["account"]["balance"] == 1200.1  # no statement: the account's own balance


def test_fake_decides_by_the_banks_data(fake):
    """The fake guard's rules use what the bank knows: a paid payee passes, a new one warns, new details for a known
    name ask, a crypto platform pauses, a call holds."""
    c, _ = fake

    def send(pid: str, tpl: dict) -> str:
        f = tpl["form"]
        body = {**payment(pid, f["amount"], "demo_andreas"), "creditor_iban": f["iban"], "creditor_name": f["name"],
                "remittance_info": f["ref"] or None, "session": {"session_id": pid, "login_at": "2026-11-28T10:00:00Z",
                                                                 "payee_added_in_session": False, **f["signals"]}}
        return c.post("/api/bank/v1/payments", json=body).json()["applied_action"]

    a = c.get("/demo/customers/demo_andreas").json()
    got = {k: send(f"r_{k}", _tpl(a, k)) for k in ("usual", "new_iban", "purchase", "investment", "safe_account")}
    assert got == {"usual": "ALLOW", "new_iban": "CHALLENGE", "purchase": "WARN", "investment": "COOLING_OFF",
                   "safe_account": "HOLD"}
    # the header still forces the decision
    r = c.post("/api/bank/v1/payments", json=payment("forced", 10, "demo_andreas"), headers={"X-Demo-Scenario": "ALLOW"})
    assert r.json()["applied_action"] == "ALLOW"


EXPORT_KEY = "export-key-for-tests"


def test_export_for_the_service():
    from ti.sources import bank as src

    app = create_app(Settings(guard_url="http://guard.test", export_key=EXPORT_KEY),
                     transport=httpx.MockTransport(Recorder()))
    with TestClient(app) as c:
        assert c.get("/demo/config").json()["sync"] == {"skipped": False, "export": True, "loaded_at": None,
                                                         "customers": None, "fingerprint": None, "manifest_at": None}
        assert c.get("/bank/export/manifest").status_code == 401
        assert c.get("/bank/export/manifest", headers={"X-API-Key": "wrong"}).status_code == 401
        m = c.get("/bank/export/manifest", headers={"X-API-Key": EXPORT_KEY}).json()
        names = [f["name"] for f in m["files"]]
        assert "customers.parquet" in names and "control_cases.json" in names
        assert m["fingerprint"] == src.fingerprint({f["name"]: f["sha256"] for f in m["files"]})
        assert c.get("/bank/export/files/../server.py", headers={"X-API-Key": EXPORT_KEY}).status_code == 404
        assert c.get("/bank/export/files/nope.parquet", headers={"X-API-Key": EXPORT_KEY}).status_code == 404
        # the core's client against these routes: the files arrive and match the manifest
        def transport(url: str, headers, timeout: float) -> src.Response:
            r = c.get(url.replace("http://bank.test", ""), headers=dict(headers))
            return src.Response(r.status_code, r.content)

        client = src.BankClient(src.BankSettings(url="http://bank.test", key=EXPORT_KEY), transport)
        assert c.get("/demo/sync").json()["loaded_at"] is None
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            files, skipped = src.download(client, client.manifest(), Path(d))
            assert set(files) >= {"customers", "accounts", "control_cases"} and skipped == []
        s = c.get("/demo/sync").json()
        assert s["customers"] == 53 and s["loaded_at"] and s["fingerprint"] == m["fingerprint"]


def test_export_off_without_key_and_sync_skipped_in_fake(fake):
    c, _ = fake
    assert c.get("/demo/config").json()["sync"]["skipped"] is True
    assert c.get("/bank/export/manifest", headers={"X-API-Key": "x"}).status_code == 503


def test_bank_database_folder_from_env(monkeypatch):
    monkeypatch.setenv("DEMO_BANK_DATA", "/some/where")
    monkeypatch.setenv("DEMO_EXPORT_KEY", "k")
    s = Settings.from_env()
    assert (s.bank_data, s.export_key) == ("/some/where", "k")


def test_fake_seeded_mule_alert_is_alex(fake):
    c, _ = fake
    items = c.get("/api/operator/v1/cases", headers=OP).json()["items"]
    mule = next(i for i in items if i["kind"] == "MULE_ALERT")
    assert c.get(f"/api/operator/v1/cases/{mule['case_id']}", headers=OP).json()["case"]["account_id"] == "demo_acc_alex"


def test_fake_config_flag(fake):
    c, _ = fake
    assert c.get("/demo/config").json()["fake"] is True
    assert c.get("/api/healthz").json() == {
        "status": "ok", "fake": True, "core_mode": None, "core_mode_at": None, "fail_mode": "open",
        "core_link": {"state": "unknown", "at": None, "since": None}, "unscreened_since_start": 0}
    c.post("/api/bank/v1/payments", json=payment("m1", 100))
    assert c.get("/api/healthz").json()["core_mode"] == "LIVE"


@pytest.mark.parametrize("scenario,status", [("ALLOW", "ALLOWED"), ("WARN", "WARNED"), ("CHALLENGE", "AWAITING_ANSWERS"),
                                              ("COOLING_OFF", "COOLING_OFF"), ("HOLD", "HOLD")])
def test_fake_scenarios_by_header(fake, scenario, status):
    c, _ = fake
    r = c.post("/api/bank/v1/payments", json=payment(f"p_{scenario}", 100), headers={"X-Demo-Scenario": scenario})
    assert r.status_code == 200
    v = r.json()
    assert v["status"] == status and v["applied_action"] == scenario
    if scenario != "ALLOW":
        assert c.get(f"/api/bank/v1/payments/p_{scenario}").json()["status"] == status


def test_fake_scenario_by_amount(fake):
    c, _ = fake
    got = [c.post("/api/bank/v1/payments", json=payment(f"a{i}", a)).json()["status"]
           for i, a in enumerate((100, 900, 4200, 15000, 48000))]
    assert got == ["ALLOWED", "WARNED", "AWAITING_ANSWERS", "COOLING_OFF", "HOLD"]


def test_fake_repeat_payment_is_idempotent(fake):
    c, _ = fake
    a = c.post("/api/bank/v1/payments", json=payment("rep", 15000)).json()
    b = c.post("/api/bank/v1/payments", json=payment("rep", 15000)).json()
    assert a["decision_id"] == b["decision_id"]


def test_fake_warn_confirm(fake):
    c, _ = fake
    v = c.post("/api/bank/v1/payments", json=payment("w", 900)).json()
    assert v["can_confirm"] and [r["code"] for r in v["show"]["reasons"]] == ["NEW_PAYEE", "INSTANT_PAYMENT"]
    assert set(v["show"]["reasons"][0]) == {"code", "text"} and "notify_trusted_contact" not in v["show"]
    v = c.post("/api/bank/v1/payments/w/confirm").json()
    assert v["status"] == "CONFIRMED" and v["passes"] is True
    assert c.post("/api/bank/v1/payments/w/cancel").status_code == 409


def test_fake_challenge_honest_and_alarming(fake):
    c, g = fake
    v = c.post("/api/bank/v1/payments", json=payment("ch", 4200)).json()
    qs = v["show"]["questions"]
    assert v["can_answer"] and [q["question_id"] for q in qs] == ["called_by", "purpose", "helper"]
    assert all(not o.startswith("!") for q in qs for o in q["options"])
    now = "2026-11-28T10:05:00Z"
    ok = c.post("/api/bank/v1/payments/ch/answers", json={"answers": [
        {"question_id": "called_by", "value": "no", "answered_at": now},
        {"question_id": "purpose", "value": "family", "answered_at": now},
        {"question_id": "helper", "value": "no", "answered_at": now}]}).json()
    assert ok["status"] == "READY_TO_CONFIRM" and ok["can_confirm"]
    assert c.post("/api/bank/v1/payments/ch/answers", json={"answers": [{"question_id": "helper", "value": "no",
                                                                   "answered_at": now}]}).status_code == 409

    c.post("/api/bank/v1/payments", json=payment("ch2", 4200))
    bad = c.post("/api/bank/v1/payments/ch2/answers", json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": now}]}).json()
    assert bad["status"] == "HOLD" and bad["case_ids"]
    case = c.get(f"/api/operator/v1/cases/{bad['case_ids'][0]}", headers=OP).json()["case"]
    assert case["kind"] == "ALARMING_ANSWER" and case["reasons"][0]["code"] == "CUSTOMER_ANSWER"


def test_fake_cooling_off_countdown_review_and_release(fake):
    c, g = fake
    t0 = datetime.now(timezone.utc)
    g.clock = lambda: t0
    v = c.post("/api/bank/v1/payments", json=payment("co", 15000)).json()
    assert v["status"] == "COOLING_OFF" and not v["can_confirm"] and v["can_request_review"]
    assert datetime.fromisoformat(v["show"]["confirm_from"].replace("Z", "+00:00")) == t0 + timedelta(seconds=60)
    assert c.post("/api/bank/v1/payments/co/confirm").status_code == 409

    r = c.post("/api/bank/v1/payments/co/review-request").json()
    assert r["created"] is True and r["payment"]["review_case_id"] == r["case_id"]
    assert c.post("/api/bank/v1/payments/co/review-request").json()["created"] is False
    cid = r["case_id"]
    case = c.get(f"/api/operator/v1/cases/{cid}", headers=OP).json()
    assert case["case"]["kind"] == "REVIEW_REQUEST" and case["payment"]["status"] == "COOLING_OFF"
    assert c.post(f"/api/operator/v1/cases/{cid}/resolve", json={"decision": "fraud_confirmed"}, headers=OP).status_code == 400

    assert c.post(f"/api/operator/v1/cases/{cid}/assign", json={}, headers=OP).json()["status"] == "IN_PROGRESS"
    res = c.post(f"/api/operator/v1/cases/{cid}/resolve", json={"decision": "release", "comment": "called client"}, headers=OP).json()
    assert res["case"]["status"] == "RESOLVED" and res["payment"]["status"] == "READY_TO_CONFIRM"
    assert c.post("/api/bank/v1/payments/co/confirm").json()["status"] == "CONFIRMED"

    log = c.get("/api/operator/v1/operator-log", params={"case_id": cid}, headers=OP).json()["items"]
    assert [e["action"] for e in log] == ["resolve", "assign"] and log[0]["comment"] == "called client"


def test_fake_cooling_off_ends_by_time_and_expires(fake):
    c, g = fake
    t0 = datetime.now(timezone.utc)
    g.clock = lambda: t0
    c.post("/api/bank/v1/payments", json=payment("co2", 15000))
    g.clock = lambda: t0 + timedelta(seconds=61)
    assert c.get("/api/bank/v1/payments/co2").json()["status"] == "READY_TO_CONFIRM"
    g.clock = lambda: t0 + timedelta(days=3)
    assert c.get("/api/bank/v1/payments/co2").json()["status"] == "EXPIRED"


def test_fake_hold_case_fraud_rejects(fake):
    c, _ = fake
    v = c.post("/api/bank/v1/payments", json=payment("ho", 48000)).json()
    assert v["status"] == "HOLD" and not v["can_confirm"]
    cases = c.get("/api/operator/v1/cases", params={"kind": "PAYMENT_HOLD"}, headers=OP).json()
    assert cases["total"] == 1
    cid = cases["items"][0]["case_id"]
    res = c.post(f"/api/operator/v1/cases/{cid}/resolve", json={"decision": "fraud_confirmed"}, headers=OP).json()
    assert res["payment"]["status"] == "REJECTED" and res["sent"] == {"label": "FRAUD", "watchlist": True}
    assert c.get("/api/operator/v1/cases", params={"status": "RESOLVED"}, headers=OP).json()["total"] == 1


def test_fake_operator_name_from_settings_and_queue_order(fake):
    c, _ = fake
    c.post("/api/bank/v1/payments", json=payment("q1", 48000))
    a = c.post("/api/operator/v1/cases/case_00001/assign", json={}, headers={"X-Operator": "mallory"})
    assert a.status_code == 200 and a.json()["assignee"] == "demo.operator"
    log = c.get("/api/operator/v1/operator-log", params={"case_id": "case_00001"}).json()["items"]
    assert log[0]["operator"] == "demo.operator"
    items = c.get("/api/operator/v1/cases", headers=OP).json()["items"]
    assert [i["kind"] for i in items][:2] == ["PAYMENT_HOLD", "MULE_ALERT"]  # seeded mule alert, lower priority
    mule = next(i for i in items if i["kind"] == "MULE_ALERT")
    r = c.post(f"/api/operator/v1/cases/{mule['case_id']}/resolve", json={"decision": "mule_confirmed"}, headers=OP).json()
    assert r["sent"] == {"label": "MULE", "watchlist": True}


def test_fake_guard_unit_bad_input():
    g = FakeGuard(seed=False)
    assert g.handle("POST", "v1/payments", {}, b"not json")[0] == 422
    assert g.handle("GET", "v1/payments/none", {}, b"")[0] == 404
    assert g.handle("GET", "nothing", {}, b"")[0] == 404


def test_fake_case_card_is_structured(fake):
    c, _ = fake
    c.post("/api/bank/v1/payments", json=payment("cc", 4200))
    now = "2026-11-28T10:05:00Z"
    c.post("/api/bank/v1/payments/cc/answers", json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": now}]})
    items = c.get("/api/operator/v1/cases", params={"kind": "ALARMING_ANSWER"}, headers=OP).json()["items"]
    assert (items[0]["amount"], items[0]["currency"], items[0]["core_decision"]) == (4200.0, "EUR", "HOLD")
    d = c.get(f"/api/operator/v1/cases/{items[0]['case_id']}", headers=OP).json()
    card = d["card"]
    assert (card["amount"], card["currency"], card["creditor_name"]) == (4200.0, "EUR", "Alex Ioannou")
    assert (card["creditor_country"], card["creditor_iban_masked"]) == ("CY", "•••• 0005")
    assert SAFE_IBAN not in json.dumps(d)
    assert card["answers"][0]["question_id"] == "called_by" and card["reasons"][0]["code"] == "CUSTOMER_ANSWER"
    assert [(e["event"], e["status"]) for e in card["history"]] == [
        ("opened", "AWAITING_ANSWERS"), ("raised_by_answers", "HOLD")]


def test_fake_shadow_mode_passes_payments():
    app = create_app(Settings(fake=True, fake_mode="SHADOW"))
    with TestClient(app) as c:
        v = c.post("/api/bank/v1/payments", json=payment("sh", 48000)).json()
        assert (v["status"], v["decision"], v["applied_action"], v["mode"]) == ("ALLOWED", "HOLD", "ALLOW", "SHADOW")
        assert c.get("/api/healthz").json()["core_mode"] == "SHADOW"
        assert c.get("/api/operator/v1/cases", params={"kind": "PAYMENT_HOLD"}, headers=OP).json()["total"] == 0


def test_ui_has_no_false_claims_or_text_parsing(fake):
    c, _ = fake
    js = c.get("/static/app.js").text + c.get("/static/i18n.js").text
    html = c.get("/").text
    assert "trusted contact know" not in js and "will contact you" not in js
    assert "amountFromSummary" not in js and "REASON_TEXT_RU" not in js and ".summary" not in js
    assert not any("\u0400" <= ch <= "\u04ff" for ch in js)  # no Russian texts to match against
    assert "Shadow mode: decisions are logged, payments pass" in html and 'id="mode-badge"' in html


def test_fake_hold_keep_and_hold_keep_payment_in_queue(fake):
    """Review «Важно 4»: after hold/keep on a payment already in HOLD a new PAYMENT_HOLD case appears."""
    c, _ = fake
    c.post("/api/bank/v1/payments", json=payment("hk", 4200))
    now = "2026-11-28T10:05:00Z"
    v = c.post("/api/bank/v1/payments/hk/answers", json={"answers": [
        {"question_id": "called_by", "value": "bank_police_support", "answered_at": now}]}).json()
    assert v["status"] == "HOLD"
    first = v["case_ids"][0]
    for decision in ("keep", "hold"):
        res = c.post(f"/api/operator/v1/cases/{first}/resolve", json={"decision": decision}).json()
        assert res["case"]["status"] == "RESOLVED" and res["payment"]["status"] == "HOLD"
        open_cases = [x for x in c.get("/api/operator/v1/cases", params={"status": "OPEN"}).json()["items"]
                      if x["payment_id"] == "hk"]
        assert [x["kind"] for x in open_cases] == ["PAYMENT_HOLD"]
        assert open_cases[0]["case_id"] in res["payment"]["case_ids"]
        first = open_cases[0]["case_id"]
    # a decision that ends the HOLD does not leave an extra case behind
    res = c.post(f"/api/operator/v1/cases/{first}/resolve", json={"decision": "fraud_confirmed"}).json()
    assert res["payment"]["status"] == "REJECTED"
    assert not [x for x in c.get("/api/operator/v1/cases", params={"status": "OPEN"}).json()["items"]
                if x["payment_id"] == "hk"]


# ---------------------------------------------------------------------------
# Execution in the bank (BoC sandbox) after guard let the payment pass
# ---------------------------------------------------------------------------

BOC_SECRET = "very-secret-boc-value"
BOC_ENV = {
    "BOC_CLIENT_ID": "cid-test-boc",
    "BOC_CLIENT_SECRET": BOC_SECRET,
    "BOC_SUBSCRIPTION_ID": "Subid000001-1700000000000",
    "BOC_BASE_URL": "https://boc.test/sb/psd2",
    "BOC_REDIRECT_URI": "http://testserver/bank/boc/callback",
    "BOC_DEBTOR_ACCOUNT_ID": "351012345671",
}
IBAN = SAFE_IBAN


class FakeBoc:
    def __init__(self, *, execute_status: int = 200, initiate_status: int = 201) -> None:
        self.calls: list[tuple[str, str, dict[str, str], bytes | None]] = []
        self.execute_status, self.initiate_status = execute_status, initiate_status

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None,
                 timeout: float) -> boc.Response:
        path = urllib.parse.urlsplit(url).path
        self.calls.append((method, path, dict(headers), body))

        def ok(data: Any, status: int = 200) -> boc.Response:
            return boc.Response(status, json.dumps(data).encode())

        if path.endswith("/oauth2/token"):
            form = urllib.parse.parse_qs((body or b"").decode())
            tok = "user-token-xyz" if form.get("grant_type") == ["authorization_code"] else "app-token-xyz"
            return ok({"access_token": tok, "expires_in": 3600})
        if path.endswith("/jwssignverifyapi/sign"):
            return ok({"payload": "signed", "signatures": [{"protected": "p", "signature": "s"}]})
        if path.endswith("/v1/payments/initiate"):
            if self.initiate_status >= 400:
                return ok({"error": {"code": "999", "description": "rejected"}}, self.initiate_status)
            return ok({"payment": {"paymentId": "PAY123", "status": "PENDING"}, "authCodeNeeded": False},
                      self.initiate_status)
        if path.endswith("/execute"):
            if self.execute_status != 200:
                return ok({"error": {"code": "999", "description": "rejected"}}, self.execute_status)
            return ok({"code": "CPLT", "refNumber": "REF42"})
        return ok({"error": "unexpected"}, 404)

    def paths(self) -> list[str]:
        return [p for _, p, _, _ in self.calls]


def _bank_app(fake_boc: FakeBoc | None, env: dict | None = None):
    return create_app(Settings(fake=True, boc_env=dict(BOC_ENV if env is None else env)), boc_transport=fake_boc)


def _state(ex: dict) -> str:
    return urllib.parse.parse_qs(urllib.parse.urlsplit(ex["consent_url"]).query)["state"][0]


def _no_secrets(text: str) -> None:
    for s in (BOC_SECRET, "app-token-xyz", "user-token-xyz", IBAN):
        assert s not in text


def test_without_boc_env_execution_is_simulated(fake):
    c, _ = fake
    assert c.get("/demo/config").json()["bank_sandbox"] is False
    v = c.post("/api/bank/v1/payments", json=payment("sim", 100)).json()
    assert v["status"] == "ALLOWED" and v["passes"] is True
    assert v["execution"]["status"] == "SIMULATED"
    assert v["execution"]["text"] == "Executed (simulated — bank sandbox not configured)"
    assert c.get("/bank/payments/sim/execution").json()["status"] == "SIMULATED"
    js = c.get("/static/app.js").text
    assert "/api/bank" in js and "/api/operator" in js and "X-Operator" not in js


def test_allowed_payment_is_executed_after_consent(caplog):
    caplog.set_level("DEBUG")
    fb = FakeBoc()
    with TestClient(_bank_app(fb)) as c:
        assert c.get("/demo/config").json()["bank_sandbox"] is True
        r = c.post("/api/bank/v1/payments", json=payment("ex1", 100))
        ex = r.json()["execution"]
        assert ex["status"] == "AWAITING_CONSENT" and ex["bank_payment_id"] == "PAY123"
        assert "paymentid=PAY123" in ex["consent_url"] and "redirect_uri=http://testserver/bank/boc/callback" in ex["consent_url"]
        _no_secrets(r.text)
        init = next((h, b) for _, p, h, b in fb.calls if p.endswith("/initiate"))
        assert init[0]["customerDevice"] == "demo_dev_despina" and init[0]["customerSessionId"] == "s1"
        signed = next(b for _, p, _, b in fb.calls if p.endswith("/jwssignverifyapi/sign"))
        body = json.loads(signed)
        assert body["debtor"]["accountId"] == "351012345671" and body["creditor"]["accountId"] == IBAN
        assert body["transactionAmount"] == {"amount": 100.0, "currency": "EUR"}

        # repeated answers with passes=true do not start a second payment in the bank
        c.post("/api/bank/v1/payments", json=payment("ex1", 100))
        assert sum(p.endswith("/initiate") for p in fb.paths()) == 1

        page = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "consent-code"})
        assert page.status_code == 200 and "Payment executed" in page.text and "REF42" in page.text
        assert any(p.endswith("/PAY123/execute") for p in fb.paths())
        _no_secrets(page.text)
        st = c.get("/bank/payments/ex1/execution")
        assert st.json()["status"] == "EXECUTED" and st.json()["bank_reference"] == "REF42"
        assert st.json()["consent_url"] is None
        _no_secrets(st.text)

        # state is one-time
        again = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "consent-code"})
        assert again.status_code == 400 and "Payment not executed" in again.text
        assert sum(p.endswith("/execute") for p in fb.paths()) == 1
    _no_secrets(caplog.text)


def test_stopped_payment_is_not_executed_until_confirmed():
    fb = FakeBoc()
    with TestClient(_bank_app(fb)) as c:
        v = c.post("/api/bank/v1/payments", json=payment("w1", 900)).json()
        assert v["status"] == "WARNED" and "execution" not in v
        h = c.post("/api/bank/v1/payments", json=payment("h1", 48000)).json()
        assert h["status"] == "HOLD" and "execution" not in h
        assert fb.calls == []
        done = c.post("/api/bank/v1/payments/w1/confirm").json()
        assert done["status"] == "CONFIRMED" and done["execution"]["status"] == "AWAITING_CONSENT"
        assert c.get("/api/bank/v1/payments/w1").json()["execution"]["status"] == "AWAITING_CONSENT"
        assert sum(p.endswith("/initiate") for p in fb.paths()) == 1
        assert c.get("/bank/payments/h1/execution").status_code == 404


def test_shadow_mode_payment_is_executed():
    fb = FakeBoc()
    app = create_app(Settings(fake=True, fake_mode="SHADOW", boc_env=dict(BOC_ENV)), boc_transport=fb)
    with TestClient(app) as c:
        v = c.post("/api/bank/v1/payments", json=payment("sh2", 48000)).json()
        assert v["applied_action"] == "ALLOW" and v["execution"]["status"] == "AWAITING_CONSENT"


def test_callback_declined_expired_and_failed():
    fb = FakeBoc(execute_status=400)
    app = _bank_app(fb)
    with TestClient(app) as c:
        assert c.get("/bank/boc/callback", params={"code": "c"}).status_code == 400
        assert c.get("/bank/boc/callback", params={"state": "x" * 40, "code": "c"}).status_code == 400

        ex = c.post("/api/bank/v1/payments", json=payment("d1", 100)).json()["execution"]
        page = c.get("/bank/boc/callback", params={"state": _state(ex), "error": "access_denied"})
        assert page.status_code == 200 and "not authorised" in page.text
        assert c.get("/bank/payments/d1/execution").json()["status"] == "NOT_AUTHORISED"

        ex = c.post("/api/bank/v1/payments", json=payment("f1", 100)).json()["execution"]
        page = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "c"})
        assert page.status_code == 502 and "Payment not executed" in page.text
        assert c.get("/bank/payments/f1/execution").json()["status"] == "FAILED"

        t = [1000.0]
        app.state.bank.clock = lambda: t[0]
        ex = c.post("/api/bank/v1/payments", json=payment("e1", 100)).json()["execution"]
        t[0] += bank_mod.STATE_TTL_S + 1
        assert c.get("/bank/payments/e1/execution").json()["status"] == "EXPIRED"
        page = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "c"})
        assert page.status_code == 400 and "expired" in page.text
    assert sum(p.endswith("/execute") for p in fb.paths()) == 1  # only f1 reached execute


def test_initiate_failure_is_shown_not_hidden():
    fb = FakeBoc(initiate_status=500)
    with TestClient(_bank_app(fb)) as c:
        r = c.post("/api/bank/v1/payments", json=payment("i1", 100))
        assert r.status_code == 200 and r.json()["passes"] is True
        assert r.json()["execution"]["status"] == "FAILED"
        _no_secrets(r.text)


def test_incomplete_boc_env_means_simulated():
    env = {k: v for k, v in BOC_ENV.items() if k != "BOC_DEBTOR_ACCOUNT_ID"}
    fb = FakeBoc()
    with TestClient(_bank_app(fb, env)) as c:
        assert c.post("/api/bank/v1/payments", json=payment("s2", 100)).json()["execution"]["status"] == "SIMULATED"
    assert fb.calls == []
    assert bank_mod.missing_env(env) == ["BOC_DEBTOR_ACCOUNT_ID"]


# ---------------------------------------------------------------------------
# Core down: guard fail-open (PASSED_UNSCREENED)
# ---------------------------------------------------------------------------

UNSCREENED_VIEW = {
    "payment_id": "u1", "decision_id": None, "status": "PASSED_UNSCREENED", "decision": None, "applied_action": None,
    "mode": None, "passes": True, "unscreened_reason": "core_not_ready", "show": {"warning": False, "reasons": []},
    "case_ids": [], "outcome_reported": False, "undelivered": [{"what": "outcome", "message": "later"}],
}


def test_unscreened_payment_from_guard_is_executed():
    """Real guard (mocked): core down → guard 200 PASSED_UNSCREENED, passes → the bank executes it."""
    rec = Recorder(body=UNSCREENED_VIEW)
    app = create_app(Settings(guard_url="http://guard.test", bank_key=BANK, operator_key=OPER),
                     transport=httpx.MockTransport(rec))
    with TestClient(app) as c:
        r = c.post("/api/bank/v1/payments", json=payment("u1", 48000))
        assert r.status_code == 200
        v = r.json()
        assert v["status"] == "PASSED_UNSCREENED" and v["execution"]["status"] == "SIMULATED"
        assert c.get("/bank/payments/u1/execution").json()["status"] == "SIMULATED"


def test_unscreened_list_goes_to_operator_screen_only(proxied):
    c, rec = proxied
    n = len(rec.calls)
    assert c.get("/api/bank/v1/payments/unscreened").status_code == 404
    assert c.post("/api/operator/v1/payments/unscreened", json={}).status_code == 404
    assert len(rec.calls) == n
    c.get("/api/operator/v1/payments/unscreened", params={"limit": "5"})
    assert rec.calls[-1].url.path == "/v1/payments/unscreened" and rec.calls[-1].headers["x-api-key"] == OPER


def test_fake_core_down_passes_unscreened(fake):
    c, g = fake
    cases_before = c.get("/api/operator/v1/cases", headers=OP).json()["total"]
    r = c.post("/api/bank/v1/payments", json=payment("cd1", 48000), headers={"X-Demo-Scenario": "CORE_DOWN"})
    assert r.status_code == 200
    v = r.json()
    assert (v["status"], v["passes"], v["decision"], v["unscreened_reason"]) == \
        ("PASSED_UNSCREENED", True, None, "core_unavailable")
    assert v["execution"]["status"] == "SIMULATED"
    assert c.get("/api/bank/v1/payments/cd1").json()["status"] == "PASSED_UNSCREENED"
    assert c.post("/api/bank/v1/payments/cd1/confirm").status_code == 409
    assert c.get("/api/operator/v1/cases", headers=OP).json()["total"] == cases_before  # no case
    hz = c.get("/api/healthz").json()
    assert hz["core_link"]["state"] == "core_unavailable" and hz["unscreened_since_start"] == 1
    page = c.get("/api/operator/v1/payments/unscreened").json()
    assert page["total"] == 1 and page["since_start"] == 1 and page["items"][0]["payment_id"] == "cd1"
    assert SAFE_IBAN not in json.dumps(page)
    log = c.get("/api/operator/v1/operator-log").json()["items"]
    assert log[0]["action"] == "unscreened" and log[0]["payment_id"] == "cd1"
    # the core is back: the next payment is decided again
    c.post("/api/bank/v1/payments", json=payment("cd2", 100))
    assert c.get("/api/healthz").json()["core_link"]["state"] == "ok"


def test_ui_shows_unscreened_as_success_and_warns_operator(fake):
    c, _ = fake
    js, i18n = c.get("/static/app.js").text, c.get("/static/i18n.js").text
    assert "Fraud checks unavailable — payments pass unscreened" in i18n and "passed without screening" in i18n
    # client: an ordinary success screen for PASSED_UNSCREENED, the error screen stays for guard down / rejected
    case = js[js.index('case "PASSED_UNSCREENED"'):]
    case = case[:case.index("case ", 10)]
    assert 'state("green"' in case and "UNSCREENED.clientTitle" in case and "Service unavailable" not in case
    assert '"PASSED_UNSCREENED"' in js[:js.index("const app =")]  # final: no polling of the guard state
    # operator: banner from /healthz core_link and the unscreened list; demo controls show the result
    assert "unscreenedBanner" in js and "/v1/payments/unscreened" in js and "UNSCREENED.result" in js
    assert '["CORE_DOWN", "Core down"]' in i18n and "DEMO.fakeOptions" in js


# ---------------------------------------------------------------------------
# BoC errors and timeouts: the payment never stays "Sending…" / "Approve…"
# ---------------------------------------------------------------------------


class FlakyBoc(FakeBoc):
    """FakeBoc whose chosen routes time out, answer garbage or report a status."""

    def __init__(self, *, timeout_on: tuple[str, ...] = (), garbage_on: tuple[str, ...] = (),
                 status: str = "PENDING") -> None:
        super().__init__()
        self.timeout_on, self.garbage_on, self.status = timeout_on, garbage_on, status
        self.timeouts: list[float] = []

    def __call__(self, method, url, headers, body, timeout):
        path = urllib.parse.urlsplit(url).path
        self.timeouts.append(timeout)
        if any(path.endswith(t) for t in self.timeout_on):
            self.calls.append((method, path, dict(headers), body))
            raise boc.BocNetworkError("банк не ответил")
        if any(path.endswith(t) for t in self.garbage_on):
            self.calls.append((method, path, dict(headers), body))
            return boc.Response(200, b'{"payment": "not an object"}')
        if path.endswith("/status"):
            self.calls.append((method, path, dict(headers), body))
            return boc.Response(200, json.dumps({"payment": {"status": self.status}}).encode())
        return super().__call__(method, url, headers, body, timeout)


def test_initiate_timeout_or_odd_answer_ends_failed_with_short_timeout():
    for fb in (FlakyBoc(timeout_on=("/initiate",)), FlakyBoc(garbage_on=("/initiate",))):
        with TestClient(_bank_app(fb)) as c:
            r = c.post("/api/bank/v1/payments", json=payment("t1", 100))
            assert r.status_code == 200 and r.json()["execution"]["status"] == "FAILED"
            assert c.get("/bank/payments/t1/execution").json()["consent_url"] is None
        assert set(fb.timeouts) == {float(bank_mod.DEFAULT_TIMEOUT_S)}  # not the adapter's 20 s


def test_execute_timeout_checks_status_and_never_claims_nothing_left():
    # execute timed out, the bank says COMPLETED → executed
    fb = FlakyBoc(timeout_on=("/execute",), status="COMPLETED")
    with TestClient(_bank_app(fb)) as c:
        ex = c.post("/api/bank/v1/payments", json=payment("x1", 100)).json()["execution"]
        page = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "c"})
        assert page.status_code == 200 and "Payment executed" in page.text
        assert c.get("/bank/payments/x1/execution").json()["status"] == "EXECUTED"
    # execute timed out, status is still PENDING → UNCONFIRMED, not "no money left"
    fb = FlakyBoc(timeout_on=("/execute",))
    with TestClient(_bank_app(fb)) as c:
        ex = c.post("/api/bank/v1/payments", json=payment("x2", 100)).json()["execution"]
        page = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "c"})
        assert page.status_code == 504 and "Check the account statement" in page.text
        st = c.get("/bank/payments/x2/execution").json()
        assert st["status"] == "UNCONFIRMED" and st["consent_url"] is None
        assert "UNCONFIRMED" in c.get("/static/app.js").text
    # the code exchange timed out → nothing was sent: FAILED, execute never called
    fb = FlakyBoc(timeout_on=("/oauth2/token",))
    fb_app = _bank_app(fb)
    with TestClient(fb_app) as c:
        fb.timeout_on = ()
        ex = c.post("/api/bank/v1/payments", json=payment("x3", 100)).json()["execution"]
        fb.timeout_on = ("/oauth2/token",)
        page = c.get("/bank/boc/callback", params={"state": _state(ex), "code": "c"})
        assert page.status_code == 502 and c.get("/bank/payments/x3/execution").json()["status"] == "FAILED"
    assert not any(p.endswith("/execute") for p in fb.paths())


def test_callback_without_state_matches_the_only_pending_consent():
    fb = FakeBoc()
    with TestClient(_bank_app(fb)) as c:
        c.post("/api/bank/v1/payments", json=payment("n1", 100))
        page = c.get("/bank/boc/callback", params={"code": "c"})
        assert page.status_code == 200 and c.get("/bank/payments/n1/execution").json()["status"] == "EXECUTED"
    # two waiting consents: a return without state is ambiguous and refused
    fb2 = FakeBoc()
    with TestClient(_bank_app(fb2)) as c:
        c.post("/api/bank/v1/payments", json=payment("n2", 100))
        c.post("/api/bank/v1/payments", json=payment("n3", 100))
        assert c.get("/bank/boc/callback", params={"code": "c"}).status_code == 400
        assert c.get("/bank/boc/callback").status_code == 400
        assert not any(p.endswith("/execute") for p in fb2.paths())


def test_fixed_creditor_account_for_the_sandbox():
    fb = FakeBoc()
    with TestClient(_bank_app(fb, {**BOC_ENV, "BOC_CREDITOR_ACCOUNT_ID": "351012345673"})) as c:
        c.post("/api/bank/v1/payments", json=payment("fc", 100))
    body = json.loads(next(b for _, p, _, b in fb.calls if p.endswith("/jwssignverifyapi/sign")))
    assert body["creditor"]["accountId"] == "351012345673" and body["creditor"]["bankId"] == "BCYPCY2N"


def test_ui_internal_transfer_and_plain_core_words():
    with TestClient(create_app(Settings(fake=True))) as c:
        js, i18n = c.get("/static/app.js").text, c.get("/static/i18n.js").text
    assert "Between Demo Bank accounts — arrives instantly" in js
    for w in ("Pause", "Hold for review", "Questions", "Warning", "core unavailable — passed unscreened"):
        assert w in i18n


@pytest.mark.parametrize("country", ["CY", "LT", "GR", "DE", "GB", "MT", "EE", "BG"])
@pytest.mark.parametrize("kind", ["person", "company", "crypto"])
def test_new_payee_valid_iban_not_in_the_bank(fake, country, kind):
    from demo_bank.bankdb import iban_valid

    c, app_fake = fake
    db = c.app.state.db
    taken = set(db._known_ibans)
    off = c.get("/demo/config").json()["new_payee"]["unavailable"].get(country, {})
    r = c.get("/demo/new-payee", params={"country": country, "kind": kind})
    if kind in off:
        assert r.status_code == 422 and "crypto" in r.json()["message"]
        return
    assert r.status_code == 200
    p = r.json()
    lengths = {"CY": 28, "LT": 20, "GR": 27, "DE": 22, "GB": 22, "MT": 31, "EE": 20, "BG": 22}
    assert p["iban"][:2] == country and len(p["iban"]) == lengths[country] and iban_valid(p["iban"])
    assert p["iban"] not in taken and p["name"]
    again = c.get("/demo/new-payee", params={"country": country, "kind": kind}).json()
    assert again["iban"] != p["iban"]
    if kind == "crypto":
        assert p["institution_type"] in ("CRYPTO_VASP", "EMI")


def test_new_payee_crypto_uses_the_banks_crypto_codes(fake):
    """Crypto / payment app: the bank code of an IBAN the bank's payees mark CRYPTO_VASP/EMI; countries without one
    say so."""
    from ti.contracts.entities import iban_bank_code

    c, _ = fake
    off = c.get("/demo/config").json()["new_payee"]["unavailable"]
    assert set(off) == {"CY", "GR", "DE", "GB", "BG"}
    codes = {iban_bank_code(i) for i, it in c.app.state.db._known_ibans.items() if it in ("CRYPTO_VASP", "EMI")}
    for country in ("LT", "MT", "EE"):
        p = c.get("/demo/new-payee", params={"country": country, "kind": "crypto"}).json()
        assert p["bank_code"] in codes
    assert c.get("/demo/new-payee", params={"country": "FR", "kind": "person"}).status_code == 422
    assert c.get("/demo/new-payee", params={"country": "LT", "kind": "alien"}).status_code == 422


def test_ui_has_customer_menu_payees_quick_amounts_and_feed(fake):
    c, _ = fake
    js = c.get("/static/app.js").text
    for needle in ("/demo/new-payee", "recentView", "pickerView", "quick_amounts", "addAttempt", "whoView"):
        assert needle in js
