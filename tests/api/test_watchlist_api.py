"""POST/DELETE/GET /v1/serving/watchlist and the decision-layer watchlist rule on store records."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import hash_iban

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, IBAN_KEY, control_requests

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}


def _client(s: Settings) -> TestClient:
    return TestClient(create_app(s, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY)))


def req(case: str = "maria_safe_account", **upd: object) -> dict:
    return {**control_requests()[case], **upd}


def _all_text(root: Path) -> str:
    return "".join(p.read_text(errors="ignore") for p in root.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl"})


def test_watchlist_by_payment_drives_hold(released: Settings) -> None:
    with _client(released) as c:
        first = c.post("/v1/serving/decisions", json=req(), headers=DATA).json()
        assert first["decision"] != "HOLD"

        r = c.post("/v1/serving/watchlist", headers=DATA, json={"payment_id": first["payment_id"], "reason": "MULE_CONFIRMED",
                                                        "case_id": "case_1", "source": "GUARD_OPERATOR"})
        assert r.status_code == 201, r.text
        entry = r.json()["entry"]
        assert entry["subject_type"] == "IBAN_HASH" and entry["case_id"] == "case_1" and entry["active"]
        assert entry["subject_id"] == hash_iban(req()["creditor_iban"], IBAN_KEY)

        again = c.post("/v1/serving/watchlist", headers=DATA, json={"decision_id": first["decision_id"]})
        assert again.status_code == 200 and again.json()["created"] is False
        assert again.json()["entry"]["entry_id"] == entry["entry_id"]

        d = c.post("/v1/serving/decisions", json=req(payment_id="pay_wl_2"), headers=DATA).json()
        assert d["decision"] == "HOLD" and d["override"] == "PAYEE_ON_WATCHLIST"
        assert d["reasons"][0]["code"] == "PAYEE_ON_WATCHLIST" and d["reasons"][0]["text"]

        assert c.delete(f"/v1/serving/watchlist/{entry['entry_id']}", headers=DATA).status_code == 403
        gone = c.delete(f"/v1/serving/watchlist/{entry['entry_id']}", headers=ADMIN)
        assert gone.status_code == 200 and gone.json()["entry"]["active"] is False
        assert c.delete("/v1/serving/watchlist/wl_00000000000000000000", headers=ADMIN).status_code == 404

        d3 = c.post("/v1/serving/decisions", json=req(payment_id="pay_wl_3"), headers=DATA).json()
        assert d3["decision"] == first["decision"]


def test_open_iban_hashed_on_intake_and_never_returned(released: Settings) -> None:
    iban = req()["creditor_iban"]
    with _client(released) as c:
        r = c.post("/v1/serving/watchlist", headers=ADMIN, json={"iban": iban, "source": "external", "reason": "list"})
        assert r.status_code == 201 and iban not in r.text
        listed = c.get("/v1/serving/watchlist", headers=READ)
        assert listed.status_code == 200 and iban not in listed.text
        assert [e["subject_id"] for e in listed.json()["items"]] == [hash_iban(iban, IBAN_KEY)]
        d = c.post("/v1/serving/decisions", json=req(), headers=DATA).json()
        assert d["decision"] == "HOLD"
        bad = c.post("/v1/serving/watchlist", headers=DATA, json={"iban": iban, "account_id": "acc_1"})
        assert bad.status_code == 422 and iban not in bad.text
    assert iban not in _all_text(released.data_root)
    assert "".join(iban.split()) not in _all_text(released.data_root)


def test_guard_body_account_and_scopes(released: Settings) -> None:
    body = {"account_id": "acc_student_mule", "source": "GUARD_OPERATOR", "reason": "MULE_CONFIRMED",
            "case_id": "case_9", "added_at": "2026-11-27T10:00:00Z"}
    with _client(released) as c:
        assert c.post("/v1/serving/watchlist", headers=READ, json=body).status_code == 403
        assert c.post("/v1/serving/watchlist", json=body).status_code == 401
        r = c.post("/v1/serving/watchlist", headers=DATA, json=body)
        assert r.status_code == 201 and r.json()["entry"]["created_at"].startswith("2026-11-27T10:00")
        assert c.post("/v1/serving/watchlist", headers=DATA, json={"payment_id": "pay_unknown"}).status_code == 404
        assert c.get("/v1/serving/watchlist", headers=READ, params={"subject_type": "ACCOUNT"}).json()["items"][0][
            "subject_id"] == "acc_student_mule"
        assert c.get("/v1/serving/watchlist", headers=READ, params={"subject_type": "IBAN_HASH"}).json()["items"] == []
        removed = c.delete(f"/v1/serving/watchlist/{r.json()['entry']['entry_id']}", headers=ADMIN)
        assert removed.status_code == 200
        assert c.get("/v1/serving/watchlist", headers=READ).json()["items"] == []
        assert len(c.get("/v1/serving/watchlist", headers=READ, params={"include_removed": True}).json()["items"]) == 1


def test_reference_entry_matches_only_its_reference(released: Settings) -> None:
    ih = hash_iban(req()["creditor_iban"], IBAN_KEY)
    with _client(released) as c:
        assert c.post("/v1/serving/watchlist", headers=DATA, json={"iban_hash": ih, "reference": "VICTIM-77"}).status_code == 201
        other = c.post("/v1/serving/decisions", json=req(payment_id="pay_ref_1", remittance_info="invoice 12"), headers=DATA)
        hit = c.post("/v1/serving/decisions", json=req(payment_id="pay_ref_2", remittance_info="top up victim-77"), headers=DATA)
        assert other.json()["decision"] != "HOLD"
        assert hit.json()["decision"] == "HOLD" and hit.json()["override"] == "PAYEE_ON_WATCHLIST"


def test_watchlist_paging(released: Settings) -> None:
    with _client(released) as c:
        for i in range(5):
            assert c.post("/v1/serving/watchlist", headers=DATA, json={"account_id": f"acc_{i}"}).status_code == 201
        p1 = c.get("/v1/serving/watchlist", headers=READ, params={"limit": 2}).json()
        p2 = c.get("/v1/serving/watchlist", headers=READ, params={"limit": 2, "cursor": p1["next_cursor"]}).json()
        p3 = c.get("/v1/serving/watchlist", headers=READ, params={"limit": 2, "cursor": p2["next_cursor"]}).json()
        ids = [e["subject_id"] for p in (p1, p2, p3) for e in p["items"]]
        assert ids == [f"acc_{i}" for i in range(5)] and p3["next_cursor"] is None
