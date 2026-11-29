"""POST /v1/demo/reset: при TI_DEMO_RESET_ENABLED=1 стирает решения, watchlist, метки, события и память; иначе 404."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import paths

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, control_requests


def test_disabled_is_404(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TI_DEMO_RESET_ENABLED", raising=False)
    assert client.post("/v1/demo/reset", headers=DATA).status_code == 404


def test_enabled_clears(released: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_DEMO_RESET_ENABLED", "1")
    req = control_requests()["maria_safe_account"]
    with TestClient(create_app(released, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))) as c:
        d = c.post("/v1/serving/decisions", json=req, headers=DATA).json()
        assert c.post("/v1/serving/watchlist", headers=DATA, json={"payment_id": d["payment_id"]}).status_code == 201
        held = c.post("/v1/serving/decisions", json={**req, "payment_id": "pay_2"}, headers=DATA).json()
        assert held["decision"] == "HOLD"
        r = c.post(f"/v1/serving/payments/{d['payment_id']}/outcome", headers=DATA,
                   json={"outcome": "EXECUTED", "occurred_at": "2026-11-28T00:00:00Z"})
        assert r.status_code < 300, r.text

        r = c.post("/v1/demo/reset", headers=DATA)
        assert r.status_code == 200, r.text
        removed = r.json()["removed"]
        assert removed["decisions"] >= 2 and removed["watchlist"] == 1 and removed["event_files"] >= 1

        root = released.data_root
        for d_ in (paths.decision_log_dir(root), paths.events_dir(root), paths.labels_dir(root)):
            assert not d_.exists() or not any(p.is_file() for p in d_.rglob("*"))
        assert c.get(f"/v1/serving/decisions/{d['decision_id']}", headers=DATA).status_code == 404
        assert c.get("/v1/serving/watchlist", headers=ADMIN).json()["items"] == []
        again = c.post("/v1/serving/decisions", json={**req, "payment_id": "pay_3"}, headers=DATA).json()
        assert again["decision"] != "HOLD"  # watchlist в памяти тоже сброшен
        assert c.get("/v1/audit/verify", headers=ADMIN).json()["ok"] is True
