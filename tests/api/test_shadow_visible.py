"""SHADOW mode cannot go unnoticed: the decision response, /healthz, /v1/status, service startup."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, control_requests


def _shadow(c: TestClient) -> None:
    assert c.put("/v1/settings/mode", json={"mode": "SHADOW"}, headers=ADMIN).status_code == 200


def test_decision_response_explains_shadow(ready_client: TestClient) -> None:
    _shadow(ready_client)
    body = ready_client.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA).json()
    assert body["mode"] == "SHADOW" and body["decision"] != "ALLOW" and body["applied_action"] == "ALLOW"
    assert body["decision"] in body["applied_action_note"] and "SHADOW" in body["applied_action_note"]
    assert ready_client.put("/v1/settings/mode", json={"mode": "LIVE"}, headers=ADMIN).status_code == 200
    req = {**control_requests()["maria_safe_account"], "payment_id": "pay_live_1"}
    live = ready_client.post("/v1/serving/decisions", json=req, headers=DATA).json()
    assert live["applied_action"] == live["decision"] and live["applied_action_note"] is None


def test_health_and_status_show_shadow(ready_client: TestClient) -> None:
    _shadow(ready_client)
    h = ready_client.get("/healthz", headers=DATA).json()
    assert h["service_mode"] == "SHADOW" and "applied_action" in h["mode_notice"]
    st = ready_client.get("/v1/status", headers=DATA).json()["service_mode"]
    assert st["mode"] == "SHADOW" and st["notice"]
    assert ready_client.put("/v1/settings/mode", json={"mode": "LIVE"}, headers=ADMIN).status_code == 200
    assert ready_client.get("/healthz", headers=DATA).json()["mode_notice"] is None


def test_start_warns_in_shadow(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="ti"):
        with TestClient(create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))):
            pass
    assert any("SHADOW" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


def test_minimal_request_is_accepted(ready_client: TestClient) -> None:
    req = dict(control_requests()["andreas_usual_supplier"], payment_id="pay_minimal_1")
    for k in ("vop_result", "vop_overridden", "device_id", "remittance_info", "creditor_bic"):
        req.pop(k, None)
    r = ready_client.post("/v1/serving/decisions", json=req, headers=DATA)
    assert r.status_code == 200, r.text
