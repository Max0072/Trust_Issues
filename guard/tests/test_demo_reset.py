"""POST /v1/demo/reset в guard: при GUARD_DEMO_RESET_ENABLED=1 сбрасывает ядро и свои файлы; иначе 404."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from guard.contracts import CoreRejected
from guard.contracts import PaymentAction as PA
from guard.storage import FileStore
from helpers import BANK, OP, FakeCore, request_body


def test_disabled_is_404(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARD_DEMO_RESET_ENABLED", raising=False)
    assert client.post("/v1/demo/reset", headers=BANK).status_code == 404


def test_enabled_clears(client: TestClient, core: FakeCore, store: FileStore,
                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARD_DEMO_RESET_ENABLED", "1")
    core.demo_reset = lambda: {"reset": True, "removed": {"decisions": 1}}  # type: ignore[attr-defined]
    core.actions["pay_1"] = PA.HOLD
    case_id = client.post("/v1/payments", json=request_body(), headers=BANK).json()["case_ids"][0]
    client.post(f"/v1/cases/{case_id}/assign", headers={**OP, "X-Operator": "alice"}, json={})
    assert client.post("/v1/demo/reset", headers=OP).status_code == 401  # ключ банка, не оператора

    r = client.post("/v1/demo/reset", headers=BANK)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["removed"]["cases"] == 1 and body["removed"]["payments"] == 1 and body["removed"]["counters"] == 1
    assert body["core"]["removed"]["decisions"] == 1
    assert client.get("/v1/cases", headers=OP).json()["total"] == 0
    assert client.get("/v1/payments/pay_1", headers=BANK).status_code == 404
    assert not (store.root / "operator_log.jsonl").exists() and not (store.root / "counters.json").exists()
    core.actions["pay_2"] = PA.HOLD
    v = client.post("/v1/payments", json=request_body("pay_2"), headers=BANK).json()
    assert v["case_ids"] == ["case_000001"]  # нумерация с начала


def test_core_refusal_keeps_guard_data(client: TestClient, core: FakeCore, store: FileStore,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GUARD_DEMO_RESET_ENABLED", "1")

    def refuse() -> Any:
        raise CoreRejected("ядро отклонило POST /v1/demo/reset: Not Found", 404)

    core.demo_reset = refuse  # type: ignore[attr-defined]
    core.actions["pay_1"] = PA.HOLD
    client.post("/v1/payments", json=request_body(), headers=BANK)
    r = client.post("/v1/demo/reset", headers=BANK)
    assert r.status_code == 502 and r.json()["error"] == "core_reset_refused" and r.json()["core_status"] == 404
    assert client.get("/v1/cases", headers=OP).json()["total"] == 1
