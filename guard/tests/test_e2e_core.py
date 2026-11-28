"""Сквозной тест: настоящее ядро (ti.api) в том же процессе, без моделей (режим деградации).

Ядро поднимается через TestClient (httpx.Client с ASGI-транспортом Starlette, без сети), и этот
клиент передаётся guard.core_client.HttpCoreClient. Единственное место, где тесты guard
импортируют ядро за пределами ti.contracts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings, Runtime, create_app
from guard.core_client import HttpCoreClient
from guard.storage import FileStore
from helpers import BANK, BANK_KEY, IBAN, OP, OP_KEY, FakeClock, request_body

CORE_KEY = "core-data-key"


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[tuple[TestClient, TestClient]]:
    ti_api = pytest.importorskip("ti.api")
    from ti.api.pipeline import Settings
    from ti.api.service import AuthConfig

    core_app = ti_api.create_app(Settings(data_root=tmp_path / "core", iban_hash_key=b"e2e-key"),
                                 AuthConfig(data_key=CORE_KEY))
    with TestClient(core_app, base_url="http://core") as core_http:
        core = HttpCoreClient("http://core", CORE_KEY, client=core_http)
        rt = Runtime(settings=GuardSettings(data_dir=tmp_path / "guard", bank_key=BANK_KEY, operator_key=OP_KEY),
                     store=FileStore(tmp_path / "guard"), core=core, clock=FakeClock())
        with TestClient(create_app(rt)) as guard:
            yield guard, core_http


def _mule_case(guard: TestClient, alert_id: str) -> str:
    alert = {"alert_id": alert_id, "account_id": f"acc_{alert_id}", "created_at": "2026-11-27T10:00:00Z",
             "mule_score": 0.91, "recommended_action": "FREEZE_AND_REPORT", "model_version": "mule-0001"}
    r = guard.post("/cases", headers=OP, json={"alert": alert})
    assert r.status_code == 201
    return r.json()["case"]["case_id"]


def test_guard_with_real_core(stack: tuple[TestClient, TestClient], tmp_path: Path) -> None:
    guard, core_http = stack
    assert core_http.get("/healthz").status_code == 200

    # Решение настоящего ядра (без моделей — только жёсткие правила) и его применение
    v = guard.post("/payments", json=request_body("cc_maria"), headers=BANK)
    assert v.status_code == 200, v.text
    body = v.json()
    assert body["payment_id"] == "cc_maria" and body["decision_id"].startswith("dec_")
    if body["status"] == "ALLOWED":
        assert body["passes"] is True
    again = guard.post("/payments", json=request_body("cc_maria"), headers=BANK).json()
    assert again["decision_id"] == body["decision_id"]  # идемпотентность по payment_id в ядре и в guard

    # Итог кейса уходит меткой в настоящее ядро
    cid = _mule_case(guard, "ma_e2e_1")
    r = guard.post(f"/cases/{cid}/resolve", headers=OP, json={"decision": "not_mule", "comment": "e2e"})
    assert r.status_code == 200, r.text
    assert r.json()["sent"] == {"label": "NOT_MULE", "watchlist": False}

    blob = "".join(p.read_text() for p in (tmp_path / "guard").rglob("*") if p.is_file())
    assert IBAN not in blob


def test_mule_confirmed_goes_to_core_watchlist(stack: tuple[TestClient, TestClient]) -> None:
    guard, core_http = stack
    cid = _mule_case(guard, "ma_e2e_2")
    r = guard.post(f"/cases/{cid}/resolve", headers=OP, json={"decision": "mule_confirmed"})
    if r.status_code == 422 and "/v1/watchlist" in r.json().get("message", ""):
        pytest.xfail("в ядре ещё нет POST /v1/watchlist (BUILD-2, шаг 1: ti.watchlist)")
    assert r.status_code == 200, r.text
    assert r.json()["sent"] == {"label": "MULE", "watchlist": True}
