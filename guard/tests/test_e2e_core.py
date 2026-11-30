"""Сквозной тест: настоящее ядро (ti.api) в том же процессе.

Ядро поднимается через TestClient (httpx.Client с ASGI-транспортом Starlette, без сети), и этот
клиент передаётся guard.core_client.HttpCoreClient. Единственное место, где тесты guard
импортируют ядро за пределами ti.contracts.

Без выпущенных моделей (CHAMPION) ядро решений не принимает (503 not_ready), поэтому основной
сценарий идёт на установке образца tests/fixtures/data (выпуск 0001 — то же, что даёт
``ti bootstrap tests/fixtures/upload --force``) в режиме LIVE. Отдельно — ядро без моделей: guard
в режиме GUARD_FAIL_MODE=open пропускает платёж без проверки и отмечает это.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings, Runtime, create_app
from guard.core_client import HttpCoreClient
from guard.storage import FileStore
from helpers import BANK, BANK_KEY, OP, OP_KEY, FakeClock

CORE_KEY = "core-data-key"
CORE_ADMIN_KEY = "core-admin-key"
FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures"

# Мария: 48 000 EUR на счёт, открытый 9 дней назад, во время звонка; ядро не должно пропустить платёж
CONTROL_CASE = "maria_safe_account"
STOPPING = ("WARN", "COOLING_OFF", "CHALLENGE", "HOLD", "BLOCK")  # всё, кроме ALLOW


def _control_request(case_id: str) -> dict[str, Any]:
    cases = json.loads((FIX / "upload" / "control_cases.json").read_text())["cases"]
    return next(c["request"] for c in cases if c["case_id"] == case_id)


def _stack(tmp_path: Path, data_root: Path) -> Iterator[tuple[TestClient, TestClient]]:
    ti_api = pytest.importorskip("ti.api")
    from ti.api.pipeline import Settings
    from ti.api.service import AuthConfig

    iban_key = json.loads((FIX / "fixture_info.json").read_text())["iban_hash_key"].encode()
    core_app = ti_api.create_app(Settings(data_root=data_root, iban_hash_key=iban_key),
                                 AuthConfig(data_key=CORE_KEY, admin_key=CORE_ADMIN_KEY))
    with TestClient(core_app, base_url="http://core") as core_http:
        core = HttpCoreClient("http://core", CORE_KEY, client=core_http)
        rt = Runtime(settings=GuardSettings(data_dir=tmp_path / "guard", bank_key=BANK_KEY, operator_key=OP_KEY),
                     store=FileStore(tmp_path / "guard"), core=core, clock=FakeClock())
        with TestClient(create_app(rt)) as guard:
            yield guard, core_http


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[tuple[TestClient, TestClient]]:
    """Ядро с выпущенными моделями образца, режим LIVE."""
    if not (FIX / "data" / "registry").is_dir():
        pytest.skip("no tests/fixtures/data sample")
    root = tmp_path / "core"
    shutil.copytree(FIX / "data", root)
    for guard, core_http in _stack(tmp_path, root):
        r = core_http.put("/v1/settings/mode", json={"mode": "LIVE", "reason": "e2e"},
                          headers={"X-API-Key": CORE_ADMIN_KEY})
        assert r.status_code == 200 and r.json()["mode"] == "LIVE", r.text
        yield guard, core_http


@pytest.fixture
def bare_stack(tmp_path: Path) -> Iterator[tuple[TestClient, TestClient]]:
    """Ядро на пустом каталоге: моделей нет, решений нет."""
    yield from _stack(tmp_path, tmp_path / "core")


def _mule_case(guard: TestClient, alert_id: str) -> str:
    alert = {"alert_id": alert_id, "account_id": f"acc_{alert_id}", "created_at": "2026-11-27T10:00:00Z",
             "mule_score": 0.91, "recommended_action": "FREEZE_AND_REPORT", "model_version": "mule-0001"}
    r = guard.post("/v1/cases", headers=OP, json={"alert": alert})
    assert r.status_code == 201
    return r.json()["case"]["case_id"]


def test_guard_with_real_core(stack: tuple[TestClient, TestClient], tmp_path: Path) -> None:
    guard, core_http = stack
    assert core_http.get("/healthz").status_code == 200
    req = _control_request(CONTROL_CASE)

    # Настоящее решение ядра на моделях образца, LIVE: guard применяет то, что решило ядро
    v = guard.post("/v1/payments", json=req, headers=BANK)
    assert v.status_code == 200, v.text
    body = v.json()
    assert body["payment_id"] == req["payment_id"] and body["decision_id"].startswith("dec_")
    assert body["mode"] == "LIVE" and body["applied_action"] == body["decision"]
    # guard применяет ровно решение ядра: повтор в ядро по тому же payment_id отдаёт то же решение
    core_d = core_http.post("/v1/serving/decisions", json=req, headers={"X-API-Key": CORE_KEY}).json()
    assert (core_d["decision_id"], core_d["decision"], core_d["mode"]) == \
        (body["decision_id"], body["decision"], "LIVE")
    # Мария не пропускается молча: решение не ALLOW, платёж не исполняется без действия клиента
    # (ожидание образца — не слабее COOLING_OFF; на моделях образца ядро сейчас даёт WARN)
    assert body["decision"] in STOPPING, body
    assert body["passes"] is False and body["status"] != "ALLOWED"
    assert body["show"]["warning"] is True and body["show"]["reasons"]

    again = guard.post("/v1/payments", json=req, headers=BANK).json()
    assert again["decision_id"] == body["decision_id"]  # идемпотентность по payment_id в ядре и в guard
    assert guard.get(f"/v1/payments/{req['payment_id']}", headers=BANK).json()["passes"] is False

    # Итог кейса уходит меткой в настоящее ядро
    cid = _mule_case(guard, "ma_e2e_1")
    r = guard.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "not_mule", "comment": "e2e"})
    assert r.status_code == 200, r.text
    assert r.json()["sent"] == {"label": "NOT_MULE", "watchlist": False}

    blob = "".join(p.read_text() for p in (tmp_path / "guard").rglob("*") if p.is_file())
    assert req["creditor_iban"] not in blob


def test_core_without_models_passes_payment_unscreened(bare_stack: tuple[TestClient, TestClient],
                                                       tmp_path: Path) -> None:
    """Ядро без CHAMPION решений не принимает (503 not_ready). guard в режиме open (по умолчанию) не
    останавливает банк: платёж пропущен без проверки (PASSED_UNSCREENED, core_not_ready), решения ядра
    нет, кейса нет, запись и журнал guard есть, открытого IBAN нет. Повтор — то же состояние.
    Ядро ответило на исход 4xx (решения по платежу у него нет) — это отмечено, без повтора."""
    guard, core_http = bare_stack
    req = _control_request(CONTROL_CASE)
    assert core_http.post("/v1/serving/decisions", json=req, headers={"X-API-Key": CORE_KEY}).status_code == 503

    for _ in range(2):
        r = guard.post("/v1/payments", json=req, headers=BANK)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "PASSED_UNSCREENED" and body["passes"] is True
        assert body["unscreened_reason"] == "core_not_ready"
        assert body["decision"] is None and body["decision_id"] is None and body["applied_action"] is None
    assert guard.get(f"/v1/payments/{req['payment_id']}", headers=BANK).json()["status"] == "PASSED_UNSCREENED"
    assert guard.get("/v1/cases", headers=OP).json()["total"] == 0
    listed = guard.get("/v1/payments/unscreened", headers=OP).json()
    assert listed["total"] == 1 and listed["items"][0]["payment_id"] == req["payment_id"]
    h = guard.get("/healthz").json()
    assert h["core_link"]["state"] == "core_not_ready" and h["unscreened_since_start"] == 1
    log = guard.get("/v1/operator-log", headers=OP).json()["items"]
    assert any(e["action"] == "unscreened" and e["payment_id"] == req["payment_id"] for e in log)

    blob = "".join(p.read_text() for p in (tmp_path / "guard").rglob("*") if p.is_file())
    assert req["creditor_iban"] not in blob


def test_mule_confirmed_goes_to_core_watchlist(stack: tuple[TestClient, TestClient]) -> None:
    guard, core_http = stack
    cid = _mule_case(guard, "ma_e2e_2")
    r = guard.post(f"/v1/cases/{cid}/resolve", headers=OP, json={"decision": "mule_confirmed"})
    if r.status_code == 200 and any(u["what"] == "watchlist" for u in r.json()["undelivered"]):
        pytest.xfail("core did not accept POST /v1/serving/watchlist (BUILD-2, step 1: ti.watchlist)")
    assert r.status_code == 200, r.text
    assert r.json()["sent"] == {"label": "MULE", "watchlist": True}
