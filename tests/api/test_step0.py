"""Шаг 0 второй волны: режим сервиса SHADOW/LIVE, applied_action, ключ чтения, роутеры по
областям, хранилища за слоем сборки (файлы; Postgres — при TI_TEST_DATABASE_URL)."""

from __future__ import annotations

import os
import shutil
import sys
import types
import uuid
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ti.api import create_app, pipeline, routes
from ti.api.deps import ReadSvc
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.cli import app as cli_app
from ti.contracts import Decision, read_decision_log, paths

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, control_requests

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}
PG_URL = os.environ.get("TI_TEST_DATABASE_URL")
AUTH = AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY)


def _client(s: Settings) -> TestClient:
    return TestClient(create_app(s, AUTH))


@pytest.fixture
def empty(tmp_path: Path) -> Settings:
    return Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY)


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    """Существующая установка: данные образца, выпуск 0001 действует, режима в состоянии ещё нет."""
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


def req(case: str = "maria_safe_account", **upd: object) -> dict:
    return {**control_requests()[case], **upd}


# --- режим сервиса ---------------------------------------------------------------------


def test_new_install_is_shadow_and_live_needs_champion(empty: Settings) -> None:
    with _client(empty) as c:
        m = c.get("/v1/mode", headers=READ).json()
        assert m["mode"] == "SHADOW" and m["live_allowed"] is False and m["live_blockers"]
        r = c.put("/v1/mode", json={"mode": "LIVE"}, headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"] == "mode_conflict"
        assert "CHAMPION" in r.json()["message"]
        assert c.get("/v1/mode", headers=DATA).json()["mode"] == "SHADOW"

        d = c.post("/v1/decision", json=req(), headers=DATA).json()
        assert d["degraded"] is True and d["mode"] == "SHADOW" and d["applied_action"] == "ALLOW"
        assert c.get("/healthz", headers=READ).json()["service_mode"] == "SHADOW"
        assert c.put("/v1/mode", json={"mode": "SHADOW", "reason": "тест"}, headers=ADMIN).status_code == 200
    rec = read_decision_log(paths.decision_log_dir(empty.data_root))[-1]
    assert rec.decision.mode == "SHADOW" and rec.decision.applied_action == "ALLOW"


def test_mode_switch_persists_and_drives_applied_action(released: Settings) -> None:
    with _client(released) as c:
        m = c.get("/v1/mode", headers=DATA).json()
        assert m["mode"] == "LIVE" and m["changed_by"] == "system"  # выпуск уже действовал: прежнее поведение
        live = c.post("/v1/decision", json=req(), headers=DATA).json()
        assert live["mode"] == "LIVE" and live["applied_action"] == live["decision"]
        assert live["decision"] != "ALLOW"  # Мария: остановленный платёж

        r = c.put("/v1/mode", json={"mode": "SHADOW", "reason": "пилот"}, headers=ADMIN)
        assert r.status_code == 200 and r.json()["mode"] == "SHADOW" and r.json()["reason"] == "пилот"
        shadow = c.post("/v1/decision", json=req(payment_id="pmt_shadow_1"), headers=DATA).json()
        assert shadow["mode"] == "SHADOW" and shadow["applied_action"] == "ALLOW"
        assert shadow["decision"] == live["decision"]  # сервис решает так же, банк применяет ALLOW

    with _client(released) as c:  # рестарт: режим из хранилища состояния
        assert c.get("/v1/mode", headers=READ).json()["mode"] == "SHADOW"
        assert c.put("/v1/mode", json={"mode": "LIVE"}, headers=ADMIN).json()["mode"] == "LIVE"
        # повтор платежа — прежнее решение, в прежнем режиме
        again = c.post("/v1/decision", json=req(payment_id="pmt_shadow_1"), headers=DATA).json()
        assert again["decision_id"] == shadow["decision_id"] and again["applied_action"] == "ALLOW"
        # запрос с mode=SHADOW в LIVE — итог SHADOW
        r = c.post("/v1/decision", json=req(payment_id="pmt_req_shadow", mode="SHADOW"), headers=DATA).json()
        assert r["mode"] == "SHADOW" and r["applied_action"] == "ALLOW"

    log = {r.payment_id: r for r in read_decision_log(paths.decision_log_dir(released.data_root))}
    assert log["pmt_shadow_1"].decision.mode == "SHADOW" and log["pmt_shadow_1"].decision.applied_action == "ALLOW"


@pytest.mark.slow
def test_fresh_install_bootstrapped_by_cli_stays_shadow(empty: Settings) -> None:
    """Новая установка, выпущенная `ti bootstrap` до первого старта сервиса, — всё равно SHADOW."""
    from .conftest import UPLOAD

    res = pipeline.run_bootstrap(UPLOAD, empty, actor="test", force=True)
    assert res.promoted
    with _client(empty) as c:
        m = c.get("/v1/mode", headers=READ).json()
        assert m["mode"] == "SHADOW" and m["live_allowed"] is True
        assert c.put("/v1/mode", json={"mode": "LIVE"}, headers=ADMIN).json()["mode"] == "LIVE"
        d = c.post("/v1/decision", json=req(), headers=DATA).json()
        assert d["mode"] == "LIVE" and d["applied_action"] == d["decision"]


def test_config_shadow_makes_decision_shadow(released: Settings) -> None:
    with _client(released) as c:
        cfg = c.get("/v1/decision-config", headers=READ).json()
        r = c.put("/v1/decision-config", json={**cfg, "mode": "SHADOW"}, headers=ADMIN)
        assert r.status_code == 200, r.text
        assert c.get("/v1/mode", headers=READ).json()["mode"] == "LIVE"
        d = c.post("/v1/decision", json=req(payment_id="pmt_cfg_shadow"), headers=DATA).json()
        assert d["mode"] == "SHADOW" and d["applied_action"] == "ALLOW"


def test_answers_keep_mode_and_applied_action(released: Settings) -> None:
    from .test_release_and_journal import alarming

    with _client(released) as c:
        d = c.post("/v1/decision", json=req("andreas_new_iban", payment_id="pmt_ans_live"), headers=DATA).json()
        if d["decision"] != "CHALLENGE":
            pytest.skip(f"на моделях образца решение {d['decision']}, а не CHALLENGE")
        up = c.post(f"/v1/decision/{d['decision_id']}/answers", json=alarming(c, d), headers=DATA).json()
        assert up["mode"] == "LIVE" and up["applied_action"] == up["decision"]
        c.put("/v1/mode", json={"mode": "SHADOW"}, headers=ADMIN)
        s = c.post("/v1/decision", json=req("andreas_new_iban", payment_id="pmt_ans_shadow"), headers=DATA).json()
        up = c.post(f"/v1/decision/{s['decision_id']}/answers", json=alarming(c, s), headers=DATA).json()
        assert up["mode"] == "SHADOW" and up["applied_action"] == "ALLOW"


def test_live_refused_while_degraded(released: Settings) -> None:
    """Выпуск в реестре есть, но не грузится (нет пакета модели) → деградация → 409."""
    shutil.rmtree(paths.model_package_dir("fraud-0001", released.data_root))
    released.data_root.joinpath("state").mkdir()
    with _client(released) as c:
        c.put("/v1/mode", json={"mode": "SHADOW"}, headers=ADMIN)
        r = c.put("/v1/mode", json={"mode": "LIVE"}, headers=ADMIN)
        assert r.status_code == 409 and "деградации" in r.json()["message"]


def test_decision_contract_has_applied_action() -> None:
    schema = Decision.model_json_schema(mode="serialization")
    assert "applied_action" in schema["required"]
    old = read_decision_log(paths.decision_log_dir(FIX))  # журнал 1.2 без поля
    assert all(r.decision.applied_action == (r.decision.decision if r.decision.mode == "LIVE" else "ALLOW")
               for r in old)


# --- ключи -----------------------------------------------------------------------------


def test_read_key_reads_only(released: Settings) -> None:
    with _client(released) as c:
        for path in ("/v1/mode", "/v1/models", "/v1/datasets", "/v1/decision-config", "/v1/monitoring",
                     "/v1/training-runs/tr_0001"):
            for h in (READ, DATA, ADMIN):
                assert c.get(path, headers=h).status_code == 200, (path, h)
            assert c.get(path).status_code == 401
            assert c.get(path, headers={"X-API-Key": "wrong"}).status_code == 401
        assert "service_mode" in c.get("/healthz", headers=READ).json()
        writes = [("post", "/v1/decision", req()), ("post", "/v1/datasets", None), ("put", "/v1/mode", {"mode": "SHADOW"}),
                  ("post", "/v1/labels", {"labels": []}), ("post", "/v1/models/fraud-0001/approve", None),
                  ("post", "/v1/training-runs", None), ("post", "/v1/decision-config/simulate", None)]
        for method, path, body in writes:
            r = getattr(c, method)(path, headers=READ, **({"json": body} if body is not None else {}))
            assert r.status_code == 403, (path, r.status_code)
        assert c.put("/v1/mode", json={"mode": "SHADOW"}, headers=DATA).status_code == 403
        assert c.post("/v1/decision", json=req(), headers=DATA).status_code == 200


def test_read_key_alone_enables_auth(empty: Settings) -> None:
    auth = AuthConfig(read_key=READ_KEY)
    assert auth.enabled and "set" in repr(auth) and READ_KEY not in repr(auth)
    with TestClient(create_app(empty, auth)) as c:
        assert c.get("/v1/mode").status_code == 401
        assert c.get("/v1/mode", headers=READ).status_code == 200
        assert c.post("/v1/datasets", headers=READ).status_code == 403


# --- роутеры по областям ---------------------------------------------------------------


def test_app_py_has_no_routes() -> None:
    src = Path(pipeline.__file__).with_name("app.py").read_text(encoding="utf-8")
    for deco in ("@app.get", "@app.post", "@app.put", "@app.delete"):
        assert deco not in src
    for name in routes.ROUTE_MODULES:
        assert Path(routes.__file__).with_name(f"{name}.py").exists(), name


def test_new_router_plugs_in_with_one_line(empty: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Так исполнитель шага 1 добавляет область: свой файл + имя в ROUTE_MODULES."""

    class Boom(Exception):
        pass

    mod = types.ModuleType("ti.api.routes._probe")
    router = APIRouter()

    @router.get("/v1/_probe")
    def probe(svc: ReadSvc) -> dict:
        return {"storage": svc.storage.kind, "watchlist": len(svc.storage.watchlist.list().items)}

    @router.get("/v1/_probe/boom")
    def boom(svc: ReadSvc) -> dict:
        raise Boom("x")

    async def on_boom(_, exc):  # noqa: ANN001
        return JSONResponse(status_code=418, content={"error": "boom"})

    mod.router, mod.EXCEPTION_HANDLERS = router, {Boom: on_boom}
    monkeypatch.setitem(sys.modules, "ti.api.routes._probe", mod)
    monkeypatch.setattr(sys.modules["ti.api.app"], "ROUTE_MODULES", (*routes.ROUTE_MODULES, "_probe"))
    with _client(empty) as c:
        assert c.get("/v1/_probe", headers=READ).json() == {"storage": "files", "watchlist": 0}
        assert c.get("/v1/_probe/boom", headers=READ).status_code == 418
        assert c.get("/v1/mode", headers=READ).status_code == 200


# --- хранилища за слоем сборки ---------------------------------------------------------


def test_storage_migrate_requires_database_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TI_IBAN_HASH_KEY", "k")
    monkeypatch.delenv("TI_DATABASE_URL", raising=False)
    res = CliRunner().invoke(cli_app, ["storage", "migrate"])
    assert res.exit_code == 1 and "TI_DATABASE_URL" in res.output


def test_settings_repr_hides_database_url() -> None:
    s = Settings(data_root=Path("x"), iban_hash_key=b"", database_url="postgresql://u:secret@h/db")
    assert "secret" not in repr(s)


@pytest.fixture
def pg_url() -> Iterator[str]:
    """TI_TEST_DATABASE_URL с отдельной схемой на тест (search_path через options)."""
    if not PG_URL:
        pytest.skip("TI_TEST_DATABASE_URL не задан")
    import psycopg

    schema = f"ti_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'CREATE SCHEMA "{schema}"')
    sep = "&" if "?" in PG_URL else "?"
    yield f"{PG_URL}{sep}options=-csearch_path%3D{schema}"
    with psycopg.connect(PG_URL, autocommit=True) as c:
        c.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def test_service_on_postgres_after_migrate(released: Settings, pg_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """ti storage migrate переносит файлы; сервис на TI_DATABASE_URL работает с тем же выпуском,
    журнал и режим — в Postgres, файлы журнала не растут."""
    monkeypatch.setenv("TI_DATA_DIR", str(released.data_root))
    monkeypatch.setenv("TI_IBAN_HASH_KEY", IBAN_KEY.decode())
    monkeypatch.setenv("TI_DATABASE_URL", pg_url)
    res = CliRunner().invoke(cli_app, ["storage", "migrate"])
    assert res.exit_code == 0, res.output
    assert '"to": "postgres"' in res.output

    s = Settings(data_root=released.data_root, iban_hash_key=IBAN_KEY, database_url=pg_url)
    log_files = sorted(paths.decision_log_dir(released.data_root).glob("*.jsonl"))
    sizes = {p: p.stat().st_size for p in log_files}
    with _client(s) as c:
        h = c.get("/healthz", headers=READ).json()
        assert h["storage"] == "postgres" and h["models_loaded"] is True
        c.put("/v1/mode", json={"mode": "SHADOW"}, headers=ADMIN)
        d = c.post("/v1/decision", json=req(payment_id="pmt_pg_1"), headers=DATA).json()
        assert d["applied_action"] == "ALLOW"
        assert c.get("/v1/models", headers=READ).json()["active"]["decision_config_version"] == "dc-0001"
        assert c.get("/v1/monitoring", headers=READ).status_code == 200
    assert {p: p.stat().st_size for p in log_files} == sizes
    with _client(s) as c:
        assert c.get("/v1/mode", headers=READ).json()["mode"] == "SHADOW"
        again = c.post("/v1/decision", json=req(payment_id="pmt_pg_1"), headers=DATA).json()
        assert again["decision_id"] == d["decision_id"]
