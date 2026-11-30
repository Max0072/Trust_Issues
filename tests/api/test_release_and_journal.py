"""Ревью api №1, 2, 3, 4, 5, 6, 8: выпуск целиком, недавние решения и идемпотентность после
перезагрузки и рестарта, журнал без открытого IBAN, ключ IBAN, предел загрузки, /healthz."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ti import registry
from ti.api import create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.cli import app as cli_app
from ti.contracts import (
    ModelVersions,
    paths,
    read_decision_config,
    read_decision_log,
    read_training_report,
    write_decision_config,
)

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, UPLOAD, control_requests

NAMES = ("mule", "fraud", "scam_type")


@pytest.fixture
def fx(tmp_path: Path) -> Settings:
    """Данные образца (выпуск 0001 действует) в tmp_path."""
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


def _app(s: Settings) -> TestClient:
    return TestClient(create_app(s, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY)))


@pytest.fixture
def client(fx: Settings) -> Iterator[TestClient]:
    with _app(fx) as c:
        yield c


def add_release(s: Settings, n: int, *, config_models: ModelVersions | None = None) -> ModelVersions:
    """Выпуск n: копии пакетов *-0001 под версиями *-000n из запуска tr_000n, конфигурация dc-000n
    (по умолчанию — на модели этого выпуска), зарегистрирован и одобрен."""
    root = s.data_root
    mv = ModelVersions(**{name: f"{name}-{n:04d}" for name in NAMES})
    for name in NAMES:
        v = getattr(mv, name)
        dst = paths.model_package_dir(v, root)
        shutil.copytree(paths.model_package_dir(f"{name}-0001", root), dst)
        for f in ("manifest.json", "report.json"):
            raw = json.loads((dst / f).read_text())
            if f == "manifest.json":
                raw.update(version=v, training_run_id=f"tr_{n:04d}")
            else:
                raw["model_version"] = v
            (dst / f).write_text(json.dumps(raw))
        registry.register(s.registry, dst, data_root=root, actor="test")
    cfg = read_decision_config(paths.decision_config_path("dc-0001", root))
    dc = f"dc-{n:04d}"
    write_decision_config(paths.decision_config_path(dc, root),
                          cfg.model_copy(update={"version": dc, "models": config_models or mv}))
    for v in mv.as_dict().values():
        registry.attach_decision_config(s.registry, v, dc)
        registry.approve(s.registry, v, read_training_report(paths.model_package_dir(v, root)), actor="test",
                         force=True)
    return mv


def alarming(c: TestClient, decision: dict) -> dict:
    """Тревожный ответ на первый подходящий вопрос сценария этого решения."""
    cfg = c.get("/v1/settings/decision-config", headers=DATA).json()["challenge"]
    flow = decision["action"]["flow_id"] or cfg["default_flow"]
    for q in cfg["flows"][flow]:
        for a in q["answers"]:
            if a["alarming"]:
                return {"answers": [{"question_id": q["question_id"], "value": a["code"],
                                     "answered_at": "2026-11-27T14:10:00Z"}]}
    raise AssertionError(f"в сценарии {flow} нет тревожных ответов")


def health(c: TestClient) -> dict:
    return c.get("/healthz", headers=DATA).json()


# --- №1: promote / rollback выпуска целиком --------------------------------------


def test_promote_and_rollback_whole_release(client: TestClient, fx: Settings) -> None:
    """Promote одной модели второго выпуска или rollback одной fraud ломали загрузку движка
    (ContractMismatch конфигурации) при ответе 200."""
    assert health(client)["ready"] is True
    mv2 = add_release(fx, 2)
    r = client.post("/v1/training/models/mule-0002/promote", headers=ADMIN)
    assert r.status_code == 200, r.text
    h = health(client)
    assert h["ready"] is True and h["models"] == mv2.as_dict() and h["decision_config_version"] == "dc-0002"
    r = client.post("/v1/training/models/fraud/rollback", headers=ADMIN)
    assert r.status_code == 200, r.text
    h = health(client)
    assert h["ready"] is True and h["models"]["scam_type"] == "scam_type-0001"
    assert h["decision_config_version"] == "dc-0001"


def test_not_loadable_release_is_refused_with_409(client: TestClient, fx: Settings) -> None:
    before_engine = health(client)
    # конфигурация выпуска 3 рассчитана на чужие модели — не загрузится
    add_release(fx, 3, config_models=ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001"))
    before_registry = fx.registry.read_text()
    r = client.post("/v1/training/models/fraud-0003/promote", headers=ADMIN)
    assert r.status_code == 409 and "не загружается" in r.json()["message"]
    assert "ContractMismatch" in r.json()["message"]
    assert fx.registry.read_text() == before_registry  # реестр не изменён
    after = health(client)
    assert after["ready"] is True and after["models"] == before_engine["models"]
    assert after["loaded_at"] == before_engine["loaded_at"]  # работающий движок не подменён


def test_cli_promote_refuses_like_http(fx: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    add_release(fx, 3, config_models=ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001"))
    monkeypatch.setenv("TI_DATA_DIR", str(fx.data_root))
    monkeypatch.setenv("TI_IBAN_HASH_KEY", IBAN_KEY.decode())
    before = fx.registry.read_text()
    res = CliRunner().invoke(cli_app, ["models", "promote", "fraud-0003", "--actor", "t"])
    assert res.exit_code == 1 and "не загружается" in res.output
    assert fx.registry.read_text() == before
    add_release(fx, 4)
    res = CliRunner().invoke(cli_app, ["models", "promote", "scam_type-0004", "--actor", "t"])
    assert res.exit_code == 0, res.output
    assert registry.active_release(fx.registry).models.fraud == "fraud-0004"
    res = CliRunner().invoke(cli_app, ["models", "rollback", "fraud", "--actor", "t"])
    assert res.exit_code == 0, res.output
    assert registry.active_release(fx.registry).models.mule == "mule-0001"


# --- №2 и №4: недавние решения и идемпотентность после перезагрузки и рестарта -------


def test_answers_survive_reload_and_restart(client: TestClient, fx: Settings) -> None:
    """Ответы на вопросы после PUT /v1/settings/decision-config получали 404 («нет среди недавних»)."""
    d = client.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA).json()
    cfg = client.get("/v1/settings/decision-config", headers=DATA).json()
    assert client.put("/v1/settings/decision-config", json=cfg, headers=ADMIN).status_code == 200
    r = client.post(f"/v1/serving/decisions/{d['decision_id']}/answers", json=alarming(client, d), headers=DATA)
    assert r.status_code == 200, r.text
    assert r.json()["decision"] == "HOLD"
    d2 = client.post("/v1/serving/decisions", json=control_requests()["andreas_new_iban"], headers=DATA).json()
    ans2 = alarming(client, d2)
    with _app(fx) as restarted:  # новый процесс: решение ищется в журнале
        r = restarted.post(f"/v1/serving/decisions/{d2['decision_id']}/answers", json=ans2, headers=DATA)
        assert r.status_code == 200, r.text
        assert r.json()["decision"] == "HOLD"
        assert restarted.post("/v1/serving/decisions/dec_nope/answers", json=ans2, headers=DATA).status_code == 404


def test_decision_is_idempotent_by_payment_id(client: TestClient, fx: Settings) -> None:
    """Повтор после таймаута давал второе решение с другим decision_id и вторую запись журнала."""
    req = control_requests()["maria_safe_account"]
    log_dir = paths.decision_log_dir(fx.data_root)
    n0 = len(read_decision_log(log_dir))
    first = client.post("/v1/serving/decisions", json=req, headers=DATA).json()
    second = client.post("/v1/serving/decisions", json=req, headers=DATA).json()
    assert second == first
    assert len(read_decision_log(log_dir)) == n0 + 1
    # после перезагрузки движка (promote) и после рестарта процесса — то же решение
    add_release(fx, 2)
    assert client.post("/v1/training/models/fraud-0002/promote", headers=ADMIN).status_code == 200
    assert client.post("/v1/serving/decisions", json=req, headers=DATA).json()["decision_id"] == first["decision_id"]
    with _app(fx) as restarted:
        again = restarted.post("/v1/serving/decisions", json=req, headers=DATA).json()
        assert again["decision_id"] == first["decision_id"] and again["decision"] == first["decision"]
    assert len(read_decision_log(log_dir)) == n0 + 1


# --- №3: журнал без открытого IBAN -----------------------------------------------


def test_decision_log_has_no_open_iban(client: TestClient, fx: Settings) -> None:
    reqs = control_requests()
    ibans = {r["creditor_iban"] for r in reqs.values()}
    d = client.post("/v1/serving/decisions", json=reqs["maria_safe_account"], headers=DATA).json()
    r = client.post(f"/v1/serving/decisions/{d['decision_id']}/answers", json=alarming(client, d), headers=DATA)
    assert r.status_code == 200, r.text
    client.post("/v1/serving/decisions", json=reqs["andreas_usual_supplier"], headers=DATA)
    log_dir = paths.decision_log_dir(fx.data_root)
    written = [r for r in read_decision_log(log_dir) if r.payment_id in {q["payment_id"] for q in reqs.values()}]
    assert len(written) == 3
    for r in written:
        assert r.request.creditor_iban is None
        assert r.request.creditor_iban_hash and r.request.creditor_iban_hash.startswith("ih_")
        assert r.request.creditor_country and r.request.creditor_bank_code
    ours = {q["payment_id"] for q in reqs.values()}
    for f in log_dir.glob("*.jsonl"):  # старый образец журнала (схема 1.1) не проверяем
        for line in f.read_text().splitlines():
            if json.loads(line)["payment_id"] in ours:
                assert not any(i in line for i in ibans)


def test_no_open_iban_left_in_uploads_or_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Загрузка через HTTP → commit → решения: открытые IBAN не остаются ни в data/ (включая
    control_cases.json версии датасета), ни в журнале процесса."""
    import pyarrow.parquet as pq

    s = Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY)
    ibans: set[str] = set()
    for f, col in (("payments", "creditor_iban"), ("accounts", "iban"), ("payees", "iban"),
                   ("transactions", "counterparty_iban")):
        ibans |= {v for v in pq.read_table(UPLOAD / f"{f}.parquet").column(col).to_pylist() if v}
    caplog.set_level("DEBUG")
    with _app(s) as c:
        up = c.post("/v1/training/datasets", headers=DATA).json()["upload_id"]
        for f in sorted(UPLOAD.glob("*.parquet")):
            r = c.put(f"/v1/training/datasets/{up}/files/{f.stem}", content=f.read_bytes(), headers=DATA)
            assert r.status_code == 200, r.text
        c.put(f"/v1/training/datasets/{up}/files/control_cases", content=(UPLOAD / "control_cases.json").read_bytes(),
              headers=DATA)
        assert c.post(f"/v1/training/datasets/{up}/commit?wait=true", headers=DATA).status_code == 200
        c.post("/v1/serving/decisions", json=control_requests()["maria_safe_account"], headers=DATA)
    for f in s.data_root.rglob("*"):
        if not f.is_file():
            continue
        data = f.read_bytes()
        assert not any(i.encode() in data for i in ibans), f
    assert not any(i in caplog.text for i in ibans)


# --- №5: пустой ключ IBAN ----------------------------------------------------------


def test_empty_iban_key_refused_without_dev_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = Settings(data_root=tmp_path / "data", iban_hash_key=b"")
    with pytest.raises(RuntimeError, match="TI_ALLOW_EMPTY_IBAN_KEY"):
        with _app(s):
            pass
    ok = Settings(data_root=tmp_path / "data", iban_hash_key=b"", allow_empty_iban_key=True)
    with _app(ok) as c:
        assert c.get("/healthz").json()["status"] == "ok"
    monkeypatch.setenv("TI_IBAN_HASH_KEY", "")
    monkeypatch.setenv("TI_ALLOW_EMPTY_IBAN_KEY", "1")
    assert Settings.from_env().allow_empty_iban_key is True
    monkeypatch.delenv("TI_ALLOW_EMPTY_IBAN_KEY")
    assert Settings.from_env().allow_empty_iban_key is False


# --- №6: предел размера загрузки ----------------------------------------------------


def test_upload_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY, max_upload_bytes=1024)
    with _app(s) as c:
        up = c.post("/v1/training/datasets", headers=DATA).json()["upload_id"]
        big = b"customer_id,customer_type\n" + b"cust_x,RETAIL\n" * 200
        r = c.put(f"/v1/training/datasets/{up}/files/customers", content=big, headers={**DATA, "Content-Type": "text/csv"})
        assert r.status_code == 413 and r.json()["error"] == "payload_too_large"

        def chunks():  # без Content-Length: предел проверяется по мере чтения потока
            for _ in range(200):
                yield b"cust_x,RETAIL\n"

        r = c.put(f"/v1/training/datasets/{up}/files/customers", content=chunks(),
                  headers={**DATA, "Content-Type": "text/csv"})
        assert r.status_code == 413
        small = b"customer_id,customer_type\ncust_x,RETAIL\n"
        r = c.put(f"/v1/training/datasets/{up}/files/customers", content=small, headers={**DATA, "Content-Type": "text/csv"})
        assert r.status_code == 200 and r.json()["bytes"] == len(small)
    leftovers = [p.name for p in paths.uploads_root(s.data_root).iterdir() if p.name.startswith(".incoming")]
    assert leftovers == []
    monkeypatch.setenv("TI_MAX_UPLOAD_MB", "5")
    assert Settings.from_env().max_upload_bytes == 5 * 1024 * 1024
    monkeypatch.delenv("TI_MAX_UPLOAD_MB")
    assert Settings.from_env().max_upload_bytes == 200 * 1024 * 1024


# --- №8: /healthz и документация API -------------------------------------------------


def test_healthz_without_key_is_minimal(client: TestClient) -> None:
    h = client.get("/healthz").json()
    assert h == {"status": "ok", "ready": True, "reason": None}
    assert client.get("/healthz", headers={"X-API-Key": "wrong"}).json() == h
    full = client.get("/healthz", headers=DATA).json()
    assert full["models"] and full["dataset_id"] and full["reason_detail"] is None


def test_docs_on_with_keys_unless_switched_off(fx: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Документация API не отдаёт данных (вызовы из неё требуют ключа): с ключами она есть; TI_API_DOCS=0 — нет."""
    monkeypatch.delenv("TI_API_DOCS", raising=False)
    with _app(fx) as c:
        for path in ("/docs", "/openapi.json", "/redoc"):
            assert c.get(path).status_code == 200
        assert c.get("/v1/serving/decisions").status_code in (401, 403, 405)
        assert c.post("/v1/serving/decisions", json={}).status_code in (401, 403)
    monkeypatch.setenv("TI_API_DOCS", "0")
    with _app(fx) as c:
        for path in ("/docs", "/openapi.json", "/redoc"):
            assert c.get(path).status_code == 404


def test_docs_available_without_auth(tmp_path: Path) -> None:
    s = Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY)
    with TestClient(create_app(s, AuthConfig(allow_no_auth=True))) as c:
        assert c.get("/openapi.json").status_code == 200
        assert "models" in c.get("/healthz").json()


def test_pipeline_engine_shares_memory(fx: Settings) -> None:
    """DecisionEngine.load без Service тоже находит прежние решения в журнале (CLI `ti decide`)."""
    req = pipeline.PaymentRequest.model_validate(control_requests()["maria_safe_account"])
    first = pipeline.DecisionEngine.load(fx).decide(req)
    again = pipeline.DecisionEngine.load(fx).decide(req)
    assert again.decision_id == first.decision_id


def test_cli_train_failure_reports_latest_run_by_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ревью api №7 (cli.py): после tr_9999 последним считался tr_9999, а не tr_10000."""
    from datetime import datetime, timezone

    from ti.contracts import TrainingRun, TrainingRunStatus, write_json

    root = tmp_path / "data"
    for run_id in ("tr_9999", "tr_10000"):
        write_json(paths.training_run_path(run_id, root), TrainingRun(
            run_id=run_id, status=TrainingRunStatus.FAILED, dataset_id="ds_0001",
            created_at=datetime(2026, 11, 1, tzinfo=timezone.utc)))
    monkeypatch.setenv("TI_DATA_DIR", str(root))
    monkeypatch.setenv("TI_IBAN_HASH_KEY", "k")
    res = CliRunner().invoke(cli_app, ["train", "--dataset", "ds_0404"])
    assert res.exit_code == 1
    assert '"run_id": "tr_10000"' in res.stdout
    assert [p.stem for p in paths.sort_numbered(root.joinpath("training_runs").glob("tr_*.json"))] == [
        "tr_9999", "tr_10000"]


# --- том /data (Dockerfile, ti.api.entrypoint) -----------------------------------------


def test_entrypoint_refuses_unwritable_data_dir(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    import os

    from ti.api import entrypoint

    if os.geteuid() == 0:
        pytest.skip("от root каталог всегда доступен для записи")
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        with pytest.raises(SystemExit) as exc:
            entrypoint.prepare(ro / "data")
        assert exc.value.code == entrypoint.EXIT_NOT_WRITABLE != 0
        assert "недоступен для записи" in caplog.text and "chown" in caplog.text
    finally:
        ro.chmod(0o755)
    ok = tmp_path / "ok"
    entrypoint.prepare(ok)  # доступен — без ошибок, проверочный файл не остаётся
    assert ok.is_dir() and list(ok.iterdir()) == []


def test_entrypoint_as_root_chowns_and_drops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Под root: chown того, что принадлежит не ti, затем setgid/setuid (системные вызовы подменены)."""
    import os
    import pwd as _pwd

    from ti.api import entrypoint

    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    (data / "sub" / "f").write_text("x")
    calls: list[tuple] = []
    fake = _pwd.struct_passwd(("ti", "x", 10001, 10001, "", str(tmp_path), "/bin/sh"))
    monkeypatch.setattr(entrypoint.os, "geteuid", lambda: 0)
    monkeypatch.setattr(entrypoint.pwd, "getpwnam", lambda name: fake)
    monkeypatch.setattr(entrypoint.os, "lchown", lambda p, u, g: calls.append(("chown", p, u, g)))
    monkeypatch.setattr(entrypoint.os, "setgroups", lambda g: calls.append(("setgroups", tuple(g))))
    monkeypatch.setattr(entrypoint.os, "setgid", lambda g: calls.append(("setgid", g)))
    monkeypatch.setattr(entrypoint.os, "setuid", lambda u: calls.append(("setuid", u)))
    monkeypatch.setattr(entrypoint, "check_writable", lambda d: None)
    monkeypatch.setenv("HOME", os.environ.get("HOME", ""))
    monkeypatch.setenv("USER", os.environ.get("USER", ""))
    entrypoint.prepare(data)
    chowned = {Path(c[1]).name for c in calls if c[0] == "chown"}
    assert chowned == {"data", "sub", "f"} and all(c[2:] == (10001, 10001) for c in calls if c[0] == "chown")
    order = [c[0] for c in calls if c[0] != "chown"]
    assert order == ["setgroups", "setgid", "setuid"]


def test_latency_includes_journal_write(client: TestClient, fx: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """latency_ms считался от снимка признаков до слоя решений: проверка повтора по журналу, запись в
    журнал и аудит и обновление истории в него не входили (там и пряталось время, растущее с журналом)."""
    import time as _time

    engine = client.app.state.service.engine
    journal = engine.journal
    slow_append = journal.append

    def append(records):  # type: ignore[no-untyped-def]
        _time.sleep(0.12)
        return slow_append(records)

    monkeypatch.setattr(journal, "append", append)
    req = control_requests()["maria_safe_account"]
    body = client.post("/v1/serving/decisions", json=req, headers=DATA).json()
    assert body["latency_ms"] >= 120
