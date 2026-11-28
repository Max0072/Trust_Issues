"""POST /v1/serving/subjects/{customer_id}/erase: после удаления customer_id и его идентификаторы не находятся
нигде в TI_DATA_DIR (включая Parquet); dry_run ничего не меняет; повтор идемпотентен."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from ti import audit
from ti.api import create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import paths, read_dataset_manifest

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, control_requests

CUSTOMER = "cust_maria"


@pytest.fixture
def fx(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def c(fx: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(fx, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))) as client:
        yield client


def snapshot(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p.suffix != ".lock"}


def strings_in_parquet(path: Path) -> Iterator[str]:
    t = pq.read_table(path)
    for f in t.schema:
        typ = f.type.value_type if pa.types.is_dictionary(f.type) else f.type
        if pa.types.is_string(typ) or pa.types.is_large_string(typ):
            for v in t.column(f.name).cast(pa.string()).to_pylist():
                if v:
                    yield v
    for k, v in (t.schema.metadata or {}).items():
        yield k.decode(errors="ignore") + v.decode(errors="ignore")


def find(root: Path, needles: set[str]) -> list[tuple[str, str]]:
    """Все вхождения: байты любого файла и строковые значения Parquet (сжатые страницы байтами не видны)."""
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        data = p.read_bytes()
        for n in needles:
            if n.encode() in data:
                out.append((str(p.relative_to(root)), n))
        if p.suffix == ".parquet":
            for s in strings_in_parquet(p):
                for n in needles:
                    if n in s:
                        out.append((str(p.relative_to(root)), n))
    return out


def subject_activity(c: TestClient) -> dict:
    """Решение, исход (строки в хранилище событий), метка и запись watchlist по клиенту."""
    req = control_requests()["maria_safe_account"]
    d = c.post("/v1/serving/decisions", json=req, headers=DATA)
    assert d.status_code == 200, d.text
    r = c.post(f"/v1/serving/payments/{req['payment_id']}/outcome",
               json={"outcome": "EXECUTED", "occurred_at": req["requested_at"]}, headers=DATA)
    assert r.status_code == 200, r.text
    row = {"subject_type": "PAYMENT", "subject_id": req["payment_id"], "label": "HONEST", "source": "ANALYST",
           "event_time": req["requested_at"], "known_at": "2026-11-28T10:00:00Z"}
    assert c.post("/v1/serving/labels", json={"labels": [row]}, headers=DATA).status_code == 201
    r = c.post("/v1/serving/watchlist", json={"account_id": req["debtor_account_id"], "source": "GUARD_OPERATOR"},
               headers=DATA)
    assert r.status_code == 201, r.text
    return {"request": req, "decision": d.json()}


def needles_for(fx: Settings, req: dict) -> set[str]:
    ids = audit.discover_ids(CUSTOMER, pipeline.subject_erasers(fx))
    found = ids.all | {req["payment_id"], req["session"]["session_id"], req["debtor_account_id"], CUSTOMER}
    assert ids.get("accounts") and ids.get("payments"), ids.counts()
    return found


def test_dry_run_changes_nothing(c: TestClient, fx: Settings) -> None:
    act = subject_activity(c)
    before = snapshot(fx.data_root)
    r = c.post(f"/v1/serving/subjects/{CUSTOMER}/erase", params={"dry_run": "true"}, headers=ADMIN)
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["dry_run"] is True and plan["erasure_id"] is None and plan["changed"] is True
    assert "ds_0001" in plan["affected"]["datasets"] and plan["affected"]["models_retrain_required"]
    owners = {o["owner"]: o for o in plan["owners"]}
    assert owners["datasets"]["rows_deleted"] > 0 and owners["decisions"]["records_pseudonymized"] >= 1
    assert CUSTOMER not in r.text and act["request"]["payment_id"] not in r.text
    assert snapshot(fx.data_root) == before
    assert find(fx.data_root, {CUSTOMER})  # клиент на месте


def test_erase_removes_subject_everywhere(c: TestClient, fx: Settings) -> None:
    act = subject_activity(c)
    needles = needles_for(fx, act["request"])
    assert find(fx.data_root, needles)

    r = c.post(f"/v1/serving/subjects/{CUSTOMER}/erase", headers={**ADMIN, "X-Actor": "dpo"})
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["changed"] is True and rep["erasure_id"].startswith("er_") and not rep["already_erased"]
    assert rep["subject"].startswith("anon_")

    left = find(fx.data_root, needles)
    assert left == [], left[:20]

    # журнал решений: запись осталась, обезличена
    rec = c.get(f"/v1/serving/decisions/{act['decision']['decision_id']}", headers=DATA)
    assert rec.status_code == 200, rec.text
    req = rec.json()["request"]
    assert req["customer_id"].startswith("anon_") and req["creditor_name"] == "" and req["remittance_info"] is None
    assert c.get("/v1/serving/decisions", headers=DATA, params={"customer_id": CUSTOMER}).json()["items"] == []

    # отметки: манифест версии датасета, модели «требуют переобучения»
    m = read_dataset_manifest(paths.dataset_dir("ds_0001", fx.data_root))
    marks = [w for e in m.report.entities.values() for w in e.warnings if w.check == pipeline.ERASED_CHECK]
    assert marks and all(w.expected == rep["erasure_id"] for w in marks)
    retrain = pipeline.retrain_required(fx)
    assert {"fraud-0001", "mule-0001", "scam_type-0001"} <= set(retrain)
    assert rep["erasure_id"] in retrain["fraud-0001"]["erasures"]

    # аудит: план (до изменений) и итог, без персональных данных; цепочка цела
    evs = c.get("/v1/audit", headers=ADMIN, params={"event": "erase"}).json()["items"]
    assert sorted(e["detail"]["phase"] for e in evs) == ["done", "plan"]
    assert all(e["subject"] == rep["subject"] and e["actor"] == "admin:dpo" for e in evs)
    assert all(e["detail"]["erasure_id"] == rep["erasure_id"] and e["detail"]["resumed"] is False for e in evs)
    assert c.get("/v1/audit/verify", headers=ADMIN).json()["ok"] is True

    # повтор идемпотентен: ничего не меняется, новой записи аудита нет
    before = snapshot(fx.data_root)
    r2 = c.post(f"/v1/serving/subjects/{CUSTOMER}/erase", headers=ADMIN)
    assert r2.status_code == 200, r2.text
    assert r2.json()["already_erased"] is True and r2.json()["erasure_id"] == rep["erasure_id"]
    assert len(c.get("/v1/audit", headers=ADMIN, params={"event": "erase"}).json()["items"]) == len(evs)
    assert snapshot(fx.data_root) == before

    # онлайн-хранилище и память процесса забыли клиента: прежний платёж — новое решение, сервис отвечает
    d = c.post("/v1/serving/decisions", json=act["request"], headers=DATA)
    assert d.status_code == 200, d.text
    assert d.json()["decision_id"] != act["decision"]["decision_id"]


def test_erase_unknown_customer_recorded_once(c: TestClient) -> None:
    r = c.post("/v1/serving/subjects/cust_nobody/erase", headers=ADMIN)
    assert r.status_code == 200 and r.json()["changed"] is False and r.json()["erasure_id"]
    r2 = c.post("/v1/serving/subjects/cust_nobody/erase", headers=ADMIN)
    assert r2.json()["already_erased"] is True and r2.json()["erasure_id"] == r.json()["erasure_id"]
