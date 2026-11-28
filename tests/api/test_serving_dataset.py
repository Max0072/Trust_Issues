"""Два независимых контура данных: TRAINING (обучение, пороги, мониторинг, автопереобучение) и SERVING
(только история движка решений). Контуры друг друга не видят; одинаковые id в них допустимы.

Образец (tests/fixtures/data): ds_0001 — старый манифест без ``purpose`` (= TRAINING), ds_0002 — те же
данные как SERVING. Отдельная загрузка — клиент Андреас из образца под новыми идентификаторами
(``*_srv``): его история (получатели, устройства, платежи) не входит в обучение, а движок после commit
её видит без переобучения и перезапуска.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from ti import datasets, features
from ti.api import create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import (
    MANIFEST_FILE,
    DatasetPurpose,
    PaymentRequest,
    SubjectType,
    paths,
    read_control_cases,
    read_dataset_manifest,
    write_control_cases,
)

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, UPLOAD, commit_upload, control_requests, upload_files

SUFFIX = "_srv"
PERSONA = "cust_andreas"
ID_COLUMNS = ("customer_id", "account_id", "debtor_account_id", "device_id", "session_id", "payee_id",
              "payment_id", "transaction_id")


def _rename(table: pa.Table) -> pa.Table:
    for col in ID_COLUMNS:
        if col in table.column_names:
            i = table.column_names.index(col)
            vals = [None if v is None else f"{v}{SUFFIX}" for v in table.column(col).to_pylist()]
            table = table.set_column(i, col, pa.array(vals, table.schema.field(col).type))
    if "trusted_contact_id" in table.column_names:
        i = table.column_names.index("trusted_contact_id")
        table = table.set_column(i, "trusted_contact_id", pa.nulls(table.num_rows, table.schema.field(i).type))
    return table


def persona_upload(dst: Path, *, with_control_case: bool = False) -> Path:
    """Папка загрузки: все строки клиента ``PERSONA`` под новыми id, метки пустые (назначение — при commit)."""
    dst.mkdir(parents=True, exist_ok=True)
    t = {e: pq.read_table(UPLOAD / f"{e}.parquet") for e in
         ("customers", "accounts", "devices", "sessions", "payees", "transactions", "payments", "labels")}
    accounts = set(pc.filter(t["accounts"], pc.equal(t["accounts"]["customer_id"], PERSONA))["account_id"].to_pylist())
    keep = {
        "customers": pc.equal(t["customers"]["customer_id"], PERSONA),
        "accounts": pc.equal(t["accounts"]["customer_id"], PERSONA),
        "devices": pc.equal(t["devices"]["customer_id"], PERSONA),
        "sessions": pc.equal(t["sessions"]["customer_id"], PERSONA),
        "payees": pc.equal(t["payees"]["customer_id"], PERSONA),
        "transactions": pc.is_in(t["transactions"]["account_id"], pa.array(sorted(accounts))),
        "payments": pc.equal(t["payments"]["customer_id"], PERSONA),
    }
    for e, mask in keep.items():
        pq.write_table(_rename(pc.filter(t[e], mask)), dst / f"{e}.parquet")
    pq.write_table(t["labels"].slice(0, 0), dst / "labels.parquet")
    if with_control_case:
        cs = read_control_cases(UPLOAD / "control_cases.json")
        case = next(c for c in cs.cases if c.case_id == "andreas_usual_supplier")
        req = case.request.model_copy(update={
            "payment_id": "cc_andreas_srv", "customer_id": PERSONA + SUFFIX,
            "debtor_account_id": case.request.debtor_account_id + SUFFIX,
            "device_id": (case.request.device_id or "") + SUFFIX})
        new = case.model_copy(update={"case_id": "andreas_srv_usual_supplier", "request": req})
        write_control_cases(dst / "control_cases.json", cs.model_copy(update={"cases": [new]}))
    return dst


def persona_request(payment_id: str) -> dict:
    req = dict(control_requests()["andreas_usual_supplier"])
    req.update(payment_id=payment_id, customer_id=PERSONA + SUFFIX, debtor_account_id="acc_andreas_biz" + SUFFIX,
               device_id="dev_andreas" + SUFFIX)
    req["session"] = {**req["session"], "session_id": f"ses_{payment_id}"}
    return req


def _settings(tmp_path: Path, *, drop: tuple[str, ...] = ()) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    for ds in drop:
        shutil.rmtree(paths.dataset_dir(ds, root))
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    return _settings(tmp_path)


@pytest.fixture
def stand(tmp_path: Path) -> Settings:
    """Как стенд до выкладки: только ds_0001 со старым манифестом (без purpose) и выпущенные модели."""
    return _settings(tmp_path, drop=("ds_0002",))


def _client(s: Settings) -> TestClient:
    return TestClient(create_app(s, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY)))


@pytest.fixture
def c(released: Settings) -> Iterator[TestClient]:
    with _client(released) as cl:
        yield cl


def _commit(c: TestClient, src: Path, purpose: str, *, body: bool = False) -> dict:
    """Загрузка ``src`` с назначением ``purpose`` через HTTP; ответ commit + upload_id."""
    if body:
        r = c.post("/v1/datasets", json={"purpose": purpose}, headers=DATA)
        assert r.status_code == 201 and r.json()["purpose"] == purpose, r.text
        up = r.json()["upload_id"]
        for f in sorted(src.iterdir()):
            name = "control_cases" if f.name == "control_cases.json" else f.stem
            hdr = {**DATA, "Content-Type": "application/json" if f.suffix == ".json" else "application/octet-stream"}
            assert c.put(f"/v1/datasets/{up}/files/{name}", content=f.read_bytes(), headers=hdr).status_code == 200
    else:
        up = upload_files(c, src, purpose=purpose)
    return {"upload_id": up, **commit_upload(c, up)}


def _snapshot(c: TestClient, req: dict):  # type: ignore[no-untyped-def]
    return c.app.state.service.engine.store.snapshot(PaymentRequest.model_validate(req))


def _rows(s: Settings, dataset_id: str | None) -> dict[str, int]:
    assert dataset_id is not None
    return {e: f.rows for e, f in read_dataset_manifest(paths.dataset_dir(dataset_id, s.data_root)).entities.items()}


def _ft_rows(s: Settings, dataset_id: str | None) -> dict[SubjectType, int]:
    assert dataset_id is not None
    ft = paths.feature_tables_root(s.data_root)
    return {st: features.build_feature_table(paths.dataset_dir(dataset_id, s.data_root), st, ft).rows
            for st in (SubjectType.PAYMENT, SubjectType.ACCOUNT)}


# ---------------------------------------------------------------------------


def test_training_customer_unknown_to_engine(c: TestClient, tmp_path: Path) -> None:
    """Клиент только из TRAINING-версии для движка решений неизвестен; обучение его видит."""
    s = c.app.state.service.settings
    serving_before = pipeline.serving_dataset_id(s)
    res = _commit(c, persona_upload(tmp_path / "trn"), "TRAINING")
    assert res["status"] == "COMMITTED"
    assert c.get(f"/v1/datasets/{res['upload_id']}", headers=DATA).json()["purpose"] == "TRAINING"

    assert _rows(s, pipeline.current_dataset_id(s))["customers"] == _rows(s, "ds_0001")["customers"] + 1
    assert pipeline.serving_dataset_id(s) == serving_before  # история движка не изменилась
    assert c.app.state.service.engine.status.serving_datasets == ["ds_0002"]
    snap = _snapshot(c, persona_request("p_trn"))
    assert "customer" in snap.missing and snap.features["payee_is_new"] == 1
    assert c.post("/v1/decisions", json=persona_request("p_trn"), headers=DATA).status_code == 200


def test_same_ids_in_both_contours_do_not_conflict(c: TestClient, tmp_path: Path) -> None:
    """Одинаковые customer_id/account_id в TRAINING и SERVING допустимы; движок видит только SERVING,
    обучение — только TRAINING; повторная загрузка внутри контура — обновление, не ошибка."""
    s = c.app.state.service.settings
    svc = c.app.state.service
    train_before, serve_before = pipeline.current_dataset_id(s), pipeline.serving_dataset_id(s)
    root = paths.datasets_root(s.data_root)
    assert [m.dataset_id for m in datasets.base_datasets(root, [DatasetPurpose.TRAINING])] == ["ds_0001"]
    assert [m.dataset_id for m in datasets.base_datasets(root, [DatasetPurpose.SERVING])] == ["ds_0002"]
    assert train_before != serve_before  # образец: те же id в обоих контурах, сборки раздельные
    ft_before = _ft_rows(s, train_before)
    src = persona_upload(tmp_path / "p")

    srv = _commit(c, src, "SERVING", body=True)
    assert srv["status"] == "COMMITTED"
    assert pipeline.current_dataset_id(s) == train_before  # обучение SERVING-строк не видит
    assert _ft_rows(s, train_before) == ft_before
    hist = pipeline.serving_dataset_id(s)
    assert _rows(s, hist)["customers"] == _rows(s, serve_before)["customers"] + 1
    assert svc.engine.status.serving_datasets == ["ds_0002", srv["dataset_id"]]
    assert _snapshot(c, persona_request("p1")).features["payee_is_new"] == 0

    trn = _commit(c, src, "TRAINING")  # те же id уже есть в SERVING — не конфликт
    assert trn["status"] == "COMMITTED"
    train_now = pipeline.current_dataset_id(s)
    assert _rows(s, train_now)["customers"] == _rows(s, train_before)["customers"] + 1
    assert read_dataset_manifest(paths.dataset_dir(train_now, s.data_root)).purpose == DatasetPurpose.TRAINING
    assert pipeline.serving_dataset_id(s) == hist  # история движка не изменилась

    again = _commit(c, src, "SERVING")  # повтор внутри контура — обновление
    assert again["status"] == "COMMITTED"
    assert _rows(s, pipeline.serving_dataset_id(s))["customers"] == _rows(s, hist)["customers"]
    assert _rows(s, pipeline.current_dataset_id(s))["customers"] == _rows(s, train_now)["customers"]

    for ds in (srv["dataset_id"], pipeline.serving_dataset_id(s)):
        with pytest.raises(ValueError, match="SERVING"):
            pipeline.new_training_run(ds, s)


def test_serving_history_used_without_retraining(c: TestClient, tmp_path: Path) -> None:
    svc = c.app.state.service
    snap = _snapshot(c, persona_request("p_before"))
    assert "customer" in snap.missing  # клиента ещё нет в истории
    assert snap.features["payee_is_new"] == 1
    assert c.post("/v1/decisions", json=persona_request("p_before"), headers=DATA).status_code == 200
    models_before = svc.engine.status.models
    st0 = c.get("/v1/status", headers=DATA).json()["history"]

    res = _commit(c, persona_upload(tmp_path / "srv"), "SERVING")
    assert res["status"] == "COMMITTED"
    st = c.get(f"/v1/datasets/{res['upload_id']}", headers=DATA).json()
    assert st["purpose"] == "SERVING" and st["dataset_id"] == res["dataset_id"]

    # движок пересобран сразу после commit: те же модели, история с новой SERVING-версией
    assert svc.engine.status.models == models_before
    assert svc.engine.status.serving_datasets == ["ds_0002", res["dataset_id"]]
    snap = _snapshot(c, persona_request("p_after"))
    assert "customer" not in snap.missing and "debtor_account" not in snap.missing
    assert snap.features["payee_is_new"] == 0  # привычный поставщик — известный получатель
    assert snap.features["payee_prior_payments_60d"] > 0
    after = c.post("/v1/decisions", json=persona_request("p_after"), headers=DATA)
    assert after.status_code == 200, after.text
    assert "NEW_PAYEE" not in [r["code"] for r in after.json()["reasons"]]

    lst = {d["dataset_id"]: d["purpose"] for d in c.get("/v1/datasets", headers=DATA).json()}
    assert lst[res["dataset_id"]] == "SERVING" and lst["ds_0001"] == "TRAINING" and lst["ds_0002"] == "SERVING"
    status = c.get("/v1/status", headers=DATA).json()
    assert status["datasets"]["SERVING"] == ["ds_0002", res["dataset_id"]]
    assert status["datasets"]["TRAINING"] == ["ds_0001"]
    assert status["serving_datasets_loaded"] == ["ds_0002", res["dataset_id"]]
    assert status["last_dataset"]["purpose"] == "SERVING"
    h = status["history"]
    assert h["empty"] is False and h["customers"] == st0["customers"] + 1 and h["accounts"] > st0["accounts"]


def test_purpose_in_body_and_default(c: TestClient) -> None:
    r = c.post("/v1/datasets", headers=DATA)
    assert r.status_code == 201 and r.json()["purpose"] == "TRAINING"
    assert c.get(f"/v1/datasets/{r.json()['upload_id']}", headers=DATA).json()["purpose"] == "TRAINING"
    r = c.post("/v1/datasets", json={"purpose": "SERVING"}, headers=DATA)
    assert r.status_code == 201 and r.json()["purpose"] == "SERVING"
    assert c.get(f"/v1/datasets/{r.json()['upload_id']}", headers=DATA).json()["purpose"] == "SERVING"
    assert c.post("/v1/datasets?purpose=NOPE", headers=DATA).status_code == 422
    assert c.post("/v1/datasets?purpose=BOTH", headers=DATA).status_code == 422
    assert c.post("/v1/datasets?purpose=TRAINING", json={"purpose": "SERVING"}, headers=DATA).status_code == 422


def test_engine_follows_serving_commit_from_cli(c: TestClient, tmp_path: Path) -> None:
    """Commit мимо сервиса (CLI, другой процесс): движок пересобирается при сверке выпуска, без рестарта."""
    svc = c.app.state.service
    assert svc.engine.status.serving_datasets == ["ds_0002"]
    rep = pipeline.run_commit(persona_upload(tmp_path / "srv"), svc.settings, purpose=DatasetPurpose.SERVING)
    svc._release_checked_at = 0.0  # не ждать RELEASE_TTL_S
    assert svc.ready
    svc.wait_reload(timeout=120)
    assert svc.engine.status.serving_datasets == ["ds_0002", rep.dataset_id]
    assert _snapshot(c, persona_request("p_cli")).features["payee_is_new"] == 0


def test_control_cases_from_all_versions_on_serving_history(released: Settings, tmp_path: Path) -> None:
    """Случаи берутся из всех версий и считаются на SERVING-истории; клиента нет в истории — случай
    пропускается с предупреждением, а не проваливается."""
    rel = pipeline.registry.active_release(pipeline._reg(released))
    cfg = pipeline.active_decision_config(released)
    # случай в TRAINING-версии, клиент только в TRAINING → пропуск
    pipeline.run_commit(persona_upload(tmp_path / "trn", with_control_case=True), released,
                        purpose=DatasetPurpose.TRAINING)
    ids = [c.case_id for s in pipeline.control_case_sets(released) for c in s.cases]
    assert "andreas_srv_usual_supplier" in ids and "maria_safe_account" in ids
    skipped: list[str] = []
    results = pipeline.run_control_cases(pipeline.current_dataset_id(released), rel.models, cfg, released,
                                         skipped=skipped)
    assert "andreas_srv_usual_supplier" not in {r.case_id for r in results}
    assert "maria_safe_account" in {r.case_id for r in results}
    assert any("andreas_srv_usual_supplier" in w and "пропущен" in w for w in skipped)

    # тот же клиент в SERVING → случай считается
    pipeline.run_commit(persona_upload(tmp_path / "srv", with_control_case=True), released,
                        purpose=DatasetPurpose.SERVING)
    skipped = []
    results = pipeline.run_control_cases(pipeline.current_dataset_id(released), rel.models, cfg, released,
                                         skipped=skipped)
    assert {r.case_id for r in results} >= {"andreas_srv_usual_supplier", "maria_safe_account"}
    assert skipped == []


def test_old_manifest_without_purpose_is_training(released: Settings) -> None:
    p = paths.dataset_dir("ds_0001", released.data_root) / MANIFEST_FILE
    raw = json.loads(p.read_text())
    assert "purpose" not in raw  # образец записан до появления поля
    by = {m.dataset_id: m for m in datasets.list_datasets(paths.datasets_root(released.data_root))}
    assert by["ds_0001"].purpose == DatasetPurpose.TRAINING and by["ds_0002"].purpose == DatasetPurpose.SERVING
    train, serve = pipeline.current_dataset_id(released), pipeline.serving_dataset_id(released)
    assert read_dataset_manifest(paths.dataset_dir(train, released.data_root)).purpose == DatasetPurpose.TRAINING
    assert read_dataset_manifest(paths.dataset_dir(serve, released.data_root)).purpose == DatasetPurpose.SERVING


def test_stand_with_old_manifest_only(stand: Settings, tmp_path: Path) -> None:
    """Стенд после выкладки: старый датасет стал TRAINING, история движка пуста; модели и пороги на месте,
    сервис готов, PATCH настроек пересчитывает пороги на своих данных. Загрузка тех же данных как
    SERVING (те же id) — не конфликт, история появляется без переобучения."""
    train = pipeline.current_dataset_id(stand)
    assert train is not None and pipeline.serving_dataset_id(stand) is None
    maria = control_requests()["maria_safe_account"]
    with _client(stand) as c:
        h = c.get("/healthz", headers=DATA).json()
        assert h["ready"] is True
        st = c.get("/v1/status", headers=DATA).json()
        assert st["history"] == {"empty": True, "dataset_id": None, "customers": 0, "accounts": 0}
        assert st["datasets"] == {"TRAINING": ["ds_0001"], "SERVING": []}
        assert {d["purpose"] for d in c.get("/v1/datasets", headers=DATA).json()} == {"TRAINING"}
        snap = _snapshot(c, maria)
        assert "customer" in snap.missing  # решение — как для клиента без истории
        assert c.post("/v1/decisions", json=maria, headers=DATA).status_code == 200

        cfg_before = c.get("/v1/settings/decision-config", headers=DATA).json()["version"]
        r = c.patch("/v1/settings/decision-config", headers=ADMIN, json={
            "comment": "стенд", "changes": [{"path": "segments[*].budgets.cooling_off_or_above", "value": 0.005}]})
        assert r.status_code == 200, r.text
        assert r.json()["refit_segments"]
        assert c.get("/v1/settings/decision-config", headers=DATA).json()["version"] != cfg_before

        res = _commit(c, UPLOAD, "SERVING")
        assert res["status"] == "COMMITTED"
        st = c.get("/v1/status", headers=DATA).json()["history"]
        assert st["empty"] is False and st["customers"] == _rows(stand, "ds_0001")["customers"]
        assert "customer" not in _snapshot(c, maria).missing
        assert pipeline.current_dataset_id(stand) == train  # обучающий контур не изменился
