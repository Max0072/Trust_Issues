"""Two independent data scopes: TRAINING (training, thresholds, monitoring, automatic retraining) and SERVING
(only the decision engine's history). The scopes do not see each other; the same ids in both are allowed.

Fixture (tests/fixtures/data): ds_0001 is an old manifest without ``purpose`` (= TRAINING), ds_0002 is the same
data as SERVING. A separate upload holds the fixture customer Andreas under new identifiers
(``*_srv``): his history (payees, devices, payments) is not used for training, while the engine sees it after
commit without retraining or a restart.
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

from .conftest import (ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, UPLOAD, commit_upload, control_requests,
                       datasets_url, upload_files)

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
    """Upload folder: all rows of customer ``PERSONA`` under new ids, labels empty (purpose is set at commit)."""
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
    """Like the stand before the rollout: only ds_0001 with the old manifest (no purpose) and released models."""
    return _settings(tmp_path, drop=("ds_0002",))


def _client(s: Settings) -> TestClient:
    return TestClient(create_app(s, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY)))


@pytest.fixture
def c(released: Settings) -> Iterator[TestClient]:
    with _client(released) as cl:
        yield cl


def _commit(c: TestClient, src: Path, purpose: str) -> dict:
    """Upload ``src`` into scope ``purpose`` over HTTP; returns the commit response + upload_id."""
    up = upload_files(c, src, purpose=purpose)
    return {"upload_id": up, **commit_upload(c, up, purpose=purpose)}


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
    """A customer only present in a TRAINING version is unknown to the decision engine; training sees them."""
    s = c.app.state.service.settings
    serving_before = pipeline.serving_dataset_id(s)
    res = _commit(c, persona_upload(tmp_path / "trn"), "TRAINING")
    assert res["status"] == "COMMITTED"
    assert c.get(f"/v1/training/datasets/{res['upload_id']}", headers=DATA).json()["purpose"] == "TRAINING"

    assert _rows(s, pipeline.current_dataset_id(s))["customers"] == _rows(s, "ds_0001")["customers"] + 1
    assert pipeline.serving_dataset_id(s) == serving_before  # the engine's history did not change
    assert c.app.state.service.engine.status.serving_datasets == ["ds_0002"]
    snap = _snapshot(c, persona_request("p_trn"))
    assert "customer" in snap.missing and snap.features["payee_is_new"] == 1
    assert c.post("/v1/serving/decisions", json=persona_request("p_trn"), headers=DATA).status_code == 200


def test_same_ids_in_both_contours_do_not_conflict(c: TestClient, tmp_path: Path) -> None:
    """The same customer_id/account_id in TRAINING and SERVING are allowed; the engine sees only SERVING,
    training only TRAINING; a repeated upload within a scope is an update, not an error."""
    s = c.app.state.service.settings
    svc = c.app.state.service
    train_before, serve_before = pipeline.current_dataset_id(s), pipeline.serving_dataset_id(s)
    root = paths.datasets_root(s.data_root)
    assert [m.dataset_id for m in datasets.base_datasets(root, [DatasetPurpose.TRAINING])] == ["ds_0001"]
    assert [m.dataset_id for m in datasets.base_datasets(root, [DatasetPurpose.SERVING])] == ["ds_0002"]
    assert train_before != serve_before  # fixture: the same ids in both scopes, separate builds
    ft_before = _ft_rows(s, train_before)
    src = persona_upload(tmp_path / "p")

    srv = _commit(c, src, "SERVING")
    assert srv["status"] == "COMMITTED"
    assert pipeline.current_dataset_id(s) == train_before  # training does not see SERVING rows
    assert _ft_rows(s, train_before) == ft_before
    hist = pipeline.serving_dataset_id(s)
    assert _rows(s, hist)["customers"] == _rows(s, serve_before)["customers"] + 1
    assert svc.engine.status.serving_datasets == ["ds_0002", srv["dataset_id"]]
    assert _snapshot(c, persona_request("p1")).features["payee_is_new"] == 0

    trn = _commit(c, src, "TRAINING")  # the same ids already exist in SERVING: not a conflict
    assert trn["status"] == "COMMITTED"
    train_now = pipeline.current_dataset_id(s)
    assert _rows(s, train_now)["customers"] == _rows(s, train_before)["customers"] + 1
    assert read_dataset_manifest(paths.dataset_dir(train_now, s.data_root)).purpose == DatasetPurpose.TRAINING
    assert pipeline.serving_dataset_id(s) == hist  # the engine's history did not change

    again = _commit(c, src, "SERVING")  # a repeat within the scope is an update
    assert again["status"] == "COMMITTED"
    assert _rows(s, pipeline.serving_dataset_id(s))["customers"] == _rows(s, hist)["customers"]
    assert _rows(s, pipeline.current_dataset_id(s))["customers"] == _rows(s, train_now)["customers"]

    for ds in (srv["dataset_id"], pipeline.serving_dataset_id(s)):
        with pytest.raises(ValueError, match="SERVING"):
            pipeline.new_training_run(ds, s)


def test_serving_history_used_without_retraining(c: TestClient, tmp_path: Path) -> None:
    svc = c.app.state.service
    snap = _snapshot(c, persona_request("p_before"))
    assert "customer" in snap.missing  # the customer is not in the history yet
    assert snap.features["payee_is_new"] == 1
    assert c.post("/v1/serving/decisions", json=persona_request("p_before"), headers=DATA).status_code == 200
    models_before = svc.engine.status.models
    st0 = c.get("/v1/status", headers=DATA).json()["history"]

    res = _commit(c, persona_upload(tmp_path / "srv"), "SERVING")
    assert res["status"] == "COMMITTED"
    st = c.get(f"/v1/serving/datasets/{res['upload_id']}", headers=DATA).json()
    assert st["purpose"] == "SERVING" and st["dataset_id"] == res["dataset_id"]

    # the engine is rebuilt right after commit: same models, history with the new SERVING version
    assert svc.engine.status.models == models_before
    assert svc.engine.status.serving_datasets == ["ds_0002", res["dataset_id"]]
    snap = _snapshot(c, persona_request("p_after"))
    assert "customer" not in snap.missing and "debtor_account" not in snap.missing
    assert snap.features["payee_is_new"] == 0  # a regular supplier is a known payee
    assert snap.features["payee_prior_payments_60d"] > 0
    after = c.post("/v1/serving/decisions", json=persona_request("p_after"), headers=DATA)
    assert after.status_code == 200, after.text
    assert "NEW_PAYEE" not in [r["code"] for r in after.json()["reasons"]]

    srv = {d["dataset_id"]: d["purpose"] for d in c.get("/v1/serving/datasets", headers=DATA).json()}
    trn = {d["dataset_id"]: d["purpose"] for d in c.get("/v1/training/datasets", headers=DATA).json()}
    assert set(srv.values()) == {"SERVING"} and {"ds_0002", res["dataset_id"]} <= set(srv)
    assert set(trn.values()) == {"TRAINING"} and "ds_0001" in trn and not set(srv) & set(trn)
    status = c.get("/v1/status", headers=DATA).json()
    assert status["datasets"]["SERVING"] == ["ds_0002", res["dataset_id"]]
    assert status["datasets"]["TRAINING"] == ["ds_0001"]
    assert status["serving_datasets_loaded"] == ["ds_0002", res["dataset_id"]]
    assert status["last_dataset"]["purpose"] == "SERVING"
    h = status["history"]
    assert h["empty"] is False and h["customers"] == st0["customers"] + 1 and h["accounts"] > st0["accounts"]


def test_purpose_is_set_by_address(c: TestClient) -> None:
    """The purpose sets the scope's address; an upload of the other scope is not visible at this address (404)."""
    ups = {}
    for purpose in ("TRAINING", "SERVING"):
        r = c.post(datasets_url(purpose), headers=DATA)
        assert r.status_code == 201 and r.json()["purpose"] == purpose
        ups[purpose] = r.json()["upload_id"]
        assert c.get(f"{datasets_url(purpose)}/{ups[purpose]}", headers=DATA).json()["purpose"] == purpose
    for purpose, other in (("TRAINING", "SERVING"), ("SERVING", "TRAINING")):
        up = ups[other]
        assert c.get(f"{datasets_url(purpose)}/{up}", headers=DATA).status_code == 404
        assert c.put(f"{datasets_url(purpose)}/{up}/files/customers", content=b"x", headers=DATA).status_code == 404
        assert c.post(f"{datasets_url(purpose)}/{up}/commit", headers=DATA).status_code == 404
    for old in ("/v1/datasets", f"/v1/datasets/{ups['TRAINING']}"):
        assert c.post(old, headers=DATA).status_code in (404, 405)
        assert c.get(old, headers=DATA).status_code == 404


def test_engine_follows_serving_commit_from_cli(c: TestClient, tmp_path: Path) -> None:
    """A commit bypassing the service (CLI, another process): the engine is rebuilt on the release check, no restart."""
    svc = c.app.state.service
    assert svc.engine.status.serving_datasets == ["ds_0002"]
    rep = pipeline.run_commit(persona_upload(tmp_path / "srv"), svc.settings, purpose=DatasetPurpose.SERVING)
    svc._release_checked_at = 0.0  # do not wait for RELEASE_TTL_S
    assert svc.ready
    svc.wait_reload(timeout=120)
    assert svc.engine.status.serving_datasets == ["ds_0002", rep.dataset_id]
    assert _snapshot(c, persona_request("p_cli")).features["payee_is_new"] == 0


def test_control_cases_from_all_versions_on_serving_history(released: Settings, tmp_path: Path) -> None:
    """Cases are taken from all versions and evaluated on the SERVING history; if the customer is not in the history,
    the case is skipped with a warning rather than failed."""
    rel = pipeline.registry.active_release(pipeline._reg(released))
    cfg = pipeline.active_decision_config(released)
    # case in a TRAINING version, customer only in TRAINING → skipped
    pipeline.run_commit(persona_upload(tmp_path / "trn", with_control_case=True), released,
                        purpose=DatasetPurpose.TRAINING)
    ids = [c.case_id for s in pipeline.control_case_sets(released) for c in s.cases]
    assert "andreas_srv_usual_supplier" in ids and "maria_safe_account" in ids
    skipped: list[str] = []
    results = pipeline.run_control_cases(pipeline.current_dataset_id(released), rel.models, cfg, released,
                                         skipped=skipped)
    assert "andreas_srv_usual_supplier" not in {r.case_id for r in results}
    assert "maria_safe_account" in {r.case_id for r in results}
    assert any("andreas_srv_usual_supplier" in w and "skipped" in w for w in skipped)

    # the same customer in SERVING → the case is evaluated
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
    assert "purpose" not in raw  # the fixture was written before the field existed
    by = {m.dataset_id: m for m in datasets.list_datasets(paths.datasets_root(released.data_root))}
    assert by["ds_0001"].purpose == DatasetPurpose.TRAINING and by["ds_0002"].purpose == DatasetPurpose.SERVING
    train, serve = pipeline.current_dataset_id(released), pipeline.serving_dataset_id(released)
    assert read_dataset_manifest(paths.dataset_dir(train, released.data_root)).purpose == DatasetPurpose.TRAINING
    assert read_dataset_manifest(paths.dataset_dir(serve, released.data_root)).purpose == DatasetPurpose.SERVING


def test_stand_with_old_manifest_only(stand: Settings, tmp_path: Path) -> None:
    """The stand after the rollout: the old dataset became TRAINING, the engine's history is empty; models and
    thresholds are in place, the service is ready, a settings PATCH refits thresholds on its own data. Uploading
    the same data as SERVING (same ids) is not a conflict; the history appears without retraining."""
    train = pipeline.current_dataset_id(stand)
    assert train is not None and pipeline.serving_dataset_id(stand) is None
    maria = control_requests()["maria_safe_account"]
    with _client(stand) as c:
        h = c.get("/healthz", headers=DATA).json()
        assert h["ready"] is True
        st = c.get("/v1/status", headers=DATA).json()
        assert st["history"] == {"empty": True, "dataset_id": None, "customers": 0, "accounts": 0}
        assert st["datasets"] == {"TRAINING": ["ds_0001"], "SERVING": []}
        assert {d["purpose"] for d in c.get("/v1/training/datasets", headers=DATA).json()} == {"TRAINING"}
        snap = _snapshot(c, maria)
        assert "customer" in snap.missing  # the decision is as for a customer with no history
        assert c.post("/v1/serving/decisions", json=maria, headers=DATA).status_code == 200

        cfg_before = c.get("/v1/settings/decision-config", headers=DATA).json()["version"]
        r = c.patch("/v1/settings/decision-config", headers=ADMIN, json={
            "comment": "test bench", "changes": [{"path": "segments[*].budgets.cooling_off_or_above", "value": 0.005}]})
        assert r.status_code == 200, r.text
        assert r.json()["refit_segments"]
        assert c.get("/v1/settings/decision-config", headers=DATA).json()["version"] != cfg_before

        res = _commit(c, UPLOAD, "SERVING")
        assert res["status"] == "COMMITTED"
        st = c.get("/v1/status", headers=DATA).json()["history"]
        assert st["empty"] is False and st["customers"] == _rows(stand, "ds_0001")["customers"]
        assert "customer" not in _snapshot(c, maria).missing
        assert pipeline.current_dataset_id(stand) == train  # the training scope did not change
