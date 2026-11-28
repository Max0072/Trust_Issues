"""Выгрузка песочницы BoC проходит commit как SERVING (схема датасета 1.3), и решения по её клиенту
считаются на этой истории: проводки без контрагента и типа платежа, счёт CARD без IBAN. Без сети."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from ti.api import pipeline
from ti.contracts import DatasetPurpose, PaymentRequest, paths, read_dataset_entity, read_dataset_manifest

from .conftest import DATA, control_requests
from .test_sources_boc import SandboxLikeBoc, boc_env  # noqa: F401 - фикстура окружения BoC

CUSTOMER = "cust_boc_demo"


def _request(payment_id: str, account_id: str) -> dict:
    req = dict(control_requests()["andreas_usual_supplier"])
    # данные выгрузки известны с момента выгрузки (known_at = сейчас): платёж — после неё
    req.update(payment_id=payment_id, customer_id=CUSTOMER, debtor_account_id=account_id,
               requested_at=datetime.now(timezone.utc).isoformat())
    req["session"] = {**req["session"], "session_id": f"ses_{payment_id}"}
    return req


def test_boc_upload_commits_as_serving_and_decides(ready_client: TestClient, boc_env: None) -> None:  # noqa: F811
    c = ready_client
    c.app.state.boc_transport = SandboxLikeBoc()
    r = c.post("/v1/serving/sources/boc/datasets", json={"customer_id": CUSTOMER}, headers=DATA)
    assert r.status_code == 201, r.text
    res = c.post(f"/v1/serving/datasets/{r.json()['upload_id']}/commit?wait=true", headers=DATA)
    assert res.status_code == 200, res.text
    rep = res.json()
    assert rep["status"] == "COMMITTED"
    assert all(not e["errors"] for e in rep["entities"].values())
    nulls = {w["field"] for w in rep["entities"]["transactions"]["warnings"] if w["check"] == "null_share"}
    assert {"counterparty_iban", "counterparty_name", "payment_type"} <= nulls  # пропуски видны в отчёте

    svc = c.app.state.service
    s = svc.settings
    ds = paths.dataset_dir(rep["dataset_id"], s.data_root)
    assert read_dataset_manifest(ds).purpose == DatasetPurpose.SERVING
    acc = {a["account_id"]: a for a in read_dataset_entity(ds, "accounts").to_pylist()}
    card = acc["351092345672"]
    assert card["iban_hash"] is None and card["account_type"] == "CARD"  # не выдуман
    tx = read_dataset_entity(ds, "transactions").to_pylist()
    assert tx and all(t["counterparty_iban_hash"] is None and t["payment_type"] is None for t in tx)
    assert rep["dataset_id"] in svc.engine.status.serving_datasets

    for pid, account in (("p_boc_cur", "351012345671"), ("p_boc_card", "351092345672")):
        snap = svc.engine.store.snapshot(PaymentRequest.model_validate(_request(pid, account)))
        assert "customer" not in snap.missing and "debtor_account" not in snap.missing, snap.missing
        d = c.post("/v1/serving/decisions", json=_request(pid, account), headers=DATA)
        assert d.status_code == 200, d.text
        assert 0.0 <= d.json()["risk_score"] <= 1.0
    assert pipeline.serving_dataset_id(s) is not None

    # граф счёта: проводки без контрагента не склеиваются в одного отправителя/получателя
    for account in ("351012345671", "351092345672"):
        g = c.get(f"/v1/serving/accounts/{account}/graph", headers=DATA)
        assert g.status_code == 200, g.text
        assert g.json()["senders"] == [] and g.json()["receivers"] == []
