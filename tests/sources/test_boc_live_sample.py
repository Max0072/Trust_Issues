"""Настоящий ответ песочницы BoC (data/boc_live_sample.json: счета и выписки, тестовые данные банка)
проходит commit как SERVING, и решение по клиенту из него считается. Без сети и без HTTP-маршрутов.

Чем живой ответ грязнее подставных: проводки платежей, инициированных через API, — только id, сумма и
даты (нет dcInd, description, transactionType), одна ещё и без валюты; остаток счёта неизменный
(50 000) и датирован 2017 годом (infoTimeStamp), а проводки — 2026; карточный счёт и счета без
проводок; у счёта и кредита — общий IBAN.
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app, pipeline
from ti.api.service import AuthConfig
from ti.contracts import (
    DatasetPurpose,
    PaymentRequest,
    paths,
    read_control_cases,
    read_dataset_entity,
    read_dataset_manifest,
)
from ti.api.pipeline import Settings
from ti.sources import boc
from ti.sources.boc import mapping as M

HERE = Path(__file__).resolve().parent
SAMPLE = json.loads((HERE / "data" / "boc_live_sample.json").read_text(encoding="utf-8"))
FIX = HERE.parents[0] / "fixtures"
IBAN_KEY = json.loads((FIX / "fixture_info.json").read_text())["iban_hash_key"].encode()
FETCHED = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
CUSTOMER = "cust_boc_live"
CURRENT = "351012345671"
CARD = "351092345672"


def _upload() -> boc.UploadTables:
    return boc.to_upload(SAMPLE["accounts"], SAMPLE["statements"], fetched_at=FETCHED,
                         default_customer_id=CUSTOMER)


def test_live_sample_mapping_skips_incomplete_and_does_not_invent() -> None:
    t = _upload()
    # 4 проводки без dcInd (одна из них и без валюты) — пропущены и посчитаны, не выдуманы
    assert t.skipped == {M.SKIP_NO_DIRECTION: 4}
    tx = t.transactions.to_pylist()
    assert len(tx) == 4
    assert all(r["direction"] in {"DEBIT", "CREDIT"} and r["currency"] == "EUR"
               and r["amount_eur"] == r["amount"] for r in tx)
    # остаток 50 000 датирован 2017 годом, а проводки — 2026: обратный счёт был бы ложным → пусто
    assert all(r["balance_after"] is None for r in tx)
    acc = {a["account_id"]: a for a in t.accounts.to_pylist()}
    assert len(acc) == 6 and acc[CARD]["account_type"] == "CARD"
    assert {a["account_type"] for a in acc.values()} == {"CURRENT", "CARD", "SAVINGS", "DEPOSIT", "LOAN"}


def test_balance_after_rules() -> None:
    def row(i: str, d: date, direction: str, amount: float) -> dict:
        return {"transaction_id": i, "booking_datetime": datetime(d.year, d.month, d.day, tzinfo=timezone.utc),
                "direction": direction, "amount": amount, "balance_after": -1.0}

    def fresh() -> list[dict]:
        return [row("a", date(2026, 11, 1), "CREDIT", 10.0), row("b", date(2026, 11, 2), "DEBIT", 3.0),
                row("c", date(2026, 11, 3), "DEBIT", 2.0)]

    rows = fresh()
    M.fill_balance_after(rows, 100.0, balance_as_of=date(2026, 11, 3))
    assert [r["balance_after"] for r in rows] == [105.0, 102.0, 100.0]
    rows = fresh()  # остаток старше последней проводки
    M.fill_balance_after(rows, 100.0, balance_as_of=date(2026, 11, 2))
    assert [r["balance_after"] for r in rows] == [None, None, None]
    rows = fresh()  # пропущенная проводка 2 ноября: до её дня включительно — неизвестно
    M.fill_balance_after(rows, 100.0, skipped_dates=[date(2026, 11, 2)])
    assert [r["balance_after"] for r in rows] == [None, None, 100.0]
    rows = fresh()  # пропуск без даты — неизвестно везде
    M.fill_balance_after(rows, 100.0, skipped_dates=[None])
    assert [r["balance_after"] for r in rows] == [None, None, None]
    rows = fresh()
    M.fill_balance_after(rows, None)
    assert [r["balance_after"] for r in rows] == [None, None, None]


def test_skip_reasons() -> None:
    st = {"transaction": [
        {"id": "1", "dcInd": "DEBIT", "postingDate": "01/11/2026", "transactionAmount": {"amount": 1, "currency": "EUR"}},
        {"id": "1", "dcInd": "DEBIT", "postingDate": "01/11/2026", "transactionAmount": {"amount": 1, "currency": "EUR"}},
        {"id": "2", "dcInd": "DEBIT", "postingDate": "01/11/2026", "transactionAmount": {"amount": 1}},
        {"id": "3", "dcInd": "DEBIT", "postingDate": "01/11/2026", "transactionAmount": {"currency": "EUR"}},
        {"id": "4", "dcInd": "DEBIT", "postingDate": "01/11/2026", "transactionAmount": {"amount": 1, "currency": "USD"}},
        {"id": "5", "dcInd": "DEBIT", "transactionAmount": {"amount": 1, "currency": "EUR"}},
        {"dcInd": "DEBIT", "postingDate": "01/11/2026", "transactionAmount": {"amount": 1, "currency": "EUR"}},
        {"id": "6", "dcInd": "?", "postingDate": "01/11/2026", "transactionAmount": {"amount": 1, "currency": "EUR"}},
        {"id": "7", "dcInd": "CREDIT", "postingDate": "01/11/2026", "transactionAmount": {"amount": "nan", "currency": "EUR"}},
    ]}
    t = boc.to_upload([{"accountId": "A", "currency": "EUR"}], {"A": st, "GONE": st}, fetched_at=FETCHED,
                      default_customer_id=CUSTOMER)
    assert t.transactions.num_rows == 1
    assert t.skipped == {
        M.SKIP_DUPLICATE: 1, M.SKIP_NO_CURRENCY: 1, M.SKIP_NO_AMOUNT: 2, M.SKIP_NOT_EUR: 1,
        M.SKIP_NO_DATE: 1, M.SKIP_NO_ID: 1, M.SKIP_NO_DIRECTION: 1, M.SKIP_UNKNOWN_ACCOUNT: len(st["transaction"]),
    }


@pytest.fixture
def svc(tmp_path: Path) -> Iterator[object]:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)  # выпущенные модели образца: решения принимаются
    app = create_app(Settings(data_root=root, iban_hash_key=IBAN_KEY), AuthConfig(data_key="d", admin_key="a"))
    with TestClient(app):
        yield app.state.service


def _request(payment_id: str, account_id: str) -> PaymentRequest:
    cases = read_control_cases(FIX / "upload" / "control_cases.json").cases
    req = next(c for c in cases if c.case_id == "andreas_usual_supplier").request.model_dump(mode="json")
    req.update(payment_id=payment_id, customer_id=CUSTOMER, debtor_account_id=account_id,
               requested_at=datetime.now(timezone.utc).isoformat())
    req["session"] = {**req["session"], "session_id": f"ses_{payment_id}"}
    return PaymentRequest.model_validate(req)


def test_live_sample_commits_as_serving_and_decides(svc, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    s = svc.settings
    tables = _upload()
    up = pipeline.upload_create(s, DatasetPurpose.SERVING)
    for entity, path in boc.write_upload(tables, tmp_path / "files").items():
        pipeline.upload_put(up, entity, path, s, fmt="parquet")
    rep = pipeline.upload_commit(up, s, source="test:boc_live")
    assert rep.status == "COMMITTED", rep.model_dump_json(indent=1)
    assert all(not e.errors for e in rep.entities.values()), {k: e.errors for k, e in rep.entities.items() if e.errors}
    nulls = {w.field for w in rep.entities["transactions"].warnings if w.check == "null_share"}
    assert "balance_after" in nulls  # пропуск виден в отчёте, а не ошибка

    ds = paths.dataset_dir(rep.dataset_id, s.data_root)
    assert read_dataset_manifest(ds).purpose == DatasetPurpose.SERVING
    tx = read_dataset_entity(ds, "transactions").to_pylist()
    assert len(tx) == 4 and all(t["balance_after"] is None for t in tx)

    svc.after_commit(rep)
    assert rep.dataset_id in svc.engine.status.serving_datasets
    for pid, account in (("p_live_cur", CURRENT), ("p_live_card", CARD)):
        req = _request(pid, account)
        snap = svc.engine.store.snapshot(req)
        assert "customer" not in snap.missing and "debtor_account" not in snap.missing, snap.missing
        d = svc.engine.decide(req)
        assert 0.0 <= d.risk_score <= 1.0
