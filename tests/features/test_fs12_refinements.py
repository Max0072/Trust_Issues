"""Уточнение fs-1.2 от 2026-11-29: смысл трёх признаков платежа.

* ``count_to_new_payees_24h`` — число разных новых получателей (IBAN) за SPLIT_HOURS, включая
  текущего; два платежа одному новому получателю — один.
* ``payee_amount_growth`` — только при PAYEE_GROWTH_MIN_PAYMENTS и более прошлых платежах
  этому получателю за HISTORY_DAYS; иначе пусто.
* ``payee_institution_type`` — запасной шаг по банку получателя (bank_code): все записи payees
  этого банка, известные на t, одного типа из CRYPTO_INSTITUTIONS → этот тип.

Каждый случай проверяется тремя расчётами: офлайн-таблица (пакетный SQL), онлайн-снимок
Python (:mod:`ti.features.point`) и онлайн-снимок SQL на срезе; плюс эталонная формула SQL
(``reference=True``) на всём датасете.
"""

from __future__ import annotations

import math
import shutil
from datetime import timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

from ti.contracts import (
    SubjectType,
    dataset_entity_path,
    hash_iban,
    iban_bank_code,
    iban_country,
    read_dataset_entity,
    write_entity,
)
from ti.features.definitions import PAYEE_GROWTH_MIN_PAYMENTS
from ti.features.engine import Flags
from ti.features.frames import connect, load_entities
from ti.features.offline import compute_table
from ti.features.online import InMemoryOnlineStore, build_online_store

from .conftest import DATASET, IBAN_KEY, request_from_upload, ts
from .test_history_scaling import _assert_identical, _features
from .test_point import FLAGS, diff_rows

NEW_1 = "CY90002001280000000000009001"  # банк CY:002 (обычный банк)
NEW_2 = "CY91002001280000000000009002"
CRYPTO_NEW = "LT00325000000000009901"  # банк LT:32500: в образце все записи payees — CRYPTO_VASP
CRYPTO_OTHER = "LT00325000000000009902"
GROWTH_PAYEE = "CY35002001280000000000000203"  # получатель pmt_0003 (cust_r03, 420 €)

# (payment_id, шаблон, момент, IBAN, сумма)
A_CASES = [
    ("a1", "pmt_0001", "2026-11-20 10:00", NEW_1, 420.0),
    ("a2", "pmt_0001", "2026-11-20 10:01", NEW_1, 650.0),  # остаток тому же новому получателю
    ("a3", "pmt_0001", "2026-11-20 10:02", NEW_2, 100.0),  # второй новый получатель
]
B_CASES = [
    ("g1", "pmt_0003", "2026-10-01 12:00", GROWTH_PAYEE, 400.0),  # 1 прошлый платёж
    ("g2", "pmt_0003", "2026-10-10 12:00", GROWTH_PAYEE, 500.0),  # 2
    ("g3", "pmt_0003", "2026-10-20 12:00", GROWTH_PAYEE, 900.0),  # 3: 900 / median(420, 400, 500)
]
C_CASES = [
    ("c1", "pmt_0005", "2026-11-21 12:00", CRYPTO_NEW, 300.0),
    ("c2", "pmt_0005", "2026-11-26 12:00", CRYPTO_NEW, 300.0),
]
CASES = A_CASES + B_CASES + C_CASES
LATE_BANK_KNOWN = "2026-11-25 12:00"  # запись BANK в LT:32500, известная между c1 и c2


def _add_payments(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, tpl, t, iban, amount in CASES:
        r = df[df.payment_id == tpl].iloc[0].copy()
        r["payment_id"] = pid
        r["requested_at"] = r["event_time"] = r["known_at"] = ts(t)
        r["creditor_iban_hash"] = hash_iban(iban, IBAN_KEY)
        r["creditor_country"] = iban_country(iban)
        r["creditor_bank_code"] = iban_bank_code(iban)
        r["amount"] = r["amount_eur"] = amount
        r["outcome"] = "EXECUTED"
        r["transaction_id"] = None
        rows.append(r)
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True).astype(df.dtypes.to_dict())


def _add_late_bank_payee(df: pd.DataFrame) -> pd.DataFrame:
    """Запись получателя другого клиента в LT:32500 с типом BANK, известная только с 25.11."""
    r = df[df.bank_code == "LT:32500"].iloc[0].copy()
    r["payee_id"] = "pay_late_bank"
    r["customer_id"] = "cust_r05"
    r["iban_hash"] = hash_iban(CRYPTO_OTHER, IBAN_KEY)
    r["institution_type"] = "BANK"
    r["created_at"] = r["event_time"] = r["known_at"] = ts(LATE_BANK_KNOWN)
    return pd.concat([df, r.to_frame().T], ignore_index=True).astype(df.dtypes.to_dict())


def _request(pid: str):
    case = next(c for c in CASES if c[0] == pid)
    _, tpl, t, iban, amount = case
    return request_from_upload(tpl).model_copy(update={
        "payment_id": pid, "requested_at": ts(t).to_pydatetime(), "creditor_iban": iban,
        "amount": amount, "currency": "EUR"})


def _rows(ds: Path) -> dict[str, dict]:
    """Офлайн-строка каждого добавленного платежа; заодно проверка: онлайн Python = онлайн SQL =
    офлайн, и пакетный SQL = эталонная формула."""
    df, *_ = compute_table(ds, SubjectType.PAYMENT)
    offline = df.set_index("payment_id")
    store = build_online_store(ds, iban_hash_key=IBAN_KEY)
    assert isinstance(store, InMemoryOnlineStore)
    out = {}
    for pid, *_ in CASES:
        req = _request(pid)
        py = store.snapshot_record(req, "python")
        sql = store.snapshot_record(req, "sql")
        assert diff_rows(py, sql) == {}, pid
        off = offline.loc[pid].to_dict()
        off = {k: (None if (v is pd.NA or (not isinstance(v, str) and pd.isna(v))) else v) for k, v in off.items()}
        off.update({k: py[k] for k in FLAGS})
        assert diff_rows(py, off) == {}, pid
        out[pid] = py
    tables, present = load_entities(ds)
    flags = Flags.from_present(present)
    con = connect()
    try:
        fast = _features(con, tables, reference=False, flags=flags)
        ref = _features(con, tables, reference=True, flags=flags)
    finally:
        con.close()
    _assert_identical(fast, ref)
    return out


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    dst = tmp_path_factory.mktemp("fs12") / "ds"
    shutil.copytree(DATASET, dst)
    df = read_dataset_entity(dst, "payments").to_pandas()
    write_entity(dataset_entity_path(dst, "payments"), _add_payments(df), "payments", stored=True)
    return _rows(dst)


def test_count_to_new_payees_counts_distinct_payees(base: dict[str, dict]) -> None:
    """Аванс 420 € и через минуту остаток 650 € тому же новому получателю: один получатель,
    сумма — обе части. Третий платёж другому новому получателю — два."""
    assert base["a1"]["count_to_new_payees_24h"] == 1.0
    assert base["a2"]["count_to_new_payees_24h"] == 1.0
    assert base["a2"]["amount_to_new_payees_24h"] == pytest.approx(1070.0)  # сумма не менялась
    assert base["a3"]["count_to_new_payees_24h"] == 2.0
    assert base["a3"]["amount_to_new_payees_24h"] == pytest.approx(1170.0)


def test_payee_amount_growth_needs_min_payments(base: dict[str, dict]) -> None:
    assert PAYEE_GROWTH_MIN_PAYMENTS == 3
    for pid in ("g1", "g2"):  # 1 и 2 прошлых платежа этому получателю
        v = base[pid]["payee_amount_growth"]
        assert v is None or math.isnan(v), pid
    assert base["g3"]["payee_amount_growth"] == pytest.approx(900.0 / 420.0)
    # a2: один прошлый платёж тому же получателю — роста нет (раньше было 650 / 420)
    v = base["a2"]["payee_amount_growth"]
    assert v is None or math.isnan(v)


def test_institution_type_from_crypto_bank(base: dict[str, dict]) -> None:
    """Новый IBAN в банке, где все известные записи получателей — CRYPTO_VASP."""
    for pid in ("c1", "c2"):
        assert base[pid]["payee_institution_type"] == "CRYPTO_VASP", pid
        assert base[pid]["fact_payee_institution_type"] == "CRYPTO_VASP", pid
    # обычный банк (CY:002, все BANK) — шаг не срабатывает: как раньше
    assert base["a1"]["payee_institution_type"] == "UNKNOWN"


def test_institution_type_mixed_bank_and_point_in_time(dataset_copy: Callable[..., Path]) -> None:
    """Запись BANK в том же банке, известная с 25.11: до этого момента она не учитывается
    (c1 — CRYPTO_VASP), после — банк смешанный, шаг не срабатывает (c2 — UNKNOWN, как раньше)."""
    ds = dataset_copy({"payments": _add_payments, "payees": _add_late_bank_payee})
    rows = _rows(ds)
    assert rows["c1"]["payee_institution_type"] == "CRYPTO_VASP"
    assert rows["c2"]["payee_institution_type"] == "UNKNOWN"
    assert rows["c2"]["fact_payee_institution_type"] == "UNKNOWN"


def test_institution_type_bank_step_is_point_in_time_at_any_moment(dataset_copy: Callable[..., Path]) -> None:
    """Онлайн-срез несёт только представителей банка (первая запись каждого типа); на моменты
    вокруг known_at поздней записи Python = SQL и ответ меняется ровно на known_at."""
    ds = dataset_copy({"payments": _add_payments, "payees": _add_late_bank_payee})
    store = build_online_store(ds, iban_hash_key=IBAN_KEY)
    assert isinstance(store, InMemoryOnlineStore)
    k = ts(LATE_BANK_KNOWN).to_pydatetime()
    for shift, want in ((-timedelta(microseconds=1), "CRYPTO_VASP"), (timedelta(0), "UNKNOWN"),
                        (timedelta(hours=1), "UNKNOWN")):
        req = _request("c1").model_copy(update={"payment_id": f"c_at_{shift}", "requested_at": k + shift})
        py = store.snapshot_record(req, "python")
        sql = store.snapshot_record(req, "sql")
        assert diff_rows(py, sql) == {}
        assert py["payee_institution_type"] == want, shift
    assert store.sql_fallbacks == 0
