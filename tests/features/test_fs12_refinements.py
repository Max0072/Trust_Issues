"""fs-1.2 refinement of 2026-11-29: the meaning of three payment features.

* ``count_to_new_payees_24h`` — the number of distinct new payees (IBAN) within SPLIT_HOURS, including
  the current one; two payments to the same new payee count as one.
* ``payee_amount_growth`` — only with PAYEE_GROWTH_MIN_PAYMENTS or more past payments
  to this payee within HISTORY_DAYS; otherwise empty.
* ``payee_institution_type`` — fallback step by the payee's bank (bank_code): if all payees records
  of this bank known at t have one type from CRYPTO_INSTITUTIONS → that type.

Each case is checked by three computations: the offline table (batch SQL), the online Python snapshot
(:mod:`ti.features.point`) and the online SQL snapshot on a slice; plus the reference SQL formula
(``reference=True``) on the whole dataset.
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

NEW_1 = "CY90002001280000000000009001"  # bank CY:002 (an ordinary bank)
NEW_2 = "CY91002001280000000000009002"
CRYPTO_NEW = "LT00325000000000009901"  # bank LT:32500: in the fixture all payees records are CRYPTO_VASP
CRYPTO_OTHER = "LT00325000000000009902"
GROWTH_PAYEE = "CY35002001280000000000000203"  # payee of pmt_0003 (cust_r03, 420 €)

# (payment_id, template, moment, IBAN, amount)
A_CASES = [
    ("a1", "pmt_0001", "2026-11-20 10:00", NEW_1, 420.0),
    ("a2", "pmt_0001", "2026-11-20 10:01", NEW_1, 650.0),  # the remainder to the same new payee
    ("a3", "pmt_0001", "2026-11-20 10:02", NEW_2, 100.0),  # a second new payee
]
B_CASES = [
    ("g1", "pmt_0003", "2026-10-01 12:00", GROWTH_PAYEE, 400.0),  # 1 past payment
    ("g2", "pmt_0003", "2026-10-10 12:00", GROWTH_PAYEE, 500.0),  # 2
    ("g3", "pmt_0003", "2026-10-20 12:00", GROWTH_PAYEE, 900.0),  # 3: 900 / median(420, 400, 500)
]
C_CASES = [
    ("c1", "pmt_0005", "2026-11-21 12:00", CRYPTO_NEW, 300.0),
    ("c2", "pmt_0005", "2026-11-26 12:00", CRYPTO_NEW, 300.0),
]
CASES = A_CASES + B_CASES + C_CASES
LATE_BANK_KNOWN = "2026-11-25 12:00"  # a BANK record in LT:32500, known between c1 and c2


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
    """Another customer's payee record in LT:32500 with type BANK, known only from 25.11."""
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
    """Offline row of each added payment; also checks online Python = online SQL =
    offline, and batch SQL = reference formula."""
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
    """An advance of 420 € and a minute later the remaining 650 € to the same new payee: one payee,
    the amount is both parts. A third payment to another new payee makes two."""
    assert base["a1"]["count_to_new_payees_24h"] == 1.0
    assert base["a2"]["count_to_new_payees_24h"] == 1.0
    assert base["a2"]["amount_to_new_payees_24h"] == pytest.approx(1070.0)  # the amount did not change
    assert base["a3"]["count_to_new_payees_24h"] == 2.0
    assert base["a3"]["amount_to_new_payees_24h"] == pytest.approx(1170.0)


def test_payee_amount_growth_needs_min_payments(base: dict[str, dict]) -> None:
    assert PAYEE_GROWTH_MIN_PAYMENTS == 3
    for pid in ("g1", "g2"):  # 1 and 2 past payments to this payee
        v = base[pid]["payee_amount_growth"]
        assert v is None or math.isnan(v), pid
    assert base["g3"]["payee_amount_growth"] == pytest.approx(900.0 / 420.0)
    # a2: one past payment to the same payee, so no growth (previously 650 / 420)
    v = base["a2"]["payee_amount_growth"]
    assert v is None or math.isnan(v)


def test_institution_type_from_crypto_bank(base: dict[str, dict]) -> None:
    """A new IBAN at a bank where all known payee records are CRYPTO_VASP."""
    for pid in ("c1", "c2"):
        assert base[pid]["payee_institution_type"] == "CRYPTO_VASP", pid
        assert base[pid]["fact_payee_institution_type"] == "CRYPTO_VASP", pid
    # an ordinary bank (CY:002, all BANK): the step does not fire, as before
    assert base["a1"]["payee_institution_type"] == "UNKNOWN"


def test_institution_type_mixed_bank_and_point_in_time(dataset_copy: Callable[..., Path]) -> None:
    """A BANK record at the same bank, known from 25.11: before that moment it is not counted
    (c1 is CRYPTO_VASP); after it the bank is mixed and the step does not fire (c2 is UNKNOWN, as before)."""
    ds = dataset_copy({"payments": _add_payments, "payees": _add_late_bank_payee})
    rows = _rows(ds)
    assert rows["c1"]["payee_institution_type"] == "CRYPTO_VASP"
    assert rows["c2"]["payee_institution_type"] == "UNKNOWN"
    assert rows["c2"]["fact_payee_institution_type"] == "UNKNOWN"


def test_institution_type_bank_step_is_point_in_time_at_any_moment(dataset_copy: Callable[..., Path]) -> None:
    """The online slice carries only the bank's representatives (the first record of each type); at moments
    around the late record's known_at, Python = SQL and the answer changes exactly at known_at."""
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
