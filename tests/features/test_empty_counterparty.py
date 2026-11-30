"""Postings with no counterparty or payment type, CARD account with no IBAN (BoC sandbox statements, schema 1.3).

- the online Python snapshot = SQL = the offline table row on such a dataset;
- an empty counterparty does not merge different postings into "one sender/recipient";
- an empty payment type is unknown: the posting is not part of the transfer history (and is not "foreign").
"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import pytest

from ti.contracts import SubjectType
from ti.features import build_online_store
from ti.features.offline import compute_table

from .conftest import IBAN_KEY, all_payment_ids, request_from_upload
from .test_point import FLAGS, _base_requests, assert_same, diff_rows

CP_COLUMNS = ("counterparty_iban_hash", "counterparty_country", "counterparty_bank_code", "counterparty_name",
              "supplier_name_hash", "payment_type")
MULE_ACCOUNT = "acc_student_mule"


def _blank(rows: Callable[[pd.DataFrame], pd.Series]) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def edit(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        m = rows(df)
        for c in CP_COLUMNS:
            df[c] = df[c].astype(object)
            df.loc[m, c] = None
        return df
    return edit


def _card_without_iban(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    m = df["account_id"] == "acc_maria_sav"
    df["iban_hash"] = df["iban_hash"].astype(object)
    df.loc[m, "iban_hash"] = None
    df.loc[m, "account_type"] = "CARD"
    return df


@pytest.fixture
def sparse_ds(dataset_copy):  # type: ignore[no-untyped-def]
    """Every second posting has no counterparty or type; Maria's savings are a CARD without an IBAN."""
    return dataset_copy({"transactions": _blank(lambda df: pd.Series(df.index % 2 == 0, index=df.index)),
                         "accounts": _card_without_iban}, name="sparse")


def test_python_sql_offline_agree_on_empty_counterparty(sparse_ds) -> None:  # type: ignore[no-untyped-def]
    store = build_online_store(sparse_ds, iban_hash_key=IBAN_KEY)
    for req in _base_requests():
        assert_same(store, req, allow_fallback=True)
    df, *_ = compute_table(sparse_ds, SubjectType.PAYMENT)
    offline = df.set_index("payment_id")
    for pid in all_payment_ids():
        py = store.snapshot_record(request_from_upload(pid), "python")
        off = offline.loc[pid].to_dict()
        off = {k: (None if (v is pd.NA or (not isinstance(v, str) and pd.isna(v))) else v) for k, v in off.items()}
        off.update({k: py[k] for k in FLAGS})
        assert diff_rows(py, off) == {}, pid
    acct, *_ = compute_table(sparse_ds, SubjectType.ACCOUNT)
    assert len(acct) > 0


def test_empty_senders_are_not_one_sender(dataset_copy) -> None:  # type: ignore[no-untyped-def]
    """All incoming to the mule account have no counterparty: "new senders" is 0, not 1 (empties are not merged)."""
    base, *_ = compute_table(dataset_copy(name="base"), SubjectType.ACCOUNT)
    ds = dataset_copy({"transactions": _blank(lambda df: (df["account_id"] == MULE_ACCOUNT)
                                              & (df["direction"] == "CREDIT"))}, name="nosenders")
    acct, *_ = compute_table(ds, SubjectType.ACCOUNT)
    before = base[base["account_id"] == MULE_ACCOUNT]["new_senders_48h"]
    after = acct[acct["account_id"] == MULE_ACCOUNT]["new_senders_48h"]
    assert (before.fillna(0) >= 1).any()  # in the sample the mule does have senders
    assert set(after.fillna(0)) == {0}


def test_unknown_payment_type_is_not_a_transfer(dataset_copy) -> None:  # type: ignore[no-untyped-def]
    """A customer's outgoing postings without a type skip the transfer history: history features as without them."""
    out_debits = lambda df: df["direction"] == "DEBIT"  # noqa: E731
    no_type = dataset_copy({"transactions": lambda df: df.assign(
        payment_type=df["payment_type"].astype(object).where(~out_debits(df), None))}, name="notype")
    dropped = dataset_copy({"transactions": lambda df: df[~out_debits(df)]}, name="dropped")
    a, *_ = compute_table(no_type, SubjectType.PAYMENT)
    b, *_ = compute_table(dropped, SubjectType.PAYMENT)
    cols = ["payment_id", "n_payees_180d", "n_payments_180d", "p95_amount", "first_foreign_180d", "new_payees_30d"]
    pd.testing.assert_frame_equal(a[cols].sort_values("payment_id").reset_index(drop=True),
                                  b[cols].sort_values("payment_id").reset_index(drop=True))
