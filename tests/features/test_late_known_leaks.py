"""Two possible leaks from the features report (section "What remains"), reproduced on a copy of the sample.

The check is the same as for the point_in_time_violations counter: a table row at time t must
match a recomputation on data filtered by ``filter_known(t)`` (this is how the online store is built).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from ti.contracts import SubjectType
from ti.features.engine import Flags, compute_out_all, register_all
from ti.features.frames import connect, load_entities
from ti.features.offline import compute_table, count_pit_violations

from .conftest import ts


def _violations(ds: Path, subject: SubjectType, as_of: datetime, key: str, subject_id: str) -> int:
    """Point-in-time violations for one table row at time as_of."""
    df, *_ = compute_table(ds, subject, as_of=as_of, with_labels=False)
    rows = df[(df[key] == subject_id) & (pd.to_datetime(df["as_of"], utc=True) == pd.Timestamp(as_of))]
    assert len(rows) == 1
    tables, present = load_entities(ds)
    con = connect()
    try:
        register_all(con, tables)
        con.register("out_all", compute_out_all(con))
        return count_pit_violations(con, tables, Flags.from_present(present), subject, rows)
    finally:
        con.close()


def _late_transaction(df: pd.DataFrame) -> pd.DataFrame:
    """Maria's transaction of 2026-10-20 that became known only on 2026-11-20 (between tx_0008 and tx_0009)."""
    row = df[df.transaction_id == "tx_0008"].iloc[0].copy()
    row["transaction_id"] = "tx_late"
    row["event_time"] = ts("2026-10-20 11:00")
    row["known_at"] = ts("2026-11-20 11:00")
    return pd.concat([df, row.to_frame().T], ignore_index=True).astype(df.dtypes.to_dict())


def test_dormant_then_active_ignores_transactions_known_later(dataset_copy: Callable[..., Path]) -> None:
    """Snapshot of Maria's account on 2026-11-01: the first transaction in the 48 h window is tx_0009 (31.10). The
    previous visible one is tx_0008 (06.10, 24.9 days), not tx_late (20.10), which was not yet known on 01.11.
    Before the fix, txl took the lag over all transactions: 10.9 days instead of 24.9, a point-in-time violation."""
    ds = dataset_copy({"transactions": _late_transaction})
    t = datetime(2026, 11, 1, tzinfo=timezone.utc)
    df, *_ = compute_table(ds, SubjectType.ACCOUNT, as_of=t, with_labels=False)
    value = df.set_index("account_id").loc["acc_maria_cur", "dormant_then_active"]
    assert abs(value - 24.875) < 1e-9  # 06.10 11:00 → 31.10 08:00
    assert _violations(ds, SubjectType.ACCOUNT, t, "account_id", "acc_maria_cur") == 0


def _payment_linked_late(df: pd.DataFrame) -> pd.DataFrame:
    """Maria's payment order pmt_0034 refers to transaction tx_0010 (03.11 11:00), but became known on 10.11."""
    df = df.copy()
    i = df.index[df.payment_id == "pmt_0034"][0]
    df.loc[i, "transaction_id"] = "tx_0010"
    df.loc[i, "known_at"] = ts("2026-11-10 12:00")
    return df


def test_linked_transaction_counts_until_payment_is_known(dataset_copy: Callable[..., Path]) -> None:
    """Snapshot of Maria's account on 03.11 12:00: the payment order is not known yet, so transaction tx_0010 is
    the only outgoing transfer in 24 h (cash_withdrawal_share = 0, not NaN). Before the fix the
    transaction was excluded as linked to a payment order that is not yet visible at that time."""
    ds = dataset_copy({"payments": _payment_linked_late})
    t = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    df, *_ = compute_table(ds, SubjectType.ACCOUNT, as_of=t, with_labels=False)
    assert df.set_index("account_id").loc["acc_maria_cur", "cash_withdrawal_share"] == 0.0
    assert _violations(ds, SubjectType.ACCOUNT, t, "account_id", "acc_maria_cur") == 0


def test_linked_pair_is_counted_once(dataset_copy: Callable[..., Path]) -> None:
    """A "payment order — transaction" pair appears once in the history: it is represented by the side that
    became known first (here the transaction). The rule does not depend on the feature time, so recomputing
    on filter_known(t) gives the same row for any t."""
    ds = dataset_copy({"payments": _payment_linked_late})
    tables, _ = load_entities(ds)
    con = connect()
    try:
        register_all(con, tables)
        refs = compute_out_all(con).to_pandas()["ref_id"].tolist()
    finally:
        con.close()
    assert "tx_0010" in refs and "pmt_0034" not in refs
