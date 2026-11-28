"""Две возможные утечки из отчёта features (раздел «Что осталось»), воспроизведённые на копии образца.

Проверка — та же, что у счётчика point_in_time_violations: строка таблицы на момент t должна
совпасть с пересчётом по данным, отфильтрованным ``filter_known(t)`` (так строится онлайн-хранилище).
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
    """Нарушения point-in-time для одной строки таблицы на момент as_of."""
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
    """Проводка Марии от 2026-10-20, о которой узнали только 2026-11-20 (между tx_0008 и tx_0009)."""
    row = df[df.transaction_id == "tx_0008"].iloc[0].copy()
    row["transaction_id"] = "tx_late"
    row["event_time"] = ts("2026-10-20 11:00")
    row["known_at"] = ts("2026-11-20 11:00")
    return pd.concat([df, row.to_frame().T], ignore_index=True).astype(df.dtypes.to_dict())


def test_dormant_then_active_ignores_transactions_known_later(dataset_copy: Callable[..., Path]) -> None:
    """Снимок счёта Марии на 2026-11-01: первая проводка окна 48 ч — tx_0009 (31.10). Предыдущая
    видимая — tx_0008 (06.10, 24,9 дня), а не tx_late (20.10), о которой на 01.11 ещё не знали.
    До исправления txl брал lag по всем проводкам: 10,9 дня вместо 24,9, нарушение point-in-time."""
    ds = dataset_copy({"transactions": _late_transaction})
    t = datetime(2026, 11, 1, tzinfo=timezone.utc)
    df, *_ = compute_table(ds, SubjectType.ACCOUNT, as_of=t, with_labels=False)
    value = df.set_index("account_id").loc["acc_maria_cur", "dormant_then_active"]
    assert abs(value - 24.875) < 1e-9  # 06.10 11:00 → 31.10 08:00
    assert _violations(ds, SubjectType.ACCOUNT, t, "account_id", "acc_maria_cur") == 0


def _payment_linked_late(df: pd.DataFrame) -> pd.DataFrame:
    """Поручение Марии pmt_0034 ссылается на проводку tx_0010 (03.11 11:00), но стало известно 10.11."""
    df = df.copy()
    i = df.index[df.payment_id == "pmt_0034"][0]
    df.loc[i, "transaction_id"] = "tx_0010"
    df.loc[i, "known_at"] = ts("2026-11-10 12:00")
    return df


def test_linked_transaction_counts_until_payment_is_known(dataset_copy: Callable[..., Path]) -> None:
    """Снимок счёта Марии на 03.11 12:00: поручения ещё не знают, поэтому проводка tx_0010 —
    единственный исходящий перевод за 24 ч (cash_withdrawal_share = 0, а не NaN). До исправления
    проводку исключали как связанную с поручением, которого на этот момент ещё не видно."""
    ds = dataset_copy({"payments": _payment_linked_late})
    t = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    df, *_ = compute_table(ds, SubjectType.ACCOUNT, as_of=t, with_labels=False)
    assert df.set_index("account_id").loc["acc_maria_cur", "cash_withdrawal_share"] == 0.0
    assert _violations(ds, SubjectType.ACCOUNT, t, "account_id", "acc_maria_cur") == 0


def test_linked_pair_is_counted_once(dataset_copy: Callable[..., Path]) -> None:
    """Пара «поручение — проводка» в истории одна: представляет её та сторона, о которой узнали
    раньше (здесь проводка). Правило не зависит от момента признака, поэтому пересчёт на
    filter_known(t) даёт ту же строку при любом t."""
    ds = dataset_copy({"payments": _payment_linked_late})
    tables, _ = load_entities(ds)
    con = connect()
    try:
        register_all(con, tables)
        refs = compute_out_all(con).to_pandas()["ref_id"].tolist()
    finally:
        con.close()
    assert "tx_0010" in refs and "pmt_0034" not in refs
