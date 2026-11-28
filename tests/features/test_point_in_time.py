"""Нет утечки: строка с known_at позже момента не влияет на признак."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from ti.contracts import SubjectType, feature_names
from ti.features.offline import compute_table

from .conftest import DATASET, same_value

PAYMENT = "pmt_0022"  # cust_r02, acc_r02, 2026-10-11 14:00, новый зарубежный IBAN
T = pd.Timestamp("2026-10-11 14:00", tz="UTC")


def _features(ds: Path, subject: SubjectType = SubjectType.PAYMENT) -> pd.DataFrame:
    df, *_ = compute_table(ds, subject)
    return df.set_index("payment_id")


def _diff(a: pd.Series, b: pd.Series) -> dict[str, tuple]:
    return {f: (a[f], b[f]) for f in feature_names(SubjectType.PAYMENT) if not same_value(a[f], b[f])}


def _late_debit(known_at: pd.Timestamp) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Дебет cust_r02 тому же IBAN за день до платежа, известный в known_at."""
    pays = pd.read_parquet(DATASET / "payments.parquet").set_index("payment_id")
    iban = pays.loc[PAYMENT, "creditor_iban_hash"]

    def edit(df: pd.DataFrame) -> pd.DataFrame:
        row = df[df.account_id == "acc_r02"].iloc[-1].copy()
        row["transaction_id"] = "tx_late"
        row["direction"] = "DEBIT"
        row["amount"] = row["amount_eur"] = 5000.0
        row["counterparty_iban_hash"] = iban
        row["counterparty_country"] = "LT"
        row["payment_type"] = "SEPA_INSTANT"
        row["category"] = "TRANSFER"
        row["booking_datetime"] = row["event_time"] = T - pd.Timedelta(days=1)
        row["known_at"] = known_at
        row["balance_after"] = 100.0
        return pd.concat([df, row.to_frame().T], ignore_index=True)

    return edit


def test_late_transaction_does_not_change_features(dataset_copy: Callable[..., Path]) -> None:
    base = _features(DATASET).loc[PAYMENT]
    late = _features(dataset_copy({"transactions": _late_debit(T + pd.Timedelta(days=3))}, "late")).loc[PAYMENT]
    assert _diff(base, late) == {}
    for c in ("fact_payee_established", "fact_payee_on_watchlist"):
        assert base[c] == late[c]
    # Та же строка, известная до момента, меняет признаки (проверка, что тест чувствителен).
    known = _features(dataset_copy({"transactions": _late_debit(T - pd.Timedelta(hours=1))}, "known")).loc[PAYMENT]
    changed = _diff(base, known)
    assert {"payee_is_new", "n_payments_180d", "amount_share_of_balance", "first_foreign_180d"} <= set(changed)
    assert known["payee_is_new"] == 0.0


def test_late_customer_kyc_and_label_are_invisible(dataset_copy: Callable[..., Path]) -> None:
    def customers(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.loc[df.customer_id == "cust_r02", "known_at"] = T + pd.Timedelta(days=1)
        return df

    accounts = pd.read_parquet(DATASET / "accounts.parquet")
    pays = pd.read_parquet(DATASET / "payments.parquet").set_index("payment_id")

    # Сделаем получателя pmt_0022 счётом BoC с меткой MULE, известной после платежа.
    def make_internal(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.loc[df.account_id == "acc_r19", "iban_hash"] = pays.loc[PAYMENT, "creditor_iban_hash"]
        return df

    ds = dataset_copy({"customers": customers, "accounts": make_internal}, "kyc")
    row = _features(ds).loc[PAYMENT]
    assert pd.isna(row["age"]) and row["customer_type"] is None and pd.isna(row["has_trusted_contact"])
    assert row["fact_payee_is_internal"] and row["fact_payee_account_id"] == "acc_r19"
    # Метка MULE на acc_r19 известна 2026-10-21 > 2026-10-11 → на момент платежа не watchlist.
    assert not row["fact_payee_on_watchlist"]
    assert accounts.shape[0] == 27
