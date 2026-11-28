"""Таблица признаков счетов (модель 3) на образце ds_0001."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

from ti.contracts import (
    ACCOUNT_LABEL_COLUMNS,
    FEATURE_SET_VERSION,
    SubjectType,
    feature_names,
    read_feature_table,
    read_feature_table_manifest,
)
from ti.features import build_feature_table

from .conftest import DATASET, FEATURES

AS_OF = datetime(2026, 11, 27, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pd.DataFrame]:
    out = tmp_path_factory.mktemp("fta")
    m = build_feature_table(DATASET, SubjectType.ACCOUNT, out)
    _, df = read_feature_table(out / m.feature_table_id, FEATURE_SET_VERSION)
    return out / m.feature_table_id, df


@pytest.fixture(scope="module")
def at_as_of(tmp_path_factory: pytest.TempPathFactory) -> pd.DataFrame:
    out = tmp_path_factory.mktemp("ftb")
    m = build_feature_table(DATASET, SubjectType.ACCOUNT, out, as_of=AS_OF)
    _, df = read_feature_table(out / m.feature_table_id)
    return df.set_index("account_id", drop=False)


def test_schema_matches_fixture(snapshots: tuple[Path, pd.DataFrame]) -> None:
    path, df = snapshots
    m = read_feature_table_manifest(path)
    ref = read_feature_table_manifest(FEATURES / "ft_0002")
    assert m.columns == ref.columns
    assert m.label_columns == list(ACCOUNT_LABEL_COLUMNS)
    assert m.fact_columns == []
    assert m.rows == len(df) > 0
    assert df["label_derived"].dtype == bool
    for name in feature_names(SubjectType.ACCOUNT):
        if name not in ("employment_status", "customer_type"):
            assert df[name].dtype == "float64", name


def test_daily_snapshots_only_for_active_accounts(snapshots: tuple[Path, pd.DataFrame]) -> None:
    _, df = snapshots
    assert (df["as_of"].dt.hour == 0).all() and (df["as_of"].dt.minute == 0).all()
    assert not df.duplicated(["account_id", "as_of"]).any()
    tx = pd.read_parquet(DATASET / "transactions.parquet")
    pays = pd.read_parquet(DATASET / "payments.parquet")
    accounts = pd.read_parquet(DATASET / "accounts.parquet").set_index("account_id")
    act = pd.concat(
        [
            tx[["account_id", "event_time"]],
            pays.rename(columns={"debtor_account_id": "account_id"})[["account_id", "event_time"]],
            pays.merge(accounts.reset_index(), left_on="creditor_iban_hash", right_on="iban_hash")[
                ["account_id", "event_time_x"]
            ].rename(columns={"event_time_x": "event_time"}),
        ]
    )
    for _, r in df.iterrows():
        a = act[(act.account_id == r.account_id) & (act.event_time <= r.as_of)
                & (act.event_time > r.as_of - pd.Timedelta(hours=48))]
        assert len(a) > 0, (r.account_id, r.as_of)
    # И наоборот: счёт с операцией за 48 ч до полуночи периода получил снимок.
    assert ((df.account_id == "acc_student_mule") & (df.as_of == pd.Timestamp("2026-11-21", tz="UTC"))).any()


def test_student_mule_flow_features(snapshots: tuple[Path, pd.DataFrame]) -> None:
    _, df = snapshots
    s = df[df.account_id == "acc_student_mule"].set_index("as_of")
    day = s.loc[pd.Timestamp("2026-11-22", tz="UTC")]
    assert day["new_senders_48h"] == 2.0  # два отправителя за 48 ч, оба впервые
    assert day["inflow_24h"] == 270.0
    assert day["inflow_vs_balance"] == pytest.approx(270.0 / 670.0)
    assert math.isnan(day["passthrough_ratio_24h"])  # приток < 1000
    assert day["shared_device_clients"] == 1.0  # dev_student_mule у cust_r03
    assert day["employment_status"] == "STUDENT" and day["income_band"] == 0.0
    assert day["account_age_days"] == pytest.approx(5.0)
    assert math.isnan(day["hops_to_known_mule"]) and math.isnan(day["contact_change_days"])


def test_one_row_per_account_at_as_of(at_as_of: pd.DataFrame) -> None:
    assert len(at_as_of) == 27
    assert (at_as_of["as_of"] == pd.Timestamp(AS_OF)).all()
    assert at_as_of.loc["acc_r14", "label"] == "MULE" and not at_as_of.loc["acc_r14", "label_derived"]
    assert at_as_of.loc["acc_r06", "label"] == "NOT_MULE"
    assert at_as_of.loc["acc_r06", "analyst_dismissed_days"] == pytest.approx(
        (AS_OF - datetime(2026, 10, 21, 10, tzinfo=timezone.utc)).total_seconds() / 86400
    )
    assert pd.isna(at_as_of.loc["acc_maria_cur", "label"])
    assert math.isnan(at_as_of.loc["acc_maria_cur", "analyst_dismissed_days"])


def test_derived_mule_label_and_reported_fraud(
    tmp_path: Path, dataset_copy: Callable[..., Path]
) -> None:
    """FRAUD на платёж, пришедший на счёт BoC → выведенная метка MULE и reported_fraud_count."""
    accounts = pd.read_parquet(DATASET / "accounts.parquet").set_index("account_id")
    student_hash = accounts.loc["acc_student_mule", "iban_hash"]

    def payments(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.loc[df.payment_id == "pmt_0021", "creditor_iban_hash"] = student_hash
        return df

    def labels(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        i = df.index[(df.subject_type == "PAYMENT") & (df.subject_id == "pmt_0021")]
        if len(i) == 0:
            row = df.iloc[0].copy()
            row["subject_id"] = "pmt_0021"
            i = [len(df)]
            df.loc[len(df)] = row
        df.loc[i, ["label", "scam_type", "source"]] = ["FRAUD", "SAFE_ACCOUNT", "ANALYST"]
        df.loc[i, "event_time"] = pd.Timestamp("2026-11-13 12:00", tz="UTC")
        df.loc[i, "known_at"] = pd.Timestamp("2026-11-24 12:00", tz="UTC")
        return df

    ds = dataset_copy({"payments": payments, "labels": labels})
    m = build_feature_table(ds, SubjectType.ACCOUNT, tmp_path / "ft", as_of=AS_OF)
    _, df = read_feature_table(tmp_path / "ft" / m.feature_table_id)
    s = df.set_index("account_id").loc["acc_student_mule"]
    assert s["label"] == "MULE" and s["label_derived"]
    assert s["label_known_at"] == pd.Timestamp("2026-11-24 12:00", tz="UTC")
    assert s["reported_fraud_count"] == 1.0
    # До того, как жалоба стала известна, она не считается.
    early = datetime(2026, 11, 20, tzinfo=timezone.utc)
    m2 = build_feature_table(ds, SubjectType.ACCOUNT, tmp_path / "ft", as_of=early)
    _, df2 = read_feature_table(tmp_path / "ft" / m2.feature_table_id)
    assert df2.set_index("account_id").loc["acc_student_mule", "reported_fraud_count"] == 0.0
