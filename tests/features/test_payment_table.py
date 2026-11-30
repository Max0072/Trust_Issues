"""Payment feature table on the ds_0001 sample."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from ti.contracts import (
    FEATURE_SET_VERSION,
    PAYMENT_LABEL_COLUMNS,
    SubjectType,
    categorical_feature_names,
    fact_columns,
    feature_names,
    payment_facts_from_row,
    read_feature_table,
    read_feature_table_manifest,
)
from ti.features import build_feature_table

from .conftest import DATASET, FEATURES


@pytest.fixture(scope="module")
def payment_table(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pd.DataFrame]:
    out = tmp_path_factory.mktemp("ft")
    m = build_feature_table(DATASET, SubjectType.PAYMENT, out)
    _, df = read_feature_table(out / m.feature_table_id, FEATURE_SET_VERSION)
    return out / m.feature_table_id, df.set_index("payment_id", drop=False)


def test_schema_matches_fixture_and_contract(payment_table: tuple[Path, pd.DataFrame]) -> None:
    path, df = payment_table
    m = read_feature_table_manifest(path)
    ref = read_feature_table_manifest(FEATURES / "ft_0001")
    assert m.columns == ref.columns
    assert m.fact_columns == fact_columns()
    assert m.feature_columns == feature_names(SubjectType.PAYMENT)
    assert m.categorical_features == categorical_feature_names(SubjectType.PAYMENT)
    assert m.label_columns == list(PAYMENT_LABEL_COLUMNS)
    assert m.subject == SubjectType.PAYMENT
    assert m.feature_set_version == FEATURE_SET_VERSION
    assert m.dataset_id == "ds_0001"
    assert m.rows == 37 == len(df)
    assert m.point_in_time_violations == 0
    assert m.labels_cutoff == ref.labels_cutoff
    assert m.as_of_from == ref.as_of_from and m.as_of_to == ref.as_of_to
    assert str(df["as_of"].dtype) == "datetime64[us, UTC]"
    for name in feature_names(SubjectType.PAYMENT):
        if name in categorical_feature_names(SubjectType.PAYMENT):
            assert df[name].map(lambda v: pd.isna(v) or isinstance(v, str)).all(), name
        else:
            assert df[name].dtype == "float64", name


def test_as_of_is_requested_at_and_facts_parse(payment_table: tuple[Path, pd.DataFrame]) -> None:
    _, df = payment_table
    pays = pd.read_parquet(DATASET / "payments.parquet").set_index("payment_id")
    assert (df["as_of"] == pays.loc[df.index, "requested_at"]).all()
    for _, row in df.iterrows():
        payment_facts_from_row(row)  # validated by the contract


def test_labels_effective_at_cutoff(payment_table: tuple[Path, pd.DataFrame]) -> None:
    _, df = payment_table
    assert df.loc["pmt_0022", "label"] == "FRAUD"
    assert df.loc["pmt_0022", "scam_type"] == "INVESTMENT"
    assert df.loc["pmt_0001", "label"] == "HONEST"
    assert pd.isna(df.loc["pmt_0001", "scam_type"])
    assert df.loc["pmt_0035", "label"] == "PROBABLE_FRAUD"
    assert pd.isna(df.loc["pmt_0030", "label"])  # not matured
    assert pd.isna(df.loc["pmt_0030", "label_known_at"])


def test_missing_fields_are_nan_and_mule_scores_empty(payment_table: tuple[Path, pd.DataFrame]) -> None:
    _, df = payment_table
    for col in ("remittance_name_mismatch", "session_duration_s", "payee_mule_score", "sender_mule_score"):
        assert df[col].isna().all(), col
    assert df["fact_payee_mule_score"].isna().all()
    # Unknown != no: on_active_call null in the session -> NaN, true -> 1.
    assert math.isnan(df.loc["pmt_0001", "on_active_call"])
    assert df.loc["pmt_0022", "on_active_call"] == 1.0


def test_history_features_of_personas(payment_table: tuple[Path, pd.DataFrame]) -> None:
    _, df = payment_table
    # Andreas pays a regular supplier: 3 payments in 60 days in transactions.
    a = df.loc["pmt_0030"]
    assert a["payee_is_new"] == 0.0
    assert a["payee_prior_payments_60d"] == 3.0
    assert a["fact_payee_established"]
    assert a["supplier_share"] == 1.0
    assert a["n_payees_180d"] == 3.0
    assert a["payee_boc_senders_30d"] == 1.0
    # Two days later Andreas sees the same history plus two of his own orders (pmt_0030, pmt_0031).
    assert df.loc["pmt_0032", "n_payments_180d"] == df.loc["pmt_0030", "n_payments_180d"] + 2
    # A fraudulent payment to a new foreign IBAN.
    f = df.loc["pmt_0022"]
    assert f["payee_is_new"] == 1.0
    assert f["payee_country"] == "LT" and f["payee_country_differs"] == 1.0
    assert f["first_foreign_180d"] == 1.0
    assert f["remittance_keywords"] == "INVESTMENT"
    assert f["remittance_empty"] == 0.0
    assert f["vop_overridden"] == 1.0
    assert f["count_to_new_payees_24h"] == 1.0 and f["amount_to_new_payees_24h"] == 9500.0
    assert df.loc["pmt_0024", "remittance_keywords"] == "SAFE_ACCOUNT"
    assert df.loc["pmt_0035", "remittance_keywords"] == "TAX"
    # A payment to an own account.
    own = df.loc["pmt_0036"]
    assert own["fact_is_own_account"] and own["fact_payee_is_internal"]
    assert own["fact_payee_account_id"] == "acc_r05_sav"


def test_customer_and_amount_features(payment_table: tuple[Path, pd.DataFrame]) -> None:
    _, df = payment_table
    m = df.loc["pmt_0033"]  # Maria, pharmacy
    assert m["age"] == 78.0
    assert m["income_band"] == 1.0  # 1000-2500
    assert m["amount_vs_income"] == pytest.approx(52.0 / 2500.0)
    assert m["amount_eur_log"] == pytest.approx(math.log1p(52.0))
    assert m["has_trusted_contact"] == 1.0 and m["fact_has_trusted_contact"]
    assert m["is_round_amount"] == 0.0
    assert m["device_platform"] == "ANDROID" and m["call_detection_available"] == 1.0
    assert m["minutes_since_login"] == pytest.approx(19.0)
    assert m["channel_unusual"] == 1.0  # primary_channel = BRANCH
    assert df.loc["pmt_0030", "is_round_amount"] == 1.0
    assert df.loc["pmt_0030", "device_platform"] == "IOS"
    assert df.loc["pmt_0030", "call_detection_available"] == 0.0


def test_without_labels_and_as_of(tmp_path: Path) -> None:
    cut = datetime(2026, 10, 15, tzinfo=timezone.utc)
    m = build_feature_table(DATASET, SubjectType.PAYMENT, tmp_path, as_of=cut, with_labels=False)
    _, df = read_feature_table(tmp_path / m.feature_table_id)
    assert m.label_columns == [] and m.labels_cutoff is None
    assert "label" not in df.columns
    assert (df["as_of"] <= pd.Timestamp(cut)).all() and len(df) < 37
    m2 = build_feature_table(DATASET, SubjectType.PAYMENT, tmp_path, as_of=cut, with_labels=False)
    assert m2.feature_table_id != m.feature_table_id  # the next ft_NNNN
