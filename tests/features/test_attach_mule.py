"""attach_mule_scores: the maximum mule_score of an account over the 24 h before the payment."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from ti.contracts import (
    ACCOUNT_KEY_COLUMNS,
    FEATURE_SET_VERSION,
    MULE_SCORE_COLUMN,
    ContractMismatch,
    FeatureTableManifest,
    SubjectType,
    categorical_feature_names,
    feature_names,
    read_feature_table,
    write_feature_table,
)
from ti.features import attach_mule_scores, build_feature_table

from .conftest import DATASET, FEATURES


def _scored_table(root: Path, rows: list[tuple[str, str, float]]) -> Path:
    """A minimal scored accounts table: (account_id, as_of, mule_score)."""
    cols = feature_names(SubjectType.ACCOUNT)
    data = pd.DataFrame(
        {
            "account_id": [r[0] for r in rows],
            "customer_id": ["c"] * len(rows),
            "as_of": pd.to_datetime([r[1] for r in rows], utc=True).astype("datetime64[us, UTC]"),
        }
    )
    for c in cols:
        data[c] = None if c in categorical_feature_names(SubjectType.ACCOUNT) else math.nan
    data[MULE_SCORE_COLUMN] = [r[2] for r in rows]
    m = FeatureTableManifest(
        feature_table_id="ft_0900",
        subject=SubjectType.ACCOUNT,
        feature_set_version=FEATURE_SET_VERSION,
        dataset_id="ds_0001",
        created_at=datetime.now(timezone.utc),
        key_columns=list(ACCOUNT_KEY_COLUMNS),
        feature_columns=cols,
        categorical_features=categorical_feature_names(SubjectType.ACCOUNT),
        extra_columns=[MULE_SCORE_COLUMN],
        rows=len(data),
    )
    write_feature_table(root / m.feature_table_id, data, m)
    return root / m.feature_table_id


def test_max_within_24h_and_nan_outside(tmp_path: Path) -> None:
    # pmt_0036 (2026-11-18 10:00): recipient acc_r05_sav, sender acc_r05.
    scored = _scored_table(
        tmp_path / "scored",
        [
            ("acc_r05_sav", "2026-11-17 12:00", 0.30),
            ("acc_r05_sav", "2026-11-18 00:00", 0.70),
            ("acc_r05_sav", "2026-11-18 11:00", 0.99),  # after the payment - not visible
            ("acc_r05_sav", "2026-11-17 09:00", 0.95),  # earlier than 24 h - not included
            ("acc_r05", "2026-11-18 00:00", 0.12),
        ],
    )
    pt = build_feature_table(DATASET, SubjectType.PAYMENT, tmp_path / "ft")
    m = attach_mule_scores(tmp_path / "ft" / pt.feature_table_id, scored, tmp_path / "ft")
    assert m.derived_from == pt.feature_table_id and m.mule_scores_from == "ft_0900"
    assert m.feature_table_id != pt.feature_table_id
    _, df = read_feature_table(tmp_path / "ft" / m.feature_table_id, FEATURE_SET_VERSION)
    df = df.set_index("payment_id")
    assert df.loc["pmt_0036", "payee_mule_score"] == pytest.approx(0.70)
    assert df.loc["pmt_0036", "fact_payee_mule_score"] == pytest.approx(0.70)
    assert df.loc["pmt_0036", "sender_mule_score"] == pytest.approx(0.12)
    others = df.drop(index="pmt_0036")
    assert others["payee_mule_score"].isna().all()
    assert others["sender_mule_score"].isna().all()
    # The other columns are untouched.
    _, src = read_feature_table(tmp_path / "ft" / pt.feature_table_id)
    src = src.set_index("payment_id")
    pd.testing.assert_series_equal(df["amount_x_p95"], src["amount_x_p95"])


def test_attach_on_fixture_tables(tmp_path: Path) -> None:
    m = attach_mule_scores(FEATURES / "ft_0001", FEATURES / "ft_0003", tmp_path)
    _, df = read_feature_table(tmp_path / m.feature_table_id)
    assert m.columns == list(df.columns) and m.rows == 37
    assert m.mule_scores_from == "ft_0003"


def test_wrong_tables_rejected(tmp_path: Path) -> None:
    with pytest.raises(ContractMismatch):
        attach_mule_scores(FEATURES / "ft_0001", FEATURES / "ft_0002", tmp_path)  # no mule_score
    with pytest.raises(ContractMismatch):
        attach_mule_scores(FEATURES / "ft_0003", FEATURES / "ft_0003", tmp_path)  # not payments
