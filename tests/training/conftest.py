"""Synthetic feature tables for training tests (shaped like the samples ft_0002 / ft_0004)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ti.contracts import (
    FEATURES_BY_SUBJECT,
    FeatureKind,
    ScamType,
    SubjectType,
    read_feature_table,
    write_feature_table,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "data"
FT_ACCOUNTS = FIXTURES / "features" / "ft_0002"
FT_PAYMENTS = FIXTURES / "features" / "ft_0004"
CHAMPIONS = FIXTURES / "models"

SIGNAL = {
    SubjectType.PAYMENT: ["amount_x_p95", "payee_is_new", "on_active_call", "savings_moved_7d"],
    SubjectType.ACCOUNT: ["passthrough_ratio_24h", "new_senders_48h", "account_age_days"],
}


def make_table(
    out_dir: Path,
    subject: SubjectType,
    n: int,
    *,
    seed: int = 0,
    days: int = 180,
    labeled_share: float = 1.0,
    young_days: int = 0,
    table_id: str = "ft_0100",
) -> Path:
    """A table of n rows: random features + signal, labels from a logistic model.

    young_days > 0 - the period's last young_days days are younger than the maturity window (labels_cutoff = period end).
    """
    rng = np.random.default_rng(seed)
    src = FT_PAYMENTS if subject == SubjectType.PAYMENT else FT_ACCOUNTS
    manifest, base = read_feature_table(src)
    df = base.iloc[rng.integers(0, len(base), n)].reset_index(drop=True).copy()
    start = pd.Timestamp("2026-01-01", tz="UTC")
    df["as_of"] = (start + pd.to_timedelta(np.sort(rng.uniform(0, days * 86400, n)), unit="s")).astype(
        "datetime64[us, UTC]"
    )
    key = "payment_id" if subject == SubjectType.PAYMENT else "account_id"
    df[key] = [f"{key[:3]}_{i:07d}" for i in range(n)]

    logit = np.full(n, -2.5)
    for spec in FEATURES_BY_SUBJECT[subject]:
        if spec.kind == FeatureKind.CATEGORY:
            vals = np.array(["A", "B", "C", None], dtype=object)
            df[spec.name] = pd.Series(vals[rng.integers(0, 4, n)], dtype=object)
        elif spec.kind == FeatureKind.BOOL:
            v = rng.integers(0, 2, n).astype(float)
            v[rng.random(n) < 0.1] = np.nan
            df[spec.name] = v
        else:
            v = rng.normal(0, 1, n)
            v[rng.random(n) < 0.1] = np.nan
            df[spec.name] = v
        if spec.name in SIGNAL[subject]:
            logit += 1.5 * np.nan_to_num(df[spec.name].to_numpy(dtype=float))
    y = rng.random(n) < 1 / (1 + np.exp(-logit))

    cutoff = df["as_of"].max().to_pydatetime() + timedelta(days=30 - young_days)
    labeled = rng.random(n) < labeled_share
    if subject == SubjectType.PAYMENT:
        df["label"] = pd.Series(np.where(y, "FRAUD", "HONEST"), dtype=object).where(labeled, None)
        scam = np.array([s.value for s in ScamType], dtype=object)
        # the scheme type depends on the remittance_keywords category
        cls = np.where(df["remittance_keywords"].to_numpy() == "A", 0,
                       np.where(df["remittance_keywords"].to_numpy() == "B", 1, rng.integers(2, 5, n)))
        df["scam_type"] = pd.Series(scam[cls], dtype=object).where(df["label"] == "FRAUD", None)
        df["label_known_at"] = df["as_of"].where(labeled)
    else:
        df["label"] = pd.Series(np.where(y, "MULE", "NOT_MULE"), dtype=object).where(labeled, None)
        df["label_derived"] = False
        df["label_event_time"] = df["as_of"].where(labeled)
        df["label_known_at"] = df["as_of"].where(labeled)

    m = manifest.model_copy(
        update={
            "feature_table_id": table_id,
            "rows": n,
            "as_of_from": df["as_of"].min().to_pydatetime(),
            "as_of_to": df["as_of"].max().to_pydatetime(),
            "labels_cutoff": cutoff,
        }
    )
    target = out_dir / table_id
    write_feature_table(target, df[m.columns], m)
    return target


@pytest.fixture()
def payment_table(tmp_path: Path) -> Path:
    return make_table(tmp_path / "features", SubjectType.PAYMENT, 4000, seed=1)


@pytest.fixture()
def account_table(tmp_path: Path) -> Path:
    return make_table(tmp_path / "features", SubjectType.ACCOUNT, 3000, seed=2, labeled_share=0.7)


@pytest.fixture()
def table_factory():
    return make_table
