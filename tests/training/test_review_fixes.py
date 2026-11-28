"""Регрессии по ревью training (находки №1, №2): признак без сигнала не должен «разделять» классы."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ti import training
from ti.contracts import (
    FeatureKind,
    FEATURES_BY_SUBJECT,
    SubjectType,
    TrainingParams,
    read_feature_table,
    read_training_report,
    write_feature_table,
)

FT_ACCOUNTS = Path(__file__).resolve().parents[1] / "fixtures" / "data" / "features" / "ft_0002"
FAST = TrainingParams(iterations=60, depth=4, learning_rate=0.2, oof_folds=3)
START = pd.Timestamp("2026-09-01", tz="UTC")


def _no_signal_table(
    out: Path, *, n_accounts: int = 40, days: int = 40, label_day: int = 39, seed: int = 0,
    table_id: str = "ft_0200",
) -> Path:
    """Сценарий ревью: n счетов × days ежедневных снимков; единственный признак — age, постоянный
    у счёта и не связанный с меткой; метки (половина MULE) известны на label_day-й день."""
    rng = np.random.default_rng(seed)
    manifest, base = read_feature_table(FT_ACCOUNTS)
    rows = []
    ages = rng.uniform(18, 80, n_accounts)
    labels = np.array(["MULE"] * (n_accounts // 2) + ["NOT_MULE"] * (n_accounts - n_accounts // 2), dtype=object)
    rng.shuffle(labels)
    for d in range(days):
        for i in range(n_accounts):
            rows.append({"account_id": f"acc_{i:03d}", "customer_id": f"c_{i:03d}", "as_of": START + pd.Timedelta(days=d),
                         "age": ages[i], "label": labels[i]})
    df = pd.DataFrame(rows)
    for spec in FEATURES_BY_SUBJECT[SubjectType.ACCOUNT]:
        if spec.name == "age":
            continue
        df[spec.name] = None if spec.kind == FeatureKind.CATEGORY else np.nan
    for c in manifest.extra_columns:  # служебные колонки таблицы счетов (reported_fraud_count)
        df[c] = 0.0
    df["as_of"] = df["as_of"].astype("datetime64[us, UTC]")
    known = (START + pd.Timedelta(days=label_day, hours=1))
    df["label_derived"] = False
    df["label_event_time"] = pd.Series([START] * len(df)).astype("datetime64[us, UTC]")
    df["label_known_at"] = pd.Series([known] * len(df)).astype("datetime64[us, UTC]")
    m = manifest.model_copy(update={
        "feature_table_id": table_id, "rows": len(df),
        "as_of_from": df["as_of"].min().to_pydatetime(), "as_of_to": df["as_of"].max().to_pydatetime(),
        "labels_cutoff": (START + pd.Timedelta(days=days + 1)).to_pydatetime(),
    })
    write_feature_table(out / table_id, df[m.columns], m)
    return out / table_id


def _class_gap(df: pd.DataFrame) -> float:
    s = df.dropna(subset=["mule_score"])
    if s.empty:
        return 0.0
    means = s.groupby("label")["mule_score"].mean()
    return float(means.get("MULE", np.nan) - means.get("NOT_MULE", np.nan)) if len(means) == 2 else 0.0


@pytest.mark.parametrize("label_day", [39, 0])
def test_oof_no_signal_does_not_separate(tmp_path: Path, label_day: int) -> None:
    """Было: MULE mean 0.944, NOT_MULE 0.080 — модель запоминала счёт и его будущую метку.

    label_day=39: на момент частей меток нет → оценок нет. label_day=0: метки известны, но счета
    части есть в истории → в обучение не входят, запоминать нечего.
    """
    table = _no_signal_table(tmp_path / "ft", label_day=label_day)
    m = training.mule_oof_scores(table, tmp_path / "oof", params=FAST)
    _, df = read_feature_table(tmp_path / "oof" / m.feature_table_id)
    assert abs(_class_gap(df)) < 0.2
    if label_day == 39:
        assert df["mule_score"].isna().all()


def test_oof_uses_labels_known_before_part(tmp_path: Path) -> None:
    """Счета разные во времени, метка известна сразу, есть настоящий сигнал → оценки есть и разделяют."""
    rng = np.random.default_rng(3)
    manifest, _ = read_feature_table(FT_ACCOUNTS)
    n = 1200
    t = START + pd.to_timedelta(np.sort(rng.uniform(0, 120 * 86400, n)), unit="s")
    y = rng.random(n) < 0.3
    df = pd.DataFrame({"account_id": [f"acc_{i:05d}" for i in range(n)], "customer_id": "c", "as_of": t})
    for spec in FEATURES_BY_SUBJECT[SubjectType.ACCOUNT]:
        df[spec.name] = None if spec.kind == FeatureKind.CATEGORY else np.nan
    for c in manifest.extra_columns:
        df[c] = 0.0
    df["passthrough_ratio_24h"] = np.where(y, 0.9, 0.1) + rng.normal(0, 0.15, n)
    df["as_of"] = df["as_of"].astype("datetime64[us, UTC]")
    df["label"] = np.where(y, "MULE", "NOT_MULE").astype(object)
    df["label_derived"] = False
    df["label_event_time"] = df["as_of"]
    df["label_known_at"] = df["as_of"]
    m = manifest.model_copy(update={"feature_table_id": "ft_0300", "rows": n,
                                    "labels_cutoff": (t.max().floor("s") + pd.Timedelta(days=30)).to_pydatetime()})
    write_feature_table(tmp_path / "ft" / "ft_0300", df[m.columns], m)
    out = training.mule_oof_scores(tmp_path / "ft" / "ft_0300", tmp_path / "oof", params=FAST)
    _, s = read_feature_table(tmp_path / "oof" / out.feature_table_id)
    later = s[s["as_of"] > s["as_of"].quantile(0.3)]
    assert later["mule_score"].notna().all()
    assert _class_gap(s) > 0.4


def test_train_mule_test_accounts_unseen_and_no_fake_quality(tmp_path: Path) -> None:
    """Было: train/valid/test PR-AUC 1.0, 40 из 40 счетов test есть в train."""
    table = _no_signal_table(tmp_path / "ft", n_accounts=120, label_day=39, seed=7)
    training.train_mule(table, tmp_path / "mule-0001", version="mule-0001", params=FAST)
    rep = read_training_report(tmp_path / "mule-0001")
    test = rep.metrics["test"]
    assert test.pr_auc is not None and test.pr_auc < 0.9
    assert test.log_loss is not None and test.log_loss > 0.3
    assert sum(s.rows for s in rep.splits.values()) == 120 * 40

    from ti.training._data import group_time_split

    _, df = read_feature_table(table)
    df = df.sort_values(["as_of", "account_id"], kind="mergesort").reset_index(drop=True)
    split = group_time_split(df, list(FAST.split_fractions), target=(df["label"] == "MULE").astype(int))
    acc = {k: set(df["account_id"].iloc[v]) for k, v in split.parts.items()}
    assert not (acc["train"] & acc["test"]) and not (acc["train"] & acc["valid"]) and not (acc["valid"] & acc["test"])


def test_group_split_orders_by_label_time() -> None:
    """test — счета, чья метка стала известна позже всех; строки одного счёта не делятся."""
    from ti.training._data import group_time_split

    rows = []
    for i in range(10):
        for d in range(3):
            rows.append({"account_id": f"a{i}", "as_of": START + pd.Timedelta(days=d),
                         "label_known_at": START + pd.Timedelta(days=10 - i)})  # a9 — раньше всех
    df = pd.DataFrame(rows).sort_values(["as_of", "account_id"]).reset_index(drop=True)
    y = pd.Series([i % 2 for i in range(len(df))], index=df.index)
    y[:] = [int(a[1:]) % 2 for a in df["account_id"]]
    split = group_time_split(df, [0.6, 0.2, 0.2], target=y)
    acc = {k: set(df["account_id"].iloc[v]) for k, v in split.parts.items()}
    assert acc["test"] == {"a0", "a1"} and acc["valid"] == {"a2", "a3"}
    assert sum(len(v) for v in split.parts.values()) == len(df)
    for v in split.parts.values():
        assert (np.diff(v) > 0).all()  # порядок по времени внутри части сохранён
