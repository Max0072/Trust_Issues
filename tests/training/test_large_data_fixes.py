"""Fixes from runs on large data: time-aware target for model 3, split by account,
raw probability of model 2 (no post-processing), metrics on a foreign table."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier

from ti import training
from ti.contracts import (
    FEATURES_BY_SUBJECT,
    FeatureKind,
    ModelName,
    SubjectType,
    TrainingParams,
    model_file_path,
    read_feature_table,
    read_training_report,
    write_feature_table,
)
from ti.training import _oof
from ti.training._data import group_overlap, group_time_split, select_rows, time_order

FT_ACCOUNTS = Path(__file__).resolve().parents[1] / "fixtures" / "data" / "features" / "ft_0002"
FAST = TrainingParams(iterations=60, depth=4, learning_rate=0.2, oof_folds=3)
START = pd.Timestamp("2026-06-01", tz="UTC")


def _accounts_table(
    out: Path, *, n_accounts: int = 120, days: int = 30, event_day: int | None = 15, no_event_mules: int = 0,
    span: int | None = None, seed: int = 0, table_id: str = "ft_0500",
) -> Path:
    """Daily account snapshots; a third of the accounts are MULE, with activity starting on day event_day
    of the account's life (the first no_event_mules mules have an empty label_event_time). span is how many
    days an account lives (the whole period by default; shorter means accounts replace each other over
    time). Signal: passthrough_ratio_24h is high only for a mule after its activity starts."""
    span = span or days
    rng = np.random.default_rng(seed)
    manifest, _ = read_feature_table(FT_ACCOUNTS)
    is_mule = np.zeros(n_accounts, dtype=bool)
    is_mule[: n_accounts // 3] = True
    rng.shuffle(is_mule)
    mule_ids = np.flatnonzero(is_mule)
    rows = []
    for i in range(n_accounts):
        offset = (i * (days - span)) // n_accounts
        for d in range(offset, offset + span):
            active = is_mule[i] and (event_day is None or d >= offset + event_day)
            rows.append({
                "account_id": f"acc_{i:04d}", "customer_id": f"c_{i:04d}", "as_of": START + pd.Timedelta(days=d),
                "passthrough_ratio_24h": (0.9 if active else 0.1) + rng.normal(0, 0.1),
                "label": "MULE" if is_mule[i] else "NOT_MULE",
                "label_event_time": (START + pd.Timedelta(days=offset + event_day))
                if (is_mule[i] and event_day is not None)
                else pd.NaT,
                "label_known_at": START + pd.Timedelta(days=days + 1),
            })
    df = pd.DataFrame(rows).sort_values(["as_of", "account_id"], kind="mergesort").reset_index(drop=True)
    for i in mule_ids[:no_event_mules]:
        df.loc[df["account_id"] == f"acc_{i:04d}", "label_event_time"] = pd.NaT
    for spec in FEATURES_BY_SUBJECT[SubjectType.ACCOUNT]:
        if spec.name in df.columns:
            continue
        df[spec.name] = None if spec.kind == FeatureKind.CATEGORY else np.nan
    for c in manifest.extra_columns:  # service columns of the account table (reported_fraud_count)
        df[c] = 0.0
    for c in ("as_of", "label_event_time", "label_known_at"):
        df[c] = pd.to_datetime(df[c], utc=True).astype("datetime64[us, UTC]")
    df["label_derived"] = False
    df["label"] = df["label"].astype(object)
    m = manifest.model_copy(update={
        "feature_table_id": table_id, "rows": len(df),
        "as_of_from": df["as_of"].min().to_pydatetime(), "as_of_to": df["as_of"].max().to_pydatetime(),
        "labels_cutoff": (START + pd.Timedelta(days=days + 5)).to_pydatetime(),
    })
    write_feature_table(out / table_id, df[m.columns], m)
    return out / table_id


# ---------------------------------------------------------------------------
# 1. Time-aware target for model 3
# ---------------------------------------------------------------------------


def test_mule_target_respects_label_event_time(tmp_path: Path) -> None:
    table = _accounts_table(tmp_path / "ft", n_accounts=30, days=10, event_day=4, no_event_mules=2)
    manifest, df = read_feature_table(table)
    rows, target, notes = select_rows(df, manifest, ModelName.MULE, FAST)
    as_of = pd.to_datetime(rows["as_of"], utc=True)
    event = pd.to_datetime(rows["label_event_time"], utc=True)
    mule = rows["label"] == "MULE"
    # no early snapshots of a mule with a known activity start remain; all remaining mule snapshots are target 1
    assert not (mule & event.notna() & (as_of < event)).any()
    assert (target[mule] == 1).all() and (target[~mule] == 0).all()
    n_mules = df.loc[df["label"] == "MULE", "account_id"].nunique()
    excluded = (df["label"] == "MULE") & df["label_event_time"].notna() & (df["as_of"] < df["label_event_time"])
    assert len(rows) == len(df) - int(excluded.sum())
    assert int(excluded.sum()) == (n_mules - 2) * 4
    # mules without label_event_time keep the old behaviour (all snapshots = 1) and get a note
    assert any("2 mule accounts have no label_event_time" in n for n in notes)
    assert any("before label_event_time" in n for n in notes)


def test_train_mule_uses_event_time(tmp_path: Path) -> None:
    table = _accounts_table(tmp_path / "ft", event_day=15)
    training.train_mule(table, tmp_path / "mule-0001", version="mule-0001", params=FAST)
    rep = read_training_report(tmp_path / "mule-0001")
    _, df = read_feature_table(table)
    early = int(((df["label"] == "MULE") & (df["as_of"] < df["label_event_time"])).sum())
    assert early > 0
    assert sum(s.rows for s in rep.splits.values()) == len(df) - early
    assert any("before label_event_time" in n for n in rep.notes)


def test_oof_history_excludes_early_mule_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # accounts live 10 days each and replace each other: folds have history from other accounts
    table = _accounts_table(tmp_path / "ft", n_accounts=200, event_day=4, days=60, span=10)
    seen: list[pd.DataFrame] = []
    real = _oof._fold_score

    def spy(hist_x, hist_y, hist_rows, score_x, categorical, params):  # type: ignore[no-untyped-def]
        seen.append(hist_rows.assign(_y=hist_y.to_numpy()))
        return real(hist_x, hist_y, hist_rows, score_x, categorical, params)

    monkeypatch.setattr(_oof, "_fold_score", spy)
    # labels are known immediately, otherwise the folds' history is empty
    manifest, df = read_feature_table(table)
    df["label_known_at"] = df["as_of"]
    write_feature_table(table, df, manifest)
    training.mule_oof_scores(table, tmp_path / "oof", params=FAST)
    assert seen
    for h in seen:
        mule = h["label"] == "MULE"
        assert not (mule & (h["as_of"] < h["label_event_time"])).any()
        assert (h.loc[mule, "_y"] == 1).all()


# ---------------------------------------------------------------------------
# 2. Split by account
# ---------------------------------------------------------------------------


def test_group_overlap_counts() -> None:
    rows = pd.DataFrame({"account_id": ["a", "a", "b", "c", "c", None]})
    parts = {"train": np.array([0, 2]), "valid": np.array([1, 3]), "test": np.array([4, 5])}
    assert group_overlap(rows, parts, "account_id") == 2  # a: train+valid, c: valid+test
    assert group_overlap(rows, parts, "missing") == 0


def test_mule_split_has_no_shared_accounts(tmp_path: Path) -> None:
    table = _accounts_table(tmp_path / "ft", event_day=15, seed=3)
    training.train_mule(table, tmp_path / "mule-0001", version="mule-0001", params=FAST)
    rep = read_training_report(tmp_path / "mule-0001")
    chk = [c for c in rep.checks if c.check_id == "group_overlap"]
    assert len(chk) == 1 and chk[0].passed and chk[0].blocking and chk[0].value == 0.0

    manifest, df = read_feature_table(table)
    rows, target, _ = select_rows(df, manifest, ModelName.MULE, FAST)
    rows = time_order(rows, manifest.key_columns)
    split = group_time_split(rows, list(FAST.split_fractions), target=target.loc[rows.index])
    acc = {k: set(rows["account_id"].iloc[v]) for k, v in split.parts.items()}
    assert not (acc["train"] & acc["valid"]) and not (acc["train"] & acc["test"]) and not (acc["valid"] & acc["test"])
    assert group_overlap(rows, split.parts, "account_id") == 0


def test_fraud_report_notes_customer_overlap(tmp_path: Path, payment_table: Path) -> None:
    training.train_fraud(payment_table, tmp_path / "fraud-0001", version="fraud-0001", params=FAST)
    rep = read_training_report(tmp_path / "fraud-0001")
    assert any("time-based split, not by customer" in n for n in rep.notes)
    assert not [c for c in rep.checks if c.check_id == "group_overlap"]


# ---------------------------------------------------------------------------
# 3. Model 2: raw softmax probabilities, a note instead of a check
# ---------------------------------------------------------------------------


def test_scam_type_raw_softmax_and_reliability_note(tmp_path: Path, payment_table: Path) -> None:
    pkg = tmp_path / "scam_type-0001"
    m = training.train_scam_type(payment_table, pkg, version="scam_type-0001", params=FAST)
    rep = read_training_report(pkg)
    assert {c.check_id for c in rep.checks} == {"future_feature", "dominant_feature"}
    assert rep.reliability_curve and rep.reliability_error is not None
    assert sorted(f.name for f in pkg.iterdir()) == ["manifest.json", "model.cbm", "report.json"]
    model = CatBoostClassifier()
    model.load_model(str(model_file_path(pkg)))
    assert [str(c) for c in model.classes_] == m.classes


# ---------------------------------------------------------------------------
# 4. Metrics on a foreign table (ti models score)
# ---------------------------------------------------------------------------


def test_evaluate_scores_on_foreign_table(tmp_path: Path) -> None:
    table = _accounts_table(tmp_path / "ft", event_day=10, n_accounts=40, days=20)
    _, df = read_feature_table(table)
    good = pd.DataFrame({"probability": np.where(df["passthrough_ratio_24h"] > 0.5, 0.9, 0.1)})
    metrics, n, notes = training.evaluate_scores(table, ModelName.MULE, good)
    early = int(((df["label"] == "MULE") & (df["as_of"] < df["label_event_time"])).sum())
    assert n == len(df) - early and metrics is not None
    assert metrics.pr_auc is not None and metrics.pr_auc > 0.9
    assert any("before label_event_time" in x for x in notes)

    with pytest.raises(Exception):
        training.evaluate_scores(table, ModelName.FRAUD, good)  # account table, payment model
    with pytest.raises(ValueError):
        training.evaluate_scores(table, ModelName.MULE, good.iloc[:5])

    manifest, df2 = read_feature_table(table)
    df2["label"] = None
    write_feature_table(table, df2, manifest)
    metrics, n, notes = training.evaluate_scores(table, ModelName.MULE, good)
    assert metrics is None and n == 0 and notes


def test_scam_type_absent_classes_get_zero_and_no_catboost_noise(
        tmp_path: Path, payment_table: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """The sample does not contain every scheme: CatBoost wrote "Found only N unique classes ... Probably
    something is wrong with data" to stderr. This is expected; absent classes get probability 0, top_class
    is one of the present ones."""
    from ti.contracts import ScamType
    from ti.models import load_model

    pkg = tmp_path / "scam_type-0001"
    training.train_scam_type(payment_table, pkg, version="scam_type-0001", params=FAST)
    assert "Found only" not in capfd.readouterr().err
    rep = read_training_report(pkg)
    scheme_names = {c.value for c in ScamType}
    absent = next(found for n in rep.notes
                  if (found := [w for w in re.findall(r"[A-Z][A-Z_]+", n) if w in scheme_names]))
    assert absent and all(a in {c.value for c in ScamType} for a in absent)
    runner = load_model(pkg)
    table = pd.read_parquet(next(payment_table.glob("*.parquet")))
    out = runner.predict_frame(table.head(200))
    assert (out[[f"proba_{c}" for c in absent]].to_numpy() == 0).all()
    assert not set(out["top_class"]) & set(absent)


@pytest.mark.parametrize("full", [False, True])
def test_scam_type_single_prediction_explains_with_absent_classes(
        tmp_path: Path, payment_table: Path, full: bool) -> None:
    """Explaining a single payment (SHAP) does not crash when train lacked some schemes: CatBoost SHAP exists
    only for the learned classes, while probabilities exist for all declared ones."""
    from ti.models import load_model

    pkg = tmp_path / "scam_type-0001"
    training.train_scam_type(payment_table, pkg, version="scam_type-0001", **({} if full else {"params": FAST}))
    runner = load_model(pkg)
    table = pd.read_parquet(next(payment_table.glob("*.parquet")))
    for row in table.head(20).to_dict("records"):
        pred = runner.predict(row)
        assert pred.top_class in runner.classes
        assert pred.class_probabilities[pred.top_class] == pytest.approx(pred.probability)
