from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from pydantic import ValidationError

from ti import training
from ti.contracts import (
    FEATURE_SET_VERSION,
    MODEL_FILE,
    MANIFEST_FILE,
    REPORT_FILE,
    ContractMismatch,
    ModelName,
    ModelTask,
    ScamType,
    SubjectType,
    TrainingParams,
    model_file_path,
    read_feature_table,
    read_model_manifest,
    read_training_report,
    write_feature_table,
)
from ti.training._data import split_by_time

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "data"
FT_ACCOUNTS = FIXTURES / "features" / "ft_0002"
FT_PAYMENTS = FIXTURES / "features" / "ft_0004"
CHAMPIONS = FIXTURES / "models"

FAST = TrainingParams(iterations=60, depth=4, learning_rate=0.2)


def _edit_manifest(src: Path, dst: Path, **update: object) -> Path:
    shutil.copytree(src, dst)
    raw = json.loads((dst / "manifest.json").read_text())
    raw.update(update)
    (dst / "manifest.json").write_text(json.dumps(raw))
    return dst


def _check(report, check_id):
    return [c for c in report.checks if c.check_id == check_id]


# ---------------------------------------------------------------------------
# Fixtures tests/fixtures
# ---------------------------------------------------------------------------


def test_train_mule_on_fixture(tmp_path: Path) -> None:
    pkg = tmp_path / "mule-0002"
    m = training.train_mule(FT_ACCOUNTS, pkg, version="mule-0002", training_run_id="tr_0009", params=FAST)
    assert m.name == ModelName.MULE and m.task == ModelTask.BINARY and m.classes == ["0", "1"]
    assert m.feature_table_id == "ft_0002" and m.dataset_id == "ds_0001" and m.training_run_id == "tr_0009"
    loaded = read_model_manifest(pkg, FEATURE_SET_VERSION)
    assert loaded == m
    report = read_training_report(pkg)
    assert sum(s.rows for s in report.splits.values()) == 12  # only MULE / NOT_MULE
    assert {s.positives for s in report.splits.values()} <= {0, 1, 2, 3, 4}
    model = CatBoostClassifier()
    model.load_model(str(model_file_path(pkg)))
    assert list(model.feature_names_) == m.features
    # the package holds only the model, manifest and report: the score is the raw CatBoost probability
    assert sorted(f.name for f in pkg.iterdir()) == sorted([MANIFEST_FILE, MODEL_FILE, REPORT_FILE])


def test_train_fraud_on_fixture(tmp_path: Path) -> None:
    pkg = tmp_path / "fraud-0002"
    m = training.train_fraud(FT_PAYMENTS, pkg, version="fraud-0002", params=FAST,
                             champion_package_dir=CHAMPIONS / "fraud-0001")
    report = read_training_report(pkg)
    # 15 HONEST + 5 mature FRAUD: 5 FRAUD younger than the maturity window and 6 unlabelled are excluded
    assert sum(s.rows for s in report.splits.values()) == 20
    assert sum(s.positives for s in report.splits.values()) == 5
    assert any("maturity window" in n for n in report.notes)
    ids = {c.check_id for c in report.checks}
    assert ids == {"future_feature", "dominant_feature", "log_loss_not_worse", "pr_auc_not_worse",
                   "leakage_without_feature"}
    assert report.comparison is not None and "log_loss" in report.comparison
    assert set(m.metrics) <= {"log_loss", "brier", "pr_auc"} and "log_loss" in m.metrics
    # time-based split
    tr, va, te = report.splits["train"], report.splits["valid"], report.splits["test"]
    assert tr.to <= va.from_ and va.to <= te.from_


def test_train_scam_type_on_fixture(tmp_path: Path) -> None:
    pkg = tmp_path / "scam_type-0002"
    m = training.train_scam_type(FT_PAYMENTS, pkg, version="scam_type-0002", params=FAST)
    assert m.task == ModelTask.MULTICLASS
    assert m.classes == [s.value for s in ScamType]
    model = CatBoostClassifier()
    model.load_model(str(model_file_path(pkg)))
    assert [str(c) for c in model.classes_] == m.classes
    report = read_training_report(pkg)
    assert any("no classes in train" in n for n in report.notes)
    assert sum(s.rows for s in report.splits.values()) == 5  # mature FRAUD with scam_type
    absent = [c for c in m.classes if c not in report.splits["train"].class_counts]
    assert absent
    assert any("probability 0" in n for n in report.notes)
    assert sorted(f.name for f in pkg.iterdir()) == sorted([MANIFEST_FILE, MODEL_FILE, REPORT_FILE])


def test_fraud_requires_mule_scores(tmp_path: Path) -> None:
    with pytest.raises(ContractMismatch, match="mule_scores_from"):
        training.train_fraud(FT_PAYMENTS.parent / "ft_0001", tmp_path / "fraud-0002", version="fraud-0002")


def test_point_in_time_violation_stops(tmp_path: Path) -> None:
    bad = _edit_manifest(FT_PAYMENTS, tmp_path / "ft_bad", point_in_time_violations=3)
    with pytest.raises(ContractMismatch, match="from the future"):
        training.train_fraud(bad, tmp_path / "fraud-0002", version="fraud-0002")


def test_feature_set_version_and_subject_checked(tmp_path: Path) -> None:
    bad = _edit_manifest(FT_ACCOUNTS, tmp_path / "ft_fs", feature_set_version="fs-0.9")
    with pytest.raises(ContractMismatch):
        training.train_mule(bad, tmp_path / "mule-0002", version="mule-0002")
    with pytest.raises(ContractMismatch, match="subject"):
        training.train_mule(FT_PAYMENTS, tmp_path / "mule-0003", version="mule-0003")


def test_package_is_immutable_and_version_checked(tmp_path: Path) -> None:
    pkg = tmp_path / "mule-0002"
    training.train_mule(FT_ACCOUNTS, pkg, version="mule-0002", params=FAST)
    with pytest.raises(FileExistsError):
        training.train_mule(FT_ACCOUNTS, pkg, version="mule-0002", params=FAST)
    with pytest.raises(ValueError):
        training.train_mule(FT_ACCOUNTS, tmp_path / "x", version="fraud-0002", params=FAST)


def test_mule_oof_on_fixture(tmp_path: Path) -> None:
    out_root = tmp_path / "features"
    m = training.mule_oof_scores(FT_ACCOUNTS, out_root, params=FAST)
    assert m.feature_table_id == "ft_0001"
    assert m.derived_from == "ft_0002" and m.extra_columns == ["reported_fraud_count", "mule_score"] and m.rows == 52
    _, df = read_feature_table(out_root / m.feature_table_id, FEATURE_SET_VERSION)
    first = df["as_of"] == df["as_of"].min()
    assert df.loc[first, "mule_score"].isna().all()  # first period: NaN
    later = df.loc[~first, "mule_score"]
    # A part without labels known before its start (or only with own accounts) stays NaN.
    assert later.notna().any() and later.dropna().between(0, 1).all()


# ---------------------------------------------------------------------------
# Synthetic data (tmp_path)
# ---------------------------------------------------------------------------


def test_synthetic_fraud_metrics_and_reliability(tmp_path: Path, payment_table: Path) -> None:
    params = TrainingParams(iterations=150, depth=4, learning_rate=0.1)
    m = training.train_fraud(payment_table, tmp_path / "fraud-0001", version="fraud-0001", params=params)
    report = read_training_report(tmp_path / "fraud-0001")
    assert report.splits["train"].rows == 2400 and report.splits["valid"].rows == 800
    test = report.metrics["test"]
    assert test.pr_auc is not None and test.pr_auc > 0.5
    assert 0 < test.brier < 0.25 and test.log_loss < 0.6
    # "predicted vs actual" is reference info in the report, not a check
    assert report.reliability_curve and sum(b.count for b in report.reliability_curve) == 800
    assert report.reliability_error is not None and 0 <= report.reliability_error <= 1
    assert {c.check_id for c in report.checks} == {"future_feature", "dominant_feature", "leakage_without_feature"}
    top = {i.feature for i in report.feature_importance[:4]}
    assert {"amount_x_p95", "payee_is_new"} & top
    assert m.params["best_iteration"] < 150 + 1


def test_scores_are_raw_catboost_probability(tmp_path: Path, payment_table: Path, monkeypatch) -> None:
    """There is no post-processing between CatBoost predict_proba and the metrics/reference: the mean
    of the reference bins' mean_predicted = the mean raw P(1) on test."""
    from ti.training import _core

    seen: dict[int, np.ndarray] = {}
    orig = _core.raw_proba

    def spy(fitted, x, *, multiclass):
        out = orig(fitted, x, multiclass=multiclass)
        seen[len(seen)] = out
        return out

    monkeypatch.setattr(_core, "raw_proba", spy)
    pkg = tmp_path / "fraud-0001"
    training.train_fraud(payment_table, pkg, version="fraud-0001", params=FAST)
    report = read_training_report(pkg)
    raw_test = seen[2]  # SPLITS order: train, valid, test
    assert len(raw_test) == report.splits["test"].rows
    n = sum(b.count for b in report.reliability_curve)
    mean_pred = sum(b.mean_predicted * b.count for b in report.reliability_curve) / n
    assert mean_pred == pytest.approx(float(raw_test.mean()), abs=1e-9)


def test_training_params_fields() -> None:
    """There are no score post-processing parameters; an extra parameter is an error, not silently skipped."""
    assert set(TrainingParams.model_fields) == {
        "iterations", "depth", "learning_rate", "seed", "split_fractions", "maturation_days",
        "include_probable_fraud", "oof_folds", "dominant_feature_share", "holdout_weight_cap",
    }
    with pytest.raises(ValidationError):
        TrainingParams(unknown_param=1)


def test_maturation_window_excludes_young(tmp_path: Path, table_factory) -> None:
    table = table_factory(tmp_path / "features", SubjectType.PAYMENT, 2000, seed=5, young_days=60)
    m = training.train_fraud(table, tmp_path / "fraud-0001", version="fraud-0001", params=FAST)
    manifest, _ = read_feature_table(table)
    report = read_training_report(tmp_path / "fraud-0001")
    mature_until = pd.Timestamp(manifest.labels_cutoff) - pd.Timedelta(days=30)
    assert pd.Timestamp(report.splits["test"].to) <= mature_until
    assert sum(s.rows for s in report.splits.values()) < 2000
    assert pd.Timestamp(m.train_period.to) <= mature_until


def test_label_semantics(tmp_path: Path, table_factory) -> None:
    table = table_factory(tmp_path / "features", SubjectType.PAYMENT, 2000, seed=6)
    manifest, df = read_feature_table(table)
    df.loc[df.index[:100], "label"] = "UNKNOWN"
    df.loc[df.index[100:150], "label"] = "PROBABLE_FRAUD"
    df.loc[df.index[150:170], "label"] = "DISPUTE"
    write_feature_table(table, df, manifest)

    training.train_fraud(table, tmp_path / "fraud-0001", version="fraud-0001", params=FAST)
    rep = read_training_report(tmp_path / "fraud-0001")
    assert sum(s.rows for s in rep.splits.values()) == 2000 - 170

    p = FAST.model_copy(update={"include_probable_fraud": True})
    training.train_fraud(table, tmp_path / "fraud-0002", version="fraud-0002", params=p)
    rep2 = read_training_report(tmp_path / "fraud-0002")
    assert sum(s.rows for s in rep2.splits.values()) == 2000 - 120
    assert sum(s.positives for s in rep2.splits.values()) == sum(s.positives for s in rep.splits.values()) + 50


def test_scam_type_synthetic(tmp_path: Path, payment_table: Path) -> None:
    m = training.train_scam_type(payment_table, tmp_path / "scam_type-0001", version="scam_type-0001", params=FAST)
    report = read_training_report(tmp_path / "scam_type-0001")
    test = report.metrics["test"]
    assert test.accuracy is not None and test.accuracy > 0.4
    assert test.log_loss is not None and any(k.startswith("accuracy_") for k in test.extra)
    assert {"log_loss", "accuracy"} <= set(m.metrics)
    assert {k for k in report.splits["train"].class_counts} <= set(m.classes)
    assert any("PURCHASE" in n or "OTHER" in n for n in report.notes)  # classes absent from the data


def test_champion_comparison(tmp_path: Path, payment_table: Path) -> None:
    weak = TrainingParams(iterations=2, depth=1, learning_rate=0.01)
    training.train_fraud(payment_table, tmp_path / "fraud-0001", version="fraud-0001", params=weak)
    training.train_fraud(payment_table, tmp_path / "fraud-0002", version="fraud-0002", params=FAST,
                         champion_package_dir=tmp_path / "fraud-0001")
    rep = read_training_report(tmp_path / "fraud-0002")
    assert rep.comparison and {"log_loss", "pr_auc"} <= set(rep.comparison)
    assert _check(rep, "log_loss_not_worse")[0].passed and _check(rep, "pr_auc_not_worse")[0].passed

    training.train_fraud(payment_table, tmp_path / "fraud-0003", version="fraud-0003", params=weak,
                         champion_package_dir=tmp_path / "fraud-0002")
    rep3 = read_training_report(tmp_path / "fraud-0003")
    ll = _check(rep3, "log_loss_not_worse")[0]
    assert ll.blocking and not ll.passed
    assert "log_loss_not_worse" in rep3.blocking_failures


def test_champion_other_feature_set_is_noted(tmp_path: Path, payment_table: Path) -> None:
    champ = _edit_manifest(CHAMPIONS / "fraud-0001", tmp_path / "champ", feature_set_version="fs-0.9")
    training.train_fraud(payment_table, tmp_path / "fraud-0002", version="fraud-0002", params=FAST,
                         champion_package_dir=champ)
    rep = read_training_report(tmp_path / "fraud-0002")
    assert rep.comparison is None and not _check(rep, "log_loss_not_worse")
    assert any("CHAMPION" in n for n in rep.notes)


def test_dominant_feature_reported(tmp_path: Path, table_factory) -> None:
    table = table_factory(tmp_path / "features", SubjectType.PAYMENT, 2000, seed=7)
    manifest, df = read_feature_table(table)
    df["bank_fraud_score"] = np.where(df["label"] == "FRAUD", 0.9, 0.1)
    write_feature_table(table, df, manifest)
    training.train_fraud(table, tmp_path / "fraud-0001", version="fraud-0001", params=FAST)
    rep = read_training_report(tmp_path / "fraud-0001")
    dom = _check(rep, "dominant_feature")[0]
    assert not dom.passed and not dom.blocking and "bank_fraud_score" in dom.detail
    assert any("bank_fraud_score" in n for n in rep.notes)
    leak = [c for c in _check(rep, "leakage_without_feature") if "bank_fraud_score" in c.detail][0]
    assert not leak.blocking and leak.value is not None and leak.value > 0


def test_mule_oof_is_out_of_fold(tmp_path: Path, account_table: Path) -> None:
    params = FAST.model_copy(update={"oof_folds": 3})
    m1 = training.mule_oof_scores(account_table, tmp_path / "oof", params=params)
    _, s1 = read_feature_table(tmp_path / "oof" / m1.feature_table_id)
    assert m1.mule_scores_from and m1.derived_from == "ft_0100"

    order = s1.sort_values("as_of", kind="mergesort").index
    q = len(order) // 4
    assert s1.loc[order[: q - 5], "mule_score"].isna().all()
    assert s1.loc[order[q + 5 :], "mule_score"].notna().all()

    # Labels of the last period do not affect scores of earlier periods.
    manifest, df = read_feature_table(account_table)
    late = order[3 * q + 5 :]
    df.loc[late, "label"] = df.loc[late, "label"].map({"MULE": "NOT_MULE", "NOT_MULE": "MULE"})
    write_feature_table(account_table, df, manifest)
    m2 = training.mule_oof_scores(account_table, tmp_path / "oof", params=params)
    assert m2.feature_table_id != m1.feature_table_id
    _, s2 = read_feature_table(tmp_path / "oof" / m2.feature_table_id)
    early = order[: 3 * q - 5]
    np.testing.assert_allclose(s1.loc[early, "mule_score"], s2.loc[early, "mule_score"], equal_nan=True)


def test_train_mule_synthetic(tmp_path: Path, account_table: Path) -> None:
    m = training.train_mule(account_table, tmp_path / "mule-0001", version="mule-0001", params=FAST)
    rep = read_training_report(tmp_path / "mule-0001")
    assert sum(s.rows for s in rep.splits.values()) == pytest.approx(0.7 * 3000, rel=0.05)
    assert rep.metrics["test"].pr_auc and rep.metrics["test"].pr_auc > 0.5
    assert not _check(rep, "leakage_without_feature")  # model 1 only
    assert m.categorical_features == ["employment_status", "customer_type"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_split_by_time_respects_ties() -> None:
    t = pd.Series(pd.to_datetime(["2026-01-01"] * 10 + ["2026-01-02"] * 5 + ["2026-01-03"] * 5, utc=True))
    parts = split_by_time(t, [0.5, 0.25, 0.25]).parts
    assert [len(parts[s]) for s in ("train", "valid", "test")] == [10, 5, 5]
    # a boundary does not split one timestamp: 0.6 → nearest timestamp change
    parts = split_by_time(t, [0.6, 0.2, 0.2]).parts
    for a, b in (("train", "valid"), ("valid", "test")):
        if len(parts[a]) and len(parts[b]):
            assert t.iloc[parts[a]].max() < t.iloc[parts[b]].min()
    # two timestamps for three splits: by row position, all splits non-empty
    two = pd.Series(pd.to_datetime(["2026-01-01"] * 6 + ["2026-01-02"] * 6, utc=True))
    split = split_by_time(two, [0.6, 0.2, 0.2])
    assert all(len(split.parts[s]) > 0 for s in ("train", "valid", "test")) and split.notes


def test_train_boundary_moves_when_one_class(tmp_path: Path) -> None:
    dst = tmp_path / "ft_x"
    shutil.copytree(FT_PAYMENTS, dst)
    manifest, df = read_feature_table(dst)
    early_fraud = (df["label"] == "FRAUD") & (df["as_of"] < pd.Timestamp("2026-10-15", tz="UTC"))
    df.loc[early_fraud, ["label", "scam_type"]] = ["HONEST", None]
    write_feature_table(dst, df, manifest)
    training.train_fraud(dst, tmp_path / "fraud-0002", version="fraud-0002", params=FAST)
    rep = read_training_report(tmp_path / "fraud-0002")
    assert rep.splits["train"].positives >= 1
    assert any("train boundary moved" in n for n in rep.notes)

    df.loc[df["label"] == "FRAUD", ["label", "scam_type"]] = ["HONEST", None]
    write_feature_table(dst, df, manifest)
    with pytest.raises(training.TrainingDataError):
        training.train_fraud(dst, tmp_path / "fraud-0003", version="fraud-0003", params=FAST)
