"""Full training cycle of one model: sample → CatBoost → metrics → checks → package.

The score is CatBoost's raw probability (predict_proba), without post-processing.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from ti.contracts import (
    AS_OF_COLUMN,
    CAT_MISSING,
    FEATURE_SET_VERSION,
    MANIFEST_FILE,
    CheckResult,
    ContractMismatch,
    FeatureImportance,
    FitProgressCallback,
    FeatureTableManifest,
    Metrics,
    ModelName,
    ModelPackageManifest,
    ModelTask,
    Period,
    SplitInfo,
    TrainingParams,
    TrainingReport,
    model_file_path,
    read_feature_table,
    read_model_manifest,
    write_model_manifest,
    write_training_report,
)
from ti.training._data import (
    SCAM_CLASSES,
    SPLITS,
    TimeSplit,
    GROUP_COLUMN,
    TrainingDataError,
    check_table,
    group_overlap,
    group_time_split,
    holdout_weights,
    model_input,
    select_rows,
    split_by_time,
    time_order,
)
from ti.training._fit import Fitted, fit, raw_proba
from ti.training._metrics import binary_metrics, multiclass_metrics, reliability_curve

LEAKAGE_FEATURES: tuple[str, ...] = ("payee_mule_score", "sender_mule_score", "bank_fraud_score")
LEAKAGE_MAX_DELTA = 0.1
"""Drop in test PR-AUC (or rise in log loss if PR-AUC is undefined) without a feature above which
the feature is reported as suspicious."""
LEAKAGE_MIN_IMPORTANCE = 0.01
"""A feature with an importance share below this is not re-run without (its contribution is surely small)."""
COMPARE_EPS = 1e-9


def _ts(v: object) -> datetime | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    t = pd.Timestamp(v)
    if pd.isna(t):
        return None
    return (t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")).to_pydatetime()


def _split_info(rows: pd.DataFrame, y: pd.Series, multiclass: bool) -> SplitInfo:
    counts = {str(k): int(v) for k, v in y.value_counts().sort_index().items()}
    return SplitInfo(
        rows=len(rows),
        positives=None if multiclass else int(y.sum()),
        class_counts=counts,
        **{"from": _ts(rows[AS_OF_COLUMN].min()) if len(rows) else None},
        to=_ts(rows[AS_OF_COLUMN].max()) if len(rows) else None,
    )


# ---------------------------------------------------------------------------
# Probability scoring with a trained model (own or CHAMPION)
# ---------------------------------------------------------------------------


def _metrics_for(task: ModelTask, y: pd.Series, proba: np.ndarray, classes: list[str]) -> Metrics:
    if task == ModelTask.MULTICLASS:
        return multiclass_metrics(y.to_numpy(dtype=object), proba, classes)
    return binary_metrics(y.to_numpy(dtype=float), proba)


def _champion_metrics(
    champion_dir: Path, name: ModelName, task: ModelTask, table: FeatureTableManifest, test_rows: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[Metrics | None, str | None]:
    """Metrics of the current CHAMPION on the same test. None + reason if comparison is impossible."""
    try:
        m = read_model_manifest(champion_dir)
    except (ContractMismatch, FileNotFoundError) as exc:
        return None, f"comparison with CHAMPION impossible: {exc}"
    if m.name != name or m.task != task:
        return None, f"comparison with CHAMPION impossible: {m.version} is a different model ({m.name}, {m.task})"
    if m.feature_set_version != table.feature_set_version:
        return None, (
            f"comparison with CHAMPION {m.version} impossible: feature_set_version {m.feature_set_version} "
            f"≠ {table.feature_set_version}"
        )
    if len(test_rows) == 0:
        return None, "comparison with CHAMPION impossible: test is empty"
    model = CatBoostClassifier()
    model.load_model(str(model_file_path(champion_dir)))
    x = model_input(test_rows, list(m.features), list(m.categorical_features), m.cat_missing_token or CAT_MISSING)
    champ = Fitted(model=model, params={}, best_iteration=0, features=list(m.features),
                   categorical=list(m.categorical_features))
    proba = raw_proba(champ, x, multiclass=task == ModelTask.MULTICLASS)
    if task == ModelTask.MULTICLASS:
        classes = [str(c) for c in model.classes_]
        # test classes unknown to the model get probability 0
        known = set(classes)
        if not set(y_test.astype(str)).issubset(known):
            extra = sorted(set(y_test.astype(str)) - known)
            classes = classes + extra
            proba = np.column_stack([proba, np.zeros((len(proba), len(extra)))])
        return _metrics_for(task, y_test.astype(str), proba, classes), None
    return _metrics_for(task, y_test, proba, ["0", "1"]), None


# ---------------------------------------------------------------------------
# Main cycle
# ---------------------------------------------------------------------------


def train_package(
    table_dir: Path,
    package_dir: Path,
    *,
    name: ModelName,
    version: str,
    training_run_id: str | None,
    params: TrainingParams | None,
    champion_package_dir: Path | None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    params = params or TrainingParams()
    package_dir = Path(package_dir)
    if not version.startswith(f"{name.value}-"):
        raise ValueError(f"version {version!r} is not for model {name.value}")
    if (package_dir / MANIFEST_FILE).exists():
        raise FileExistsError(f"package {package_dir} already exists (model packages are immutable)")

    table, df = read_feature_table(Path(table_dir), expected_feature_set_version=FEATURE_SET_VERSION)
    check_table(table, name)
    multiclass = name == ModelName.SCAM_TYPE
    task = ModelTask.MULTICLASS if multiclass else ModelTask.BINARY
    classes = list(SCAM_CLASSES) if multiclass else ["0", "1"]
    features = list(table.feature_columns)
    categorical = [c for c in table.categorical_features if c in features]

    rows, target, notes = select_rows(df, table, name, params)
    if len(rows) == 0:
        raise TrainingDataError(f"{version}: no labelled rows for training")
    rows = time_order(rows, table.key_columns)
    target = target.loc[rows.index]
    if name == ModelName.MULE:
        # An account has one label for all its snapshots: split by account, else test = train's accounts.
        split = group_time_split(rows, list(params.split_fractions), target=target)
        notes += split.notes
    else:
        split = split_by_time(rows[AS_OF_COLUMN], list(params.split_fractions))
        notes += split.notes
        split = _ensure_two_train_classes(split, target, list(params.split_fractions), notes)
    # Split self-check: for model 3 no account may be in two parts at once.
    overlap_check: CheckResult | None = None
    if name == ModelName.MULE:
        overlap = group_overlap(rows, split.parts, GROUP_COLUMN)
        overlap_check = CheckResult(
            check_id="group_overlap", passed=overlap == 0, blocking=True, value=float(overlap), threshold=0.0,
            detail=f"accounts ({GROUP_COLUMN}) in several of train/valid/test at once: {overlap}",
        )
    elif "customer_id" in rows.columns:
        overlap = group_overlap(rows, split.parts, "customer_id")
        notes.append(f"time-based split, not by customer: {overlap} customers appear in several parts")
    part_rows = {s: rows.iloc[split.parts[s]] for s in SPLITS}
    part_y = {s: target.iloc[split.parts[s]] for s in SPLITS}
    part_x = {s: model_input(part_rows[s], features, categorical) for s in SPLITS}

    train_classes = set(part_y["train"].astype(str).unique())
    if len(train_classes) < 2:
        raise TrainingDataError(
            f"{version}: train has {len(part_rows['train'])} rows and classes {sorted(train_classes)} — need at least two"
        )
    if multiclass:
        missing = [c for c in classes if c not in train_classes]
        if missing:
            notes.append(f"no classes in train: {', '.join(missing)} — the model gives them probability 0 and will not "
                         "predict these schemes until the training data contains examples of them")

    weights: dict[str, np.ndarray | None] = {sp: None for sp in SPLITS}
    if name == ModelName.FRAUD:
        w_all, w_notes = holdout_weights(rows, params)
        notes += w_notes
        if w_all is not None:
            weights = {sp: w_all[split.parts[sp]] for sp in SPLITS}

    fitted = fit(
        part_x["train"], part_y["train"], part_x["valid"], part_y["valid"], categorical, params,
        multiclass=multiclass, classes=classes, on_iteration=_phase(progress, "fit"),
        w_train=weights["train"], w_valid=weights["valid"],
    )
    proba = {s: raw_proba(fitted, part_x[s], multiclass=multiclass) for s in SPLITS}

    metrics = {s: _metrics_for(task, part_y[s], proba[s], classes) for s in SPLITS}
    test = metrics["test"]

    # Reference (not a check): "predicted vs. actual" on test; binary uses P(1),
    # multiclass uses top_class confidence against the share correct.
    if multiclass:
        p_top = proba["test"].max(axis=1) if len(proba["test"]) else np.zeros(0)
        correct = (
            (np.asarray(classes, dtype=object)[proba["test"].argmax(axis=1)] == part_y["test"].to_numpy(dtype=object))
            if len(proba["test"]) else np.zeros(0)
        )
        curve, ece = reliability_curve(correct.astype(float), p_top)
    else:
        curve, ece = reliability_curve(part_y["test"].to_numpy(dtype=float), proba["test"])

    checks: list[CheckResult] = [
        CheckResult(check_id="future_feature", passed=table.point_in_time_violations == 0, blocking=True,
                    value=float(table.point_in_time_violations), threshold=0.0)
    ]
    if overlap_check is not None:
        checks.append(overlap_check)
    importance = _importance(fitted)
    total = sum(max(i.importance, 0.0) for i in importance)
    top = importance[0] if importance else None
    share = (max(top.importance, 0.0) / total) if top and total > 0 else 0.0
    dominant = share > params.dominant_feature_share
    checks.append(
        CheckResult(
            check_id="dominant_feature",
            passed=not dominant,
            blocking=False,
            value=share,
            threshold=params.dominant_feature_share,
            detail=(f"{top.feature}: {share:.0%} of importance — check for leakage" if dominant and top
                    else (top.feature if top else "")),
        )
    )
    if dominant and top:
        notes.append(f"suspiciously strong feature: {top.feature} ({share:.0%} of importance)")

    comparison: dict[str, float] | None = None
    if champion_package_dir is not None:
        champ, why = _champion_metrics(
            Path(champion_package_dir), name, task, table, part_rows["test"], part_y["test"]
        )
        if champ is None:
            notes.append(why or "comparison with CHAMPION impossible")
        else:
            comparison = {
                k: float(v) for k, v in
                (("log_loss", champ.log_loss), ("brier", champ.brier), ("pr_auc", champ.pr_auc),
                 ("accuracy", champ.accuracy))
                if v is not None
            }
            checks += _comparison_checks(test, champ, multiclass)

    if name == ModelName.FRAUD:
        checks += _leakage_checks(fitted, part_x, part_y, categorical, params, importance, progress,
                                  w_train=weights["train"])

    params_out = dict(fitted.params)
    params_out.update(
        split_fractions=list(params.split_fractions), maturation_days=params.maturation_days,
        include_probable_fraud=params.include_probable_fraud,
    )
    if name == ModelName.FRAUD:
        params_out["holdout_weight_cap"] = params.holdout_weight_cap
        params_out["weighted_rows"] = (int(np.sum(weights["train"] != 1.0)) if weights["train"] is not None else 0)
    period = Period(**{"from": _ts(rows[AS_OF_COLUMN].min())}, to=_ts(rows[AS_OF_COLUMN].max()))
    head_metrics = {
        k: float(v) for k, v in
        (("log_loss", test.log_loss), ("brier", test.brier), ("pr_auc", test.pr_auc), ("accuracy", test.accuracy))
        if v is not None
    }
    manifest = ModelPackageManifest(
        name=name,
        version=version,
        task=task,
        feature_set_version=table.feature_set_version,
        features=features,
        categorical_features=categorical,
        classes=classes,
        metrics=head_metrics,
        dataset_id=table.dataset_id,
        feature_table_id=table.feature_table_id,
        training_run_id=training_run_id,
        trained_at=datetime.now(timezone.utc),
        train_period=period,
        params=params_out,
        cat_missing_token=CAT_MISSING,
    )
    report = TrainingReport(
        model_version=version,
        name=name,
        dataset_id=table.dataset_id,
        feature_table_id=table.feature_table_id,
        splits={s: _split_info(part_rows[s], part_y[s], multiclass) for s in SPLITS},
        metrics=metrics,
        reliability_curve=curve,
        reliability_error=ece,
        feature_importance=importance,
        comparison=comparison,
        checks=checks,
        notes=notes,
    )

    package_dir.mkdir(parents=True, exist_ok=True)
    fitted.model.save_model(str(model_file_path(package_dir)))
    write_training_report(package_dir, report)
    write_model_manifest(package_dir, manifest)  # last: a package without a manifest is considered incomplete
    return manifest


def _phase(progress: FitProgressCallback | None, phase: str):  # type: ignore[no-untyped-def]
    """CatBoost iteration callback for phase ``phase`` (None if progress is not needed)."""
    if progress is None:
        return None
    return lambda i, n: progress(phase, i, n)


def _ensure_two_train_classes(split: TimeSplit, target: pd.Series, fractions: list[float], notes: list[str]) -> TimeSplit:
    """If train has a single class (few labels), the train boundary moves forward in time to the
    first row of another class; the rest is split between valid and test in the same proportion."""
    y = target.astype(str).to_numpy()
    n_train = len(split.parts["train"])
    if len(set(y[:n_train])) >= 2 or len(set(y)) < 2:
        return split
    first_other = int(np.flatnonzero(y != y[0])[0])
    new_train = first_other + 1
    rest = len(y) - new_train
    f_valid, f_test = fractions[1], fractions[2]
    n_valid = int(round(rest * f_valid / (f_valid + f_test))) if (f_valid + f_test) > 0 else 0
    notes.append(
        f"train had a single class by proportions: train boundary moved from {n_train} to {new_train} rows"
    )
    return TimeSplit(
        parts={
            "train": np.arange(0, new_train),
            "valid": np.arange(new_train, new_train + n_valid),
            "test": np.arange(new_train + n_valid, len(y)),
        },
        notes=split.notes,
    )


def _importance(fitted: Fitted) -> list[FeatureImportance]:
    values = np.asarray(fitted.model.get_feature_importance(), dtype=float)
    items = [FeatureImportance(feature=f, importance=float(v)) for f, v in zip(fitted.features, values)]
    return sorted(items, key=lambda i: (-i.importance, i.feature))


def _comparison_checks(new: Metrics, champ: Metrics, multiclass: bool) -> list[CheckResult]:
    out: list[CheckResult] = []
    if new.log_loss is not None and champ.log_loss is not None:
        out.append(CheckResult(check_id="log_loss_not_worse", passed=new.log_loss <= champ.log_loss + COMPARE_EPS,
                               blocking=True, value=new.log_loss, threshold=champ.log_loss,
                               detail="test log loss is not higher than CHAMPION's"))
    else:
        out.append(CheckResult(check_id="log_loss_not_worse", passed=False, blocking=True,
                               detail="test log loss undefined"))
    if not multiclass:
        if new.pr_auc is not None and champ.pr_auc is not None:
            out.append(CheckResult(check_id="pr_auc_not_worse", passed=new.pr_auc >= champ.pr_auc - COMPARE_EPS,
                                   blocking=True, value=new.pr_auc, threshold=champ.pr_auc,
                                   detail="test PR-AUC is not lower than CHAMPION's"))
        else:
            out.append(CheckResult(check_id="pr_auc_not_worse", passed=True, blocking=True,
                                   detail="test PR-AUC undefined (test has one class) — comparing by log loss"))
    return out


def _leakage_checks(
    fitted: Fitted,
    part_x: dict[str, pd.DataFrame],
    part_y: dict[str, pd.Series],
    categorical: list[str],
    params: TrainingParams,
    importance: list[FeatureImportance],
    progress: FitProgressCallback | None = None,
    *,
    w_train: np.ndarray | None = None,
) -> list[CheckResult]:
    """Re-run without a suspicious feature (models-and-features.md). Compared on raw output on test."""
    out: list[CheckResult] = []
    x_test, y_test = part_x["test"], part_y["test"].to_numpy(dtype=float)
    base = binary_metrics(y_test, raw_proba(fitted, x_test, multiclass=False)) if len(x_test) else None
    imp = {i.feature: i.importance for i in importance}
    total = sum(max(v, 0.0) for v in imp.values()) or 1.0
    for f in LEAKAGE_FEATURES:
        if f not in fitted.features:
            continue
        share = max(imp.get(f, 0.0), 0.0) / total
        if share < LEAKAGE_MIN_IMPORTANCE:
            out.append(CheckResult(check_id="leakage_without_feature", passed=True, blocking=False, value=0.0,
                                   threshold=LEAKAGE_MAX_DELTA,
                                   detail=f"{f}: importance {share:.1%} — no rerun without the feature needed"))
            continue
        if part_x["train"][f].isna().all():
            out.append(CheckResult(check_id="leakage_without_feature", passed=True, blocking=False, value=0.0,
                                   threshold=LEAKAGE_MAX_DELTA, detail=f"{f}: feature is empty in train"))
            continue
        if base is None:
            out.append(CheckResult(check_id="leakage_without_feature", passed=True, blocking=False,
                                   threshold=LEAKAGE_MAX_DELTA, detail=f"{f}: test is empty"))
            continue
        cols = [c for c in fitted.features if c != f]
        refit = fit(part_x["train"][cols], part_y["train"], None, None, categorical, params,
                    multiclass=False, iterations=fitted.best_iteration + 1,
                    on_iteration=_phase(progress, f"without:{f}"), w_train=w_train)
        m = binary_metrics(y_test, raw_proba(refit, x_test[cols], multiclass=False))
        if base.pr_auc is not None and m.pr_auc is not None:
            delta, what = base.pr_auc - m.pr_auc, f"PR-AUC {base.pr_auc:.4f} → {m.pr_auc:.4f}"
        else:
            delta = (m.log_loss or 0.0) - (base.log_loss or 0.0)
            what = f"log loss {base.log_loss:.4f} → {m.log_loss:.4f}"
        out.append(CheckResult(check_id="leakage_without_feature", passed=delta <= LEAKAGE_MAX_DELTA, blocking=False,
                               value=float(delta), threshold=LEAKAGE_MAX_DELTA, detail=f"without {f}: {what}"))
    return out

