"""Out-of-fold по времени mule_score для таблицы счетов (вход модели 1 без утечки)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ti.contracts import (
    AS_OF_COLUMN,
    FEATURE_SET_VERSION,
    MULE_SCORE_COLUMN,
    FeatureTableManifest,
    ModelName,
    TrainingParams,
    paths,
    read_feature_table,
    write_feature_table,
)
from ti.training import _calibration as cal
from ti.training._data import check_table, model_input, select_rows, split_by_time, time_order
from ti.training._fit import fit, raw_proba


def _fold_score(
    hist_x: pd.DataFrame, hist_y: pd.Series, hist_t: pd.Series, score_x: pd.DataFrame, categorical: list[str],
    params: TrainingParams,
) -> np.ndarray | None:
    """Обучить модель 3 на истории (train/valid по времени, та же калибровка) и оценить часть."""
    f_train, f_valid = params.split_fractions[0], params.split_fractions[1]
    split = split_by_time(hist_t, [f_train, f_valid], names=["train", "valid"])
    tr, va = split.parts["train"], split.parts["valid"]
    if hist_y.iloc[tr].nunique() < 2:
        # в train после деления один класс — учим на всей истории без valid
        tr, va = np.arange(len(hist_y)), np.arange(0)
        if hist_y.nunique() < 2:
            return None
    fitted = fit(hist_x.iloc[tr], hist_y.iloc[tr], hist_x.iloc[va], hist_y.iloc[va], categorical, params,
                 multiclass=False)
    calibrator, _ = cal.fit_binary(raw_proba(fitted, hist_x.iloc[va], multiclass=False),
                                   hist_y.iloc[va].to_numpy(dtype=int), params)
    return cal.apply_binary(calibrator, raw_proba(fitted, score_x, multiclass=False))


def time_parts(times: pd.Series, n_parts: int) -> list[np.ndarray]:
    """Позиции отсортированной по времени таблицы → n_parts частей (границы между разными as_of)."""
    split = split_by_time(times, [1.0] * n_parts, names=[str(i) for i in range(n_parts)])
    return [split.parts[str(i)] for i in range(n_parts)]


def mule_oof(account_table_dir: Path, out_root: Path, params: TrainingParams | None) -> FeatureTableManifest:
    params = params or TrainingParams()
    table, df = read_feature_table(Path(account_table_dir), expected_feature_set_version=FEATURE_SET_VERSION)
    check_table(table, ModelName.MULE)
    features = list(table.feature_columns)
    categorical = [c for c in table.categorical_features if c in features]

    ordered = time_order(df, table.key_columns)
    labeled, target, _ = select_rows(ordered, table, ModelName.MULE, params)
    is_labeled = ordered.index.isin(labeled.index)
    y_all = pd.Series(np.nan, index=ordered.index)
    y_all.loc[labeled.index] = target.astype(float)
    x_all = model_input(ordered, features, categorical)

    n_parts = max(int(params.oof_folds), 1) + 1
    parts = time_parts(ordered[AS_OF_COLUMN], n_parts)
    scores = np.full(len(ordered), np.nan)
    for k in range(1, len(parts)):
        part = parts[k]
        if len(part) == 0:
            continue
        hist = np.concatenate(parts[:k])
        hist = hist[is_labeled[hist]]
        if len(hist) == 0:
            continue
        s = _fold_score(x_all.iloc[hist], y_all.iloc[hist].astype(int), ordered[AS_OF_COLUMN].iloc[hist],
                        x_all.iloc[part], categorical, params)
        if s is not None:
            scores[part] = s

    scored = pd.Series(scores, index=ordered.index).reindex(df.index)
    out = df.copy()
    if MULE_SCORE_COLUMN in out.columns:
        out = out.drop(columns=[MULE_SCORE_COLUMN])
    extra = [c for c in table.extra_columns if c != MULE_SCORE_COLUMN] + [MULE_SCORE_COLUMN]
    out[MULE_SCORE_COLUMN] = scored.astype("float64")

    out_root = Path(out_root)
    new_id = paths.next_id(out_root, paths.ID_PREFIXES["feature_table"])
    manifest = table.model_copy(
        update={
            "feature_table_id": new_id,
            "created_at": datetime.now(timezone.utc),
            "extra_columns": extra,
            "rows": len(out),
            "derived_from": table.feature_table_id,
            "mule_scores_from": f"oof:{table.feature_table_id}",
        }
    )
    out = out[manifest.columns]
    write_feature_table(out_root / new_id, out, manifest)
    return manifest
