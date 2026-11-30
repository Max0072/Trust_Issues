"""Time-based out-of-fold mule_score for the account table (model 1 input without leakage).

The table is split by time into ``oof_folds + 1`` parts; part k is scored by a model trained on
rows of parts < k whose label is known before part k starts (``label_known_at`` < start):
for such a row the table label is the one in effect at that moment (there are no later labels).
Accounts present in part k are excluded from training its model (group = account_id): otherwise
the model memorises the account and its future label. Within history, train/valid are split by
account the same way. The target is as in train_mule (select_rows): mule snapshots earlier than
label_event_time are excluded from fold training (they still get a score, like all rows).
"""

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
    FitProgressCallback,
    ModelName,
    TrainingParams,
    paths,
    read_feature_table,
    write_feature_table,
)
from ti.training._data import (
    GROUP_COLUMN,
    check_table,
    group_time_split,
    model_input,
    select_rows,
    split_by_time,
    time_order,
)
from ti.training._fit import fit, raw_proba


def _fold_score(
    hist_x: pd.DataFrame, hist_y: pd.Series, hist_rows: pd.DataFrame, score_x: pd.DataFrame, categorical: list[str],
    params: TrainingParams,
    on_iteration=None,  # type: ignore[no-untyped-def]
) -> np.ndarray | None:
    """Train model 3 on history (train/valid by account and time) and score the part with raw probability."""
    f_train, f_valid = params.split_fractions[0], params.split_fractions[1]
    split = group_time_split(hist_rows, [f_train, f_valid], names=["train", "valid"], target=hist_y)
    tr, va = split.parts["train"], split.parts["valid"]
    if hist_y.iloc[tr].nunique() < 2:
        # after the split train has a single class — train on all history without valid
        tr, va = np.arange(len(hist_y)), np.arange(0)
        if hist_y.nunique() < 2:
            return None
    fitted = fit(hist_x.iloc[tr], hist_y.iloc[tr], hist_x.iloc[va], hist_y.iloc[va], categorical, params,
                 multiclass=False, on_iteration=on_iteration)
    return raw_proba(fitted, score_x, multiclass=False)


def time_parts(times: pd.Series, n_parts: int) -> list[np.ndarray]:
    """Positions of the time-sorted table → n_parts parts (boundaries between distinct as_of)."""
    split = split_by_time(times, [1.0] * n_parts, names=[str(i) for i in range(n_parts)])
    return [split.parts[str(i)] for i in range(n_parts)]


def mule_oof(
    account_table_dir: Path, out_root: Path, params: TrainingParams | None,
    progress: FitProgressCallback | None = None,
) -> FeatureTableManifest:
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
    as_of = pd.to_datetime(ordered[AS_OF_COLUMN], utc=True).to_numpy()
    known = pd.to_datetime(ordered["label_known_at"], utc=True).to_numpy() if "label_known_at" in ordered else None
    groups = ordered[GROUP_COLUMN].astype(str).to_numpy()
    scores = np.full(len(ordered), np.nan)
    for k in range(1, len(parts)):
        part = parts[k]
        if len(part) == 0:
            continue
        start = as_of[part].min()
        hist = np.concatenate(parts[:k])
        hist = hist[is_labeled[hist]]
        # label known before part k starts → it is the one in effect at that moment
        hist = hist[known[hist] < start] if known is not None else hist[:0]
        # accounts of part k are excluded from training its model
        hist = hist[~np.isin(groups[hist], np.unique(groups[part]))]
        if len(hist) == 0:
            continue
        phase = f"oof {k}/{len(parts) - 1}"
        extra = {} if progress is None else {"on_iteration": lambda i, n, _p=phase: progress(_p, i, n)}
        s = _fold_score(x_all.iloc[hist], y_all.iloc[hist].astype(int), ordered.iloc[hist],
                        x_all.iloc[part], categorical, params, **extra)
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
