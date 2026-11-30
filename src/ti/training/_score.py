"""Metrics of ready model scores on a foreign feature table (external check, `ti models score`).

Scores are computed by ti.models (the assembly layer passes them here); here only the target, by
the same rules as in training (select_rows: maturity, label_event_time for model 3), and metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ti.contracts import ContractMismatch, Metrics, ModelName, TrainingParams, read_feature_table
from ti.training._data import SCAM_CLASSES, SUBJECT_BY_MODEL, TrainingDataError, select_rows
from ti.training._metrics import binary_metrics, multiclass_metrics


def evaluate_scores(
    table_dir: Path, name: ModelName, scored: pd.DataFrame, params: TrainingParams | None = None
) -> tuple[Metrics | None, int, list[str]]:
    """``scored`` is the output of ti.models.score_feature_table on the same table (same row order):
    BINARY — column ``probability``, MULTICLASS — ``proba_<class>``.

    Returns (metrics or None, number of rows with a target, notes). No labels → (None, 0, reason).
    """
    params = params or TrainingParams()
    manifest, df = read_feature_table(Path(table_dir))
    if manifest.subject != SUBJECT_BY_MODEL[name]:
        raise ContractMismatch(
            f"feature_table {manifest.feature_table_id}: subject {manifest.subject}, model {name} requires "
            f"{SUBJECT_BY_MODEL[name]}"
        )
    if len(scored) != len(df):
        raise ValueError(f"scores {len(scored)}, table rows {len(df)}")
    df = df.reset_index(drop=True)
    scored = scored.reset_index(drop=True)
    if "label" not in df.columns or df["label"].notna().sum() == 0:
        return None, 0, ["table has no labels — metrics not computed"]
    if name == ModelName.SCAM_TYPE and "scam_type" not in df.columns:
        return None, 0, ["table has no scam_type — model 2 metrics not computed"]
    try:
        rows, target, notes = select_rows(df, manifest, name, params)
    except TrainingDataError as exc:
        return None, 0, [str(exc)]
    if len(rows) == 0:
        return None, 0, [*notes, "no rows with a target — metrics not computed"]
    if name == ModelName.SCAM_TYPE:
        classes = [c for c in SCAM_CLASSES if f"proba_{c}" in scored.columns]
        proba = scored.loc[rows.index, [f"proba_{c}" for c in classes]].to_numpy(dtype=float)
        y = target.astype(str).to_numpy(dtype=object)
        unknown = sorted(set(y) - set(classes))
        if unknown:
            classes = classes + unknown
            proba = np.column_stack([proba, np.zeros((len(proba), len(unknown)))])
        return multiclass_metrics(y, proba, classes), len(rows), notes
    p = scored.loc[rows.index, "probability"].to_numpy(dtype=float)
    return binary_metrics(target.to_numpy(dtype=float), p), len(rows), notes
