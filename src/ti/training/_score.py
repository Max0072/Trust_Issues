"""Метрики готовых оценок модели на чужой таблице признаков (внешняя проверка, `ti models score`).

Оценки считает ti.models (слой сборки передаёт их сюда); здесь — только цель по тем же правилам,
что в обучении (select_rows: созревание, label_event_time для модели 3), и метрики.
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
    """``scored`` — выход ti.models.score_feature_table по той же таблице (тот же порядок строк):
    BINARY — колонка ``probability``, MULTICLASS — ``proba_<class>``.

    Возвращает (метрики или None, число строк с целью, заметки). Нет меток → (None, 0, причина).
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
