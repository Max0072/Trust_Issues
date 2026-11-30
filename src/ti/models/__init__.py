"""Model execution: model package loading, predict, TreeSHAP → reasons.

Input: a model package (artifact 3) and a feature vector (FeatureVector) or a feature table.
Output: ti.contracts.Prediction. No network or database: a pure function of the input.

Imports only ti.contracts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

from ti.contracts import (
    FEATURE_SET_VERSION,
    FeatureVector,
    ModelName,
    ModelRunner,
    ModelTask,
    Prediction,
    Reason,
    SubjectType,
    read_feature_table,
)
from ti.models._reasons import contributions_to_reasons as _contributions_to_reasons
from ti.models._runner import CatBoostModelRunner

__all__ = [
    "CatBoostModelRunner",
    "contributions_to_reasons",
    "load_model",
    "score_feature_table",
    "FeatureVector",
    "ModelName",
    "ModelTask",
    "Prediction",
]


def load_model(package_dir: Path, *, expected_feature_set_version: str = FEATURE_SET_VERSION) -> ModelRunner:
    """Load a model package. Checks: schema_version, files present
    (ti.contracts.read_model_manifest), feature_set_version == expected → otherwise ContractMismatch."""
    return CatBoostModelRunner(Path(package_dir), expected_feature_set_version=expected_feature_set_version)


def score_feature_table(model: ModelRunner, table_dir: Path) -> pd.DataFrame:
    """Score a whole feature table. The table's feature_set_version must match the model's.

    Returns a DataFrame: the table's key columns (key_columns) + predict_frame output
    (BINARY: ``probability``; MULTICLASS: ``proba_<class>``, ``top_class``).
    """
    manifest, df = read_feature_table(Path(table_dir), expected_feature_set_version=model.feature_set_version)
    scored = model.predict_frame(df)
    out = pd.concat([df[manifest.key_columns], scored], axis=1)
    return out.reset_index(drop=True)


def contributions_to_reasons(
    contributions: Mapping[str, float],
    subject: SubjectType,
    features: FeatureVector | None = None,
    *,
    top_k: int = 3,
) -> list[Reason]:
    """Feature contributions (SHAP) → reasons.

    Contributions are summed by FeatureSpec.reason_code; features without a code are dropped;
    the ``top_k`` largest positive sums are taken; weight = sum of contributions (rounded
    to 2 decimals), text = ti.contracts.render_reason_text(code, features). Empty list
    if there are no positive ones. If ``features`` is passed and a feature's value in it is missing
    (None, NaN, CAT_MISSING), its contribution is ignored: an unknown value is not a signal.
    Exception: informative missing values (``_reasons.INFORMATIVE_MISSING``): an empty
    minutes_since_payee_added with payee_is_new = 1 counts towards NEW_PAYEE.
    AMOUNT_X_P95 is not issued if amount_x_p95 < 1 (amount not above usual) or if
    n_payments_180d is in the vector and is unknown or below MIN_PAYMENTS_FOR_USUAL_AMOUNT (10):
    there is almost no history, nothing to compare with.
    """
    return _contributions_to_reasons(contributions, subject, features, top_k=top_k)
