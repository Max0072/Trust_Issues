"""Исполнение моделей: загрузка пакета модели, predict, TreeSHAP → причины.

Вход — пакет модели (артефакт 3) и вектор признаков (FeatureVector) или таблица признаков.
Выход — ti.contracts.Prediction. Без сети и базы: чистая функция от входа.

Импортирует только ti.contracts.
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
    """Загрузить пакет модели. Проверки: schema_version, файлы на месте
    (ti.contracts.read_model_manifest), feature_set_version == expected → иначе ContractMismatch."""
    return CatBoostModelRunner(Path(package_dir), expected_feature_set_version=expected_feature_set_version)


def score_feature_table(model: ModelRunner, table_dir: Path) -> pd.DataFrame:
    """Оценить всю таблицу признаков. feature_set_version таблицы должна совпасть с моделью.

    Возвращает DataFrame: ключевые колонки таблицы (key_columns) + выход predict_frame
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
    """Вклады признаков (SHAP) → причины.

    Вклады складываются по FeatureSpec.reason_code; признаки без кода отбрасываются;
    берутся ``top_k`` самых больших положительных сумм; weight = сумма вкладов (округление
    до 2 знаков), text = ti.contracts.render_reason_text(code, features). Пустой список,
    если положительных нет. Если ``features`` передан и значение признака в нём пропущено
    (None, NaN, CAT_MISSING), его вклад не учитывается: неизвестное значение — не сигнал.
    Исключение — информативные пропуски (``_reasons.INFORMATIVE_MISSING``): пустой
    minutes_since_payee_added при payee_is_new = 1 засчитывается в NEW_PAYEE.
    AMOUNT_X_P95 не выдаётся, если amount_x_p95 < 1 (сумма не больше обычной) или если
    n_payments_180d в векторе есть и неизвестен или меньше MIN_PAYMENTS_FOR_USUAL_AMOUNT (10):
    истории почти нет, сравнивать не с чем.
    """
    return _contributions_to_reasons(contributions, subject, features, top_k=top_k)
