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
)


class CatBoostModelRunner:
    """Реализация ti.contracts.ModelRunner над CatBoost + calibrator.json.

    predict: вектор → DataFrame из одной строки в порядке ``features`` манифеста
    (отсутствующий признак → NaN/CAT_MISSING), сырой выход CatBoost → калибровка
    (Calibrator: isotonic = np.interp по кривой, Platt; MULTICLASS — по классу и нормировка)
    → Prediction. Причины — :func:`contributions_to_reasons` по TreeSHAP
    (``get_feature_importance(type="ShapValues")``; для MULTICLASS — по top_class).
    """

    name: ModelName
    version: str
    task: ModelTask
    feature_set_version: str
    features: list[str]
    classes: list[str]

    def __init__(self) -> None:
        raise NotImplementedError

    def predict(self, x: FeatureVector) -> Prediction:
        raise NotImplementedError

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def load_model(package_dir: Path, *, expected_feature_set_version: str = FEATURE_SET_VERSION) -> ModelRunner:
    """Загрузить пакет модели. Проверки: schema_version, файлы на месте
    (ti.contracts.read_model_manifest), feature_set_version == expected → иначе ContractMismatch."""
    raise NotImplementedError


def score_feature_table(model: ModelRunner, table_dir: Path) -> pd.DataFrame:
    """Оценить всю таблицу признаков. feature_set_version таблицы должна совпасть с моделью.

    Возвращает DataFrame: ключевые колонки таблицы (key_columns) + выход predict_frame
    (BINARY: ``probability``; MULTICLASS: ``proba_<class>``, ``top_class``).
    """
    raise NotImplementedError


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
    если положительных нет.
    """
    raise NotImplementedError
