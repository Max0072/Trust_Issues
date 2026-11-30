"""CatBoostModelRunner: пакет модели → predict / predict_frame / причины."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from ti.contracts import (
    CAT_MISSING,
    FEATURE_SET_VERSION,
    MODEL_FILE,
    ContractMismatch,
    FeatureVector,
    ModelName,
    ModelPackageManifest,
    ModelTask,
    Prediction,
    SubjectType,
    model_file_path,
    read_model_manifest,
)
from ti.models._reasons import contributions_to_reasons


P_MAX = 1.0 - 1e-6
"""Верхняя граница P(1) бинарной модели: оценка ровно 1.0 (сигмоида большого логита в float64)
не отсекается никаким порогом (правило срабатывает при score >= min, порог не больше 1.0)."""


def subject_for(name: ModelName) -> SubjectType:
    return SubjectType.ACCOUNT if name == ModelName.MULE else SubjectType.PAYMENT


def _to_float(name: str, v: object) -> float:
    if v is None:
        return math.nan
    if isinstance(v, (bool, np.bool_)):
        return 1.0 if v else 0.0
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"признак {name}: ожидалось число, получено {v!r}") from exc
    return f


def _to_cat(v: object, missing: str) -> str:
    if v is None:
        return missing
    if isinstance(v, float) and math.isnan(v):
        return missing
    try:
        if pd.isna(v):  # type: ignore[arg-type]
            return missing
    except (TypeError, ValueError):
        pass
    return str(v)


class CatBoostModelRunner:
    """Реализация ti.contracts.ModelRunner над CatBoost (model.cbm).

    predict: вектор → DataFrame из одной строки в порядке ``features`` манифеста
    (отсутствующий признак → NaN/CAT_MISSING) → сырая вероятность CatBoost ``predict_proba``
    (BINARY — P(1), сигмоида логита; MULTICLASS — softmax по классам) → Prediction. Причины — :func:`contributions_to_reasons` по TreeSHAP
    (``get_feature_importance(type="ShapValues")``; для MULTICLASS — по top_class).

    Создаётся через :func:`ti.models.load_model` (или напрямую из папки пакета).
    """

    name: ModelName
    version: str
    task: ModelTask
    feature_set_version: str
    features: list[str]
    classes: list[str]

    def __init__(self, package_dir: Path, *, expected_feature_set_version: str | None = FEATURE_SET_VERSION) -> None:
        package_dir = Path(package_dir)
        manifest = read_model_manifest(package_dir, expected_feature_set_version)
        model = CatBoostClassifier()
        try:
            model.load_model(str(model_file_path(package_dir)))
        except Exception as exc:  # noqa: BLE001 - любой сбой CatBoost — несовместимый пакет
            raise ContractMismatch(f"model_package {manifest.version}: не читается {MODEL_FILE}: {exc}") from exc

        names = list(model.feature_names_ or [])
        if names != list(manifest.features):
            raise ContractMismatch(
                f"model_package {manifest.version}: признаки model.cbm не совпадают с manifest.features"
            )
        n_out = len(model.classes_) if model.classes_ is not None else 0
        if manifest.task == ModelTask.MULTICLASS:
            model_classes = [str(c) for c in model.classes_]
            if model_classes != list(manifest.classes):
                raise ContractMismatch(
                    f"model_package {manifest.version}: классы model.cbm {model_classes} ≠ manifest {manifest.classes}"
                )
        elif n_out not in (0, 2) or len(manifest.classes) != 2:
            raise ContractMismatch(f"model_package {manifest.version}: бинарная модель должна иметь 2 класса")

        self.package_dir = package_dir
        self.manifest: ModelPackageManifest = manifest
        self.model = model
        self.name = manifest.name
        self.version = manifest.version
        self.task = manifest.task
        self.feature_set_version = manifest.feature_set_version
        self.features = list(manifest.features)
        self.classes = list(manifest.classes)
        self.categorical_features = list(manifest.categorical_features)
        self.cat_missing = manifest.cat_missing_token or CAT_MISSING
        self.subject = subject_for(manifest.name)
        self._cat_set = set(self.categorical_features)
        self._cat_idx = [i for i, f in enumerate(self.features) if f in self._cat_set]

    # ------------------------------------------------------------------ вход
    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for f in self.features:
            if f in df.columns:
                s = df[f]
                if f in self._cat_set:
                    if s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s):
                        o = s.astype(object)
                        cols[f] = o.where(o.notna(), self.cat_missing).astype(str)
                    else:
                        cols[f] = s.astype(object).map(lambda v: _to_cat(v, self.cat_missing))
                elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                    cols[f] = s.astype("float64")
                else:
                    cols[f] = s.astype(object).map(lambda v, _f=f: _to_float(_f, v)).astype("float64")
            else:
                cols[f] = pd.Series(
                    [self.cat_missing] * len(df) if f in self._cat_set else [math.nan] * len(df),
                    index=df.index,
                    dtype=object if f in self._cat_set else "float64",
                )
        return pd.DataFrame(cols, index=df.index, columns=self.features)

    def _row(self, values: dict[str, object]) -> list[object]:
        """Одна строка входа в порядке ``features`` — те же значения, что даёт :meth:`_frame`
        для таблицы из одной строки (категория → str / cat_missing, число → float / NaN), без pandas."""
        cats = self._cat_set
        missing = self.cat_missing
        return [_to_cat(v, missing) if f in cats else _to_float(f, v) for f, v in values.items()]

    def _pool(self, x: pd.DataFrame | list[list[object]]) -> Pool:
        if isinstance(x, list):
            return Pool(x, cat_features=self._cat_idx, feature_names=self.features)
        return Pool(x, cat_features=self._cat_idx)

    def _proba(self, pool: Pool) -> np.ndarray:
        """BINARY → P(1) shape (n,) в [0, P_MAX]; MULTICLASS → softmax shape (n, k) в порядке classes."""
        raw = np.asarray(self.model.predict_proba(pool), dtype=float)
        if self.task == ModelTask.MULTICLASS:
            return raw
        return np.clip(raw[:, 1], 0.0, P_MAX)

    # ------------------------------------------------------------------ API
    def predict(self, x: FeatureVector) -> Prediction:
        values = {f: x.get(f) for f in self.features}  # отсутствующий признак = пропуск
        # один Pool из списка (не DataFrame) — и для predict_proba, и для TreeSHAP
        pool = self._pool([self._row(values)])
        proba = self._proba(pool)
        shap = np.asarray(self.model.get_feature_importance(pool, type="ShapValues"), dtype=float)

        if self.task == ModelTask.MULTICLASS:
            probs = proba[0]
            k = int(np.argmax(probs))
            top = self.classes[k]
            # Classes absent from training have probability exactly 0 and no SHAP dimension of their own:
            # CatBoost explains only the classes it learned, in declared order. Map the top class onto them.
            dims = list(range(len(self.classes)))
            if shap.shape[1] != len(self.classes):
                dims = [i for i, p in enumerate(probs) if p > 0.0]
            if len(dims) == shap.shape[1] and k in dims:
                contrib = shap[0, dims.index(k), : len(self.features)]
                reasons = contributions_to_reasons(dict(zip(self.features, contrib)), self.subject, values)
            else:  # cannot attribute safely: no reasons rather than reasons of another class
                reasons = []
            return Prediction(
                model_name=self.name,
                model_version=self.version,
                probability=float(probs[k]),
                class_probabilities={c: float(p) for c, p in zip(self.classes, probs)},
                top_class=top,
                reasons=reasons,
            )
        contrib = shap[0, : len(self.features)]
        reasons = contributions_to_reasons(dict(zip(self.features, contrib)), self.subject, values)
        return Prediction(
            model_name=self.name,
            model_version=self.version,
            probability=float(proba[0]),
            reasons=reasons,
        )

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.task == ModelTask.MULTICLASS:
            columns = [f"proba_{c}" for c in self.classes] + ["top_class"]
        else:
            columns = ["probability"]
        if len(df) == 0:
            return pd.DataFrame(columns=columns, index=df.index)
        proba = self._proba(self._pool(self._frame(df)))
        if self.task == ModelTask.MULTICLASS:
            out = pd.DataFrame(proba, index=df.index, columns=columns[:-1])
            out["top_class"] = np.asarray(self.classes, dtype=object)[np.argmax(proba, axis=1)]
            return out
        return pd.DataFrame({"probability": proba}, index=df.index)
