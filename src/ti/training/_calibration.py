"""Калибровка на valid: isotonic или Platt; применение — как в ti.models (тот же формат calibrator.json).

raw — вероятность класса из CatBoost ``predict_proba`` (для бинарной — P(1)).
Isotonic: ``np.interp(raw, x, y)``. Platt: ``1 / (1 + exp(a·raw + b))``.
MULTICLASS: one-vs-rest по классу, затем нормировка; класс, которого не было в train, → 0.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from ti.contracts import CalibrationMethod, Calibrator, IsotonicCurve, PlattParams, TrainingParams

MIN_POSITIVES_FOR_ISOTONIC = 50
ZERO_CURVE = IsotonicCurve(x=[0.0, 1.0], y=[0.0, 0.0])
ZERO_PLATT = PlattParams(a=0.0, b=50.0)


def fit_isotonic(raw: np.ndarray, y: np.ndarray) -> IsotonicCurve:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0, increasing=True)
    iso.fit(np.asarray(raw, dtype=float), np.asarray(y, dtype=float))
    xs = [float(v) for v in iso.X_thresholds_]
    ys = [float(v) for v in iso.y_thresholds_]
    if len(xs) < 2:
        v = ys[0] if ys else 0.0
        xs, ys = [0.0, 1.0], [v, v]
    return IsotonicCurve(x=xs, y=ys)


def fit_platt(raw: np.ndarray, y: np.ndarray) -> PlattParams:
    """Platt со сглаженными целями (Platt 1999): работает и при одном классе в valid.

    Логистическая регрессия p = σ(w·raw + c) методом Ньютона; в формате контракта a = −w, b = −c.
    """
    r = np.asarray(raw, dtype=float)
    yy = np.asarray(y, dtype=float)
    n_pos = float(yy.sum())
    n_neg = float(len(yy) - n_pos)
    t = np.where(yy > 0.5, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
    prior = (n_pos + 1.0) / (n_pos + n_neg + 2.0)
    w, c = 0.0, float(np.log(prior / (1.0 - prior)))
    X = np.column_stack([r, np.ones_like(r)])
    theta = np.array([w, c])
    for _ in range(100):
        z = np.clip(X @ theta, -500, 500)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - t)
        h = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, grad)
        theta = theta - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return PlattParams(a=float(-theta[0]), b=float(-theta[1]))


def choose_method(params: TrainingParams, n_valid: int, min_positives: int) -> tuple[CalibrationMethod, str | None]:
    if n_valid == 0:
        return CalibrationMethod.NONE, "valid пуст: калибровка не выполнялась"
    if params.calibration == CalibrationMethod.NONE:
        return CalibrationMethod.NONE, None
    if params.calibration == CalibrationMethod.PLATT:
        return CalibrationMethod.PLATT, None
    if n_valid < params.min_rows_for_isotonic or min_positives < MIN_POSITIVES_FOR_ISOTONIC:
        return CalibrationMethod.PLATT, (
            f"Platt вместо isotonic: в valid {n_valid} строк, положительных (мин. по классу) {min_positives}"
        )
    return CalibrationMethod.ISOTONIC, None


def fit_binary(raw: np.ndarray, y: np.ndarray, params: TrainingParams) -> tuple[Calibrator, list[str]]:
    y = np.asarray(y, dtype=int)
    method, note = choose_method(params, len(y), int(y.sum()))
    notes = [note] if note else []
    if method == CalibrationMethod.ISOTONIC:
        return Calibrator(method=method, isotonic={"1": fit_isotonic(raw, y)}), notes
    if method == CalibrationMethod.PLATT:
        return Calibrator(method=method, platt={"1": fit_platt(raw, y)}), notes
    return Calibrator(method=CalibrationMethod.NONE), notes


def fit_multiclass(
    raw: np.ndarray, y: np.ndarray, classes: list[str], train_classes: set[str], params: TrainingParams
) -> tuple[Calibrator, list[str]]:
    y = np.asarray(y, dtype=object)
    present = [c for c in classes if c in train_classes]
    min_pos = min((int((y == c).sum()) for c in present), default=0)
    method, note = choose_method(params, len(y), min_pos)
    notes = [note] if note else []
    if method == CalibrationMethod.NONE:
        return Calibrator(method=method), notes
    iso: dict[str, IsotonicCurve] = {}
    platt: dict[str, PlattParams] = {}
    for i, c in enumerate(classes):
        target = (y == c).astype(int)
        if method == CalibrationMethod.ISOTONIC:
            iso[c] = fit_isotonic(raw[:, i], target) if c in train_classes else ZERO_CURVE
        else:
            platt[c] = fit_platt(raw[:, i], target) if c in train_classes else ZERO_PLATT
    return Calibrator(method=method, isotonic=iso, platt=platt), notes


# ---------------------------------------------------------------------------
# Применение (копия логики ti.models: training не импортирует models)
# ---------------------------------------------------------------------------


def _apply_one(cal: Calibrator, key: str, raw: np.ndarray) -> np.ndarray:
    if cal.method == CalibrationMethod.ISOTONIC:
        curve = cal.isotonic.get(key)
        if curve is None:
            return np.zeros_like(raw)
        return np.interp(raw, np.asarray(curve.x, dtype=float), np.asarray(curve.y, dtype=float))
    if cal.method == CalibrationMethod.PLATT:
        p = cal.platt.get(key)
        if p is None:
            return np.zeros_like(raw)
        return 1.0 / (1.0 + np.exp(np.clip(p.a * raw + p.b, -500.0, 500.0)))
    return raw.copy()


def apply_binary(cal: Calibrator, raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if cal.method == CalibrationMethod.NONE:
        return np.clip(raw, 0.0, 1.0)
    return np.clip(_apply_one(cal, "1", raw), 0.0, 1.0)


def apply_multiclass(cal: Calibrator, raw: np.ndarray, classes: list[str]) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if raw.size == 0:
        return raw.reshape(0, len(classes))
    if cal.method == CalibrationMethod.NONE:
        out = raw.copy()
    else:
        out = np.column_stack([_apply_one(cal, c, raw[:, i]) for i, c in enumerate(classes)])
    out = np.clip(out, 0.0, None)
    sums = out.sum(axis=1, keepdims=True)
    rs = raw.sum(axis=1, keepdims=True)
    raw_norm = np.divide(raw, rs, out=np.full_like(raw, 1.0 / raw.shape[1]), where=rs > 0)
    return np.where(sums > 0, out / np.where(sums > 0, sums, 1.0), raw_norm)
