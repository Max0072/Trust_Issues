"""Применение calibrator.json к сырому выходу CatBoost.

«Сырой выход» (raw) — вероятность класса из ``predict_proba`` (для бинарной — P(класс 1)).
Isotonic: ``np.interp(raw, x, y)`` (за краями — крайние значения).
Platt: ``1 / (1 + exp(a·raw + b))``.
MULTICLASS: кривая на класс (one-vs-rest), затем нормировка на сумму 1. Класс без кривой → 0.
Если после калибровки сумма по строке 0 — берётся сырой выход (нормированный).
"""

from __future__ import annotations

import numpy as np

from ti.contracts import CalibrationMethod, Calibrator


def _apply_one(calibrator: Calibrator, key: str, raw: np.ndarray) -> np.ndarray:
    if calibrator.method == CalibrationMethod.ISOTONIC:
        curve = calibrator.isotonic.get(key)
        if curve is None:
            return np.zeros_like(raw)
        return np.interp(raw, np.asarray(curve.x, dtype=float), np.asarray(curve.y, dtype=float))
    if calibrator.method == CalibrationMethod.PLATT:
        p = calibrator.platt.get(key)
        if p is None:
            return np.zeros_like(raw)
        z = np.clip(p.a * raw + p.b, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(z))
    return raw.copy()


P_MAX = 1.0 - 1e-6
"""Верхняя граница калиброванной P(1): оценка ровно 1.0 не отсекается никаким порогом
(правило срабатывает при score >= min, порог не больше 1.0)."""


def calibrate_binary(calibrator: Calibrator, raw: np.ndarray) -> np.ndarray:
    """raw: P(1) shape (n,) → калиброванная P(1) shape (n,), в [0, P_MAX]."""
    raw = np.asarray(raw, dtype=float)
    if calibrator.method == CalibrationMethod.NONE:
        return np.clip(raw, 0.0, P_MAX)
    return np.clip(_apply_one(calibrator, "1", raw), 0.0, P_MAX)


def calibrate_multiclass(calibrator: Calibrator, raw: np.ndarray, classes: list[str]) -> np.ndarray:
    """raw: shape (n, k) → калиброванные вероятности shape (n, k), сумма по строке 1."""
    raw = np.asarray(raw, dtype=float)
    if calibrator.method == CalibrationMethod.NONE:
        cal = raw.copy()
    else:
        cal = np.column_stack([_apply_one(calibrator, c, raw[:, i]) for i, c in enumerate(classes)])
    cal = np.clip(cal, 0.0, None)
    sums = cal.sum(axis=1, keepdims=True)
    raw_sums = raw.sum(axis=1, keepdims=True)
    raw_norm = np.divide(raw, raw_sums, out=np.full_like(raw, 1.0 / raw.shape[1]), where=raw_sums > 0)
    out = np.where(sums > 0, cal / np.where(sums > 0, sums, 1.0), raw_norm)
    return np.clip(out, 0.0, 1.0)
