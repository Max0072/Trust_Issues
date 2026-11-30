"""PSI (population stability index) для числовых и категориальных признаков.

PSI = Σ (a_i − e_i) · ln(a_i / e_i) по корзинам; e — доли эталона (обучение), a — доли недавних
данных. Доли меньше ``EPS`` заменяются на ``EPS`` (пустая корзина не даёт бесконечности).
Пропуск (None, NaN, ``CAT_MISSING``) — отдельная корзина: рост доли пропусков — тоже дрейф.
Привычные пороги: < 0.1 — стабильно, 0.1–0.25 — заметно, > 0.25 — значимый сдвиг.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from ti.contracts import CAT_MISSING

EPS = 1e-4
MISSING = "__missing__"
OTHER = "__other__"
"""Категория, которой не было в эталоне."""


def is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v == CAT_MISSING


def psi_from_counts(expected: Sequence[float], actual: Sequence[float]) -> float:
    """PSI по счётчикам корзин (одинаковый порядок корзин)."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.shape != a.shape or e.sum() <= 0 or a.sum() <= 0:
        raise ValueError("non-empty count arrays of equal length are required")
    e = np.clip(e / e.sum(), EPS, None)
    a = np.clip(a / a.sum(), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _to_float(v: Any) -> float:
    if is_missing(v):
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def numeric_edges(expected: Iterable[Any], n_bins: int = 10) -> np.ndarray:
    """Внутренние границы корзин — квантили эталона (повторы убраны)."""
    e = np.asarray([_to_float(v) for v in expected], dtype=float)
    e = e[~np.isnan(e)]
    if e.size == 0:
        return np.asarray([], dtype=float)
    return np.unique(np.quantile(e, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))


def numeric_counts(values: Iterable[Any], edges: np.ndarray) -> np.ndarray:
    """Счётчики корзин ``len(edges) + 1`` значений и последней корзины пропусков."""
    x = np.asarray([_to_float(v) for v in values], dtype=float)
    nan = np.isnan(x)
    idx = np.searchsorted(edges, x[~nan], side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return np.append(counts, int(nan.sum()))


def psi_numeric(expected: Iterable[Any], actual: Iterable[Any], n_bins: int = 10) -> float | None:
    """PSI числового признака: корзины — квантили эталона + корзина пропусков. Пусто → None."""
    expected, actual = list(expected), list(actual)
    if not expected or not actual:
        return None
    edges = numeric_edges(expected, n_bins)
    return psi_from_counts(numeric_counts(expected, edges), numeric_counts(actual, edges))


def _cat(v: Any) -> str:
    return MISSING if is_missing(v) else str(v)


def psi_categorical(expected: Iterable[Any], actual: Iterable[Any]) -> float | None:
    """PSI категориального признака: категории эталона + «новая категория» + пропуск."""
    e = [_cat(v) for v in expected]
    a = [_cat(v) for v in actual]
    if not e or not a:
        return None
    cats = sorted(set(e) | {MISSING})
    known = set(cats)
    a = [x if x in known else OTHER for x in a]
    order = cats + [OTHER]
    ec = [sum(1 for x in e if x == c) for c in order]
    ac = [sum(1 for x in a if x == c) for c in order]
    return psi_from_counts(ec, ac)


def missing_share(values: Sequence[Any]) -> float:
    return sum(is_missing(v) for v in values) / len(values) if values else 0.0
