"""PSI (population stability index) for numeric and categorical features.

PSI = Σ (a_i − e_i) · ln(a_i / e_i) over bins; e is the reference shares (training), a is the
recent data shares. Shares below ``EPS`` are replaced with ``EPS`` (an empty bin gives no infinity).
Missing (None, NaN, ``CAT_MISSING``) is a separate bin: a rising missing share is drift too.
Usual thresholds: < 0.1 stable, 0.1–0.25 noticeable, > 0.25 significant shift.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

from ti.contracts import CAT_MISSING

EPS = 1e-4
MISSING = "__missing__"
OTHER = "__other__"
"""A category absent from the reference."""


def is_missing(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return isinstance(v, str) and v == CAT_MISSING


def psi_from_counts(expected: Sequence[float], actual: Sequence[float]) -> float:
    """PSI from bin counts (same bin order)."""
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
    """Inner bin edges: reference quantiles (duplicates removed)."""
    e = np.asarray([_to_float(v) for v in expected], dtype=float)
    e = e[~np.isnan(e)]
    if e.size == 0:
        return np.asarray([], dtype=float)
    return np.unique(np.quantile(e, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))


def numeric_counts(values: Iterable[Any], edges: np.ndarray) -> np.ndarray:
    """Counts for ``len(edges) + 1`` value bins and a final missing-value bin."""
    x = np.asarray([_to_float(v) for v in values], dtype=float)
    nan = np.isnan(x)
    idx = np.searchsorted(edges, x[~nan], side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return np.append(counts, int(nan.sum()))


def psi_numeric(expected: Iterable[Any], actual: Iterable[Any], n_bins: int = 10) -> float | None:
    """PSI of a numeric feature: bins are reference quantiles + a missing bin. Empty → None."""
    expected, actual = list(expected), list(actual)
    if not expected or not actual:
        return None
    edges = numeric_edges(expected, n_bins)
    return psi_from_counts(numeric_counts(expected, edges), numeric_counts(actual, edges))


def _cat(v: Any) -> str:
    return MISSING if is_missing(v) else str(v)


def psi_categorical(expected: Iterable[Any], actual: Iterable[Any]) -> float | None:
    """PSI of a categorical feature: reference categories + "new category" + missing."""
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
