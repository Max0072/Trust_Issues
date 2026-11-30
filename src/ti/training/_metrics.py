"""Metrics on splits and the "predicted vs. actual" curve (reference)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ti.contracts import Metrics, ReliabilityBin

EPS = 1e-15


def binary_metrics(y: np.ndarray, p: np.ndarray) -> Metrics:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return Metrics()
    pc = np.clip(p, EPS, 1 - EPS)
    ll = float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean())
    brier = float(((p - y) ** 2).mean())
    both = 0 < y.sum() < len(y)
    pr_auc = float(average_precision_score(y, p)) if both else None
    extra = {"positive_rate": float(y.mean())}
    if both:
        extra["roc_auc"] = float(roc_auc_score(y, p))
    return Metrics(log_loss=ll, brier=brier, pr_auc=pr_auc, extra=extra)


def roc_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """ROC-AUC, or None if y has a single class."""
    y = np.asarray(y, dtype=float)
    if not (0 < y.sum() < len(y)):
        return None
    return float(roc_auc_score(y, np.asarray(p, dtype=float)))


def multiclass_metrics(y: np.ndarray, P: np.ndarray, classes: list[str]) -> Metrics:
    y = np.asarray(y, dtype=object)
    if len(y) == 0:
        return Metrics()
    idx = {c: i for i, c in enumerate(classes)}
    yi = np.array([idx[v] for v in y])
    p_true = np.clip(P[np.arange(len(y)), yi], EPS, 1.0)
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), yi] = 1.0
    pred = P.argmax(axis=1)
    extra: dict[str, float] = {}
    for c, i in idx.items():
        mask = yi == i
        if mask.any():
            extra[f"accuracy_{c}"] = float((pred[mask] == i).mean())
            extra[f"log_loss_{c}"] = float(-np.log(p_true[mask]).mean())
    return Metrics(
        log_loss=float(-np.log(p_true).mean()),
        brier=float(((P - onehot) ** 2).sum(axis=1).mean()),
        accuracy=float((pred == yi).mean()),
        extra=extra,
    )


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[list[ReliabilityBin], float | None]:
    """Reliability curve (equal-width bins) and ECE. y is 0/1, p is the predicted probability."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return [], None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    bins: list[ReliabilityBin] = []
    ece = 0.0
    for b in range(n_bins):
        mask = which == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mp = float(p[mask].mean())
        fp = float(y[mask].mean())
        ece += cnt / len(y) * abs(mp - fp)
        bins.append(
            ReliabilityBin(bin_lo=float(edges[b]), bin_hi=float(edges[b + 1]), mean_predicted=mp,
                           fraction_positive=fp, count=cnt)
        )
    return bins, float(ece)
