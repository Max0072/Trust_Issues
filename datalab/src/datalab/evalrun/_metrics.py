"""Pure bench metrics: models (binary, multiclass) and the decision layer.

All functions take already assembled arrays/tables and know nothing about the service.
If there is nothing to compute (no rows, a single class), the value is None, not 0.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Order of payment actions (as PaymentAction.rank in ti.contracts).
ACTIONS = ["ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD"]
RANK = {a: i for i, a in enumerate(ACTIONS)}
INTERVENTION = RANK["CHALLENGE"]  # intervention: CHALLENGE and above
PROTECTED = RANK["COOLING_OFF"]  # protected: COOLING_OFF and above

EPS = 1e-15


def _f(x: Any) -> float | None:
    """float or None (NaN/inf → None), so that the JSON is honest."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _share(num: float, den: float) -> float | None:
    return float(num) / float(den) if den else None


# ---------------------------------------------------------------------------
# Binary model
# ---------------------------------------------------------------------------


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[list[dict[str, Any]], float | None]:
    """Equal-width bins over [0, 1] and ECE (weighted |mean score − share of positives|)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return [], None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        mp, fp = float(p[m].mean()), float(y[m].mean())
        ece += n / len(y) * abs(mp - fp)
        bins.append({"bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]), "count": n,
                     "positives": int(y[m].sum()), "mean_predicted": mp, "fraction_positive": fp})
    return bins, float(ece)


def binary_metrics(y: Sequence[int] | np.ndarray, p: Sequence[float] | np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """PR-AUC, ROC-AUC, log loss, Brier, ECE, calibration table, base rate."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n, pos = int(len(y)), int(y.sum()) if len(y) else 0
    out: dict[str, Any] = {"n": n, "positives": pos, "base_rate": _share(pos, n)}
    if n == 0:
        out.update(pr_auc=None, roc_auc=None, log_loss=None, brier=None, ece=None, calibration=[])
        return out
    two = 0 < pos < n
    pc = np.clip(p, EPS, 1 - EPS)
    out["pr_auc"] = _f(average_precision_score(y, p)) if two else None
    out["roc_auc"] = _f(roc_auc_score(y, p)) if two else None
    out["log_loss"] = _f(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    out["brier"] = _f(np.mean((p - y) ** 2))
    bins, ece = calibration_bins(y, p, n_bins)
    out["ece"] = _f(ece)
    out["calibration"] = bins
    out["mean_predicted"] = _f(p.mean())
    return out


def alert_recall(pos_scores: np.ndarray, neg_scores: np.ndarray, budget: float) -> dict[str, Any]:
    """Recall of positives at the threshold at which no more than ``budget`` of negatives get an alert.

    The threshold is the score of the (k+1)-th largest negative, k = floor(budget·n_neg); an alert is a score
    strictly above the threshold. This way the share of alerted negatives stays within budget even with tied scores.
    """
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.sort(np.asarray(neg_scores, dtype=float))[::-1]
    if len(pos) == 0 or len(neg) == 0:
        return {"budget": budget, "threshold": None, "recall": None, "alerted_pos": None,
                "alerted_neg_share": None, "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    k = int(math.floor(budget * len(neg)))
    thr = float(neg[k]) if k < len(neg) else -math.inf
    return {
        "budget": budget,
        "threshold": _f(thr),
        "recall": float((pos > thr).mean()),
        "alerted_pos": int((pos > thr).sum()),
        "alerted_neg_share": float((neg > thr).mean()),
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
    }


# ---------------------------------------------------------------------------
# Multiclass model (scheme type)
# ---------------------------------------------------------------------------


def multiclass_metrics(true: Sequence[str], pred: Sequence[str], classes: Sequence[str]) -> dict[str, Any]:
    """Accuracy and confusion matrix (rows are truth, columns are predictions)."""
    t = [str(x) for x in true]
    pr = [str(x) if x is not None else "NONE" for x in pred]
    n = len(t)
    if n == 0:
        return {"n": 0, "accuracy": None, "classes": list(classes), "confusion": {}, "per_class": {}}
    cols = list(dict.fromkeys([*classes, *sorted(set(pr) - set(classes))]))
    rows = sorted(set(t), key=lambda c: (cols.index(c) if c in cols else len(cols), c))
    conf = {r: {c: 0 for c in cols} for r in rows}
    for a, b in zip(t, pr):
        conf[a][b] += 1
    per = {r: {"n": sum(conf[r].values()), "recall": _share(conf[r].get(r, 0), sum(conf[r].values()))} for r in rows}
    return {"n": n, "accuracy": float(np.mean([a == b for a, b in zip(t, pr)])), "classes": cols,
            "confusion": conf, "per_class": per}


# ---------------------------------------------------------------------------
# Decision layer (data-spec.md, "How we compute metrics")
# ---------------------------------------------------------------------------


def action_shares(actions: pd.Series) -> dict[str, Any]:
    n = int(len(actions))
    counts = {a: int((actions == a).sum()) for a in ACTIONS}
    return {"n": n, "counts": counts, "shares": {a: _share(c, n) for a, c in counts.items()}}


def _fraud_block(fr: pd.DataFrame) -> dict[str, Any]:
    """Recall by amount, by payments and by cases for the fraudulent payments ``fr``."""
    if fr.empty:
        return {"payments": 0, "status": "no data", "reason": "no labelled fraud payments"}
    rank = fr["rank"]
    amt = fr["amount_eur"].astype(float)
    total = float(amt.sum())
    first = fr.sort_values(["requested_at", "payment_id"]).groupby("case_id", sort=False).head(1)
    n_cases = int(len(first))
    return {
        "payments": int(len(fr)),
        "amount_eur": total,
        "recall_amount": _share(float(amt[rank >= PROTECTED].sum()), total),
        "challenge_amount_share": _share(float(amt[rank == INTERVENTION].sum()), total),
        "recall_payments": _share(int((rank >= PROTECTED).sum()), len(fr)),
        "challenge_payments_share": _share(int((rank == INTERVENTION).sum()), len(fr)),
        "cases": n_cases,
        "recall_cases": _share(int((first["rank"] >= PROTECTED).sum()), n_cases),
        "challenge_cases_share": _share(int((first["rank"] == INTERVENTION).sum()), n_cases),
        "actions": action_shares(fr["decision"])["counts"],
    }


def _honest_block(ho: pd.DataFrame) -> dict[str, Any]:
    """Friction for honest payments: share of payments with intervention / paused / WARN, share of customers with
    intervention."""
    if ho.empty:
        return {"payments": 0, "status": "no data", "reason": "no labelled honest payments"}
    rank = ho["rank"]
    by_cust = ho.groupby("customer_id")["rank"].max()
    return {
        "payments": int(len(ho)),
        "intervention_share": _share(int((rank >= INTERVENTION).sum()), len(ho)),
        "pause_share": _share(int((rank >= PROTECTED).sum()), len(ho)),
        "warn_share": _share(int((rank == RANK["WARN"]).sum()), len(ho)),
        "customers": int(len(by_cust)),
        "customers_intervention_share": _share(int((by_cust >= INTERVENTION).sum()), len(by_cust)),
        "customers_pause_share": _share(int((by_cust >= PROTECTED).sum()), len(by_cust)),
    }


def decision_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Decision layer metrics.

    ``df``: payment_id, customer_id, requested_at, decision (str), amount_eur, cls
    ('fraud' | 'honest' | anything else, which is excluded from recall and FPR), scheme, case_id,
    vulnerable (bool | None), customer_type.
    """
    df = df.copy()
    df["rank"] = df["decision"].map(RANK).astype(int)
    fr = df[df["cls"] == "fraud"].copy()
    fr["case_id"] = fr["case_id"].where(fr["case_id"].notna(), "pmt:" + fr["payment_id"].astype(str))
    ho = df[df["cls"] == "honest"]
    out: dict[str, Any] = {
        "all_payments": action_shares(df["decision"]),
        "by_class": {str(c): action_shares(g["decision"])["counts"] for c, g in df.groupby("cls", dropna=False)},
        "fraud": _fraud_block(fr),
        "fraud_by_scheme": {str(s): _fraud_block(g) for s, g in fr.groupby(fr["scheme"].fillna("UNKNOWN"))},
        "honest": _honest_block(ho),
    }
    vul = ho[ho["vulnerable"] == True]  # noqa: E712 - None → neither vulnerable nor "no"
    out["honest_vulnerable"] = _honest_block(vul) if len(vul) else {
        "payments": 0, "status": "no data", "reason": "no honest payments from vulnerable customers (70+ / ENHANCED)"}
    out["honest_by_customer_type"] = {str(t): _honest_block(g) for t, g in ho.groupby(ho["customer_type"].fillna("UNKNOWN"))}
    vf = fr[fr["vulnerable"] == True]  # noqa: E712
    out["fraud_vulnerable"] = _fraud_block(vf)
    return out
