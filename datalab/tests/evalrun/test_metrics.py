"""Bench metrics on tiny data with answers computed by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from datalab.evalrun import _metrics as M


def test_binary_metrics_match_sklearn_and_hand() -> None:
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.05, 0.95])
    r = M.binary_metrics(y, p)
    assert r["n"] == 6 and r["positives"] == 3 and r["base_rate"] == 0.5
    assert r["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert r["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert r["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert r["log_loss"] == pytest.approx(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    # ECE = Σ n_b/n · |mean_p − frac_pos| over bins
    assert sum(b["count"] for b in r["calibration"]) == 6
    ece = sum(b["count"] / 6 * abs(b["mean_predicted"] - b["fraction_positive"]) for b in r["calibration"])
    assert r["ece"] == pytest.approx(ece)


def test_binary_metrics_one_class_and_empty() -> None:
    r = M.binary_metrics([0, 0], [0.2, 0.3])
    assert r["pr_auc"] is None and r["roc_auc"] is None and r["log_loss"] is not None
    e = M.binary_metrics([], [])
    assert e["n"] == 0 and e["pr_auc"] is None and e["calibration"] == []


def test_alert_recall_respects_budget_with_ties() -> None:
    neg = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    pos = np.array([0.95, 0.9, 0.2])
    a = M.alert_recall(pos, neg, 0.1)  # k = 1 → threshold = 0.9, alert strictly above
    assert a["threshold"] == 0.9 and a["alerted_pos"] == 1 and a["alerted_neg_share"] == 0.0
    b = M.alert_recall(pos, neg, 0.2)  # k = 2 → threshold = 0.1
    assert b["alerted_pos"] == 3 and b["alerted_neg_share"] == pytest.approx(0.2)
    assert M.alert_recall(np.array([]), neg, 0.01)["recall"] is None


def test_multiclass_confusion() -> None:
    r = M.multiclass_metrics(["A", "A", "B"], ["A", "B", "B"], ["A", "B", "C"])
    assert r["accuracy"] == pytest.approx(2 / 3)
    assert r["confusion"]["A"] == {"A": 1, "B": 1, "C": 0}
    assert r["per_class"]["A"]["recall"] == 0.5


def _frame() -> pd.DataFrame:
    t = pd.Timestamp("2026-11-01T10:00:00Z")
    rows = [
        # case c1: first payment stopped (HOLD), second CHALLENGE
        ("p1", "u1", t, "HOLD", 100.0, "fraud", "SAFE_ACCOUNT", "c1", True, "RETAIL"),
        ("p2", "u1", t + pd.Timedelta(hours=1), "CHALLENGE", 300.0, "fraud", "SAFE_ACCOUNT", "c1", True, "RETAIL"),
        # case c2: first payment let through (WARN), second paused
        ("p3", "u2", t, "WARN", 50.0, "fraud", "ROMANCE", "c2", False, "RETAIL"),
        ("p4", "u2", t + pd.Timedelta(days=1), "COOLING_OFF", 550.0, "fraud", "ROMANCE", "c2", False, "RETAIL"),
        # honest
        ("p5", "u3", t, "ALLOW", 10.0, "honest", None, None, False, "RETAIL"),
        ("p6", "u3", t, "CHALLENGE", 10.0, "honest", None, None, False, "RETAIL"),
        ("p7", "u4", t, "COOLING_OFF", 10.0, "honest", None, None, True, "SME"),
        ("p8", "u5", t, "WARN", 10.0, "honest", None, None, None, "SME"),
        # outside the metrics
        ("p9", "u6", t, "HOLD", 10.0, "mule_withdrawal", None, None, False, "RETAIL"),
    ]
    cols = ["payment_id", "customer_id", "requested_at", "decision", "amount_eur", "cls", "scheme", "case_id",
            "vulnerable", "customer_type"]
    return pd.DataFrame(rows, columns=cols)


def test_decision_metrics_by_hand() -> None:
    d = M.decision_metrics(_frame())
    f = d["fraud"]
    assert f["payments"] == 4 and f["amount_eur"] == 1000.0
    assert f["recall_amount"] == pytest.approx((100 + 550) / 1000)  # HOLD + COOLING_OFF
    assert f["challenge_amount_share"] == pytest.approx(300 / 1000)
    assert f["cases"] == 2 and f["recall_cases"] == 0.5  # c1 caught on its first payment, c2 not
    assert d["fraud_by_scheme"]["ROMANCE"]["recall_cases"] == 0.0
    h = d["honest"]
    assert h["payments"] == 4
    assert h["intervention_share"] == 0.5 and h["pause_share"] == 0.25 and h["warn_share"] == 0.25
    assert h["customers"] == 3 and h["customers_intervention_share"] == pytest.approx(2 / 3)
    assert d["honest_vulnerable"]["payments"] == 1 and d["honest_vulnerable"]["pause_share"] == 1.0
    assert d["honest_by_customer_type"]["SME"]["intervention_share"] == 0.5
    assert d["all_payments"]["n"] == 9 and d["all_payments"]["counts"]["HOLD"] == 2


def test_decision_metrics_without_fraud_is_no_data() -> None:
    df = _frame()
    d = M.decision_metrics(df[df["cls"] != "fraud"])
    assert d["fraud"]["status"] == "no data"
    assert d["honest"]["payments"] == 4
