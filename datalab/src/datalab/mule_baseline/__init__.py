"""Baseline model 3 (mule) on a dataset in upload form, until the service's regular pipeline is ready.

Input is only the upload folder files (``transactions``, ``accounts``, ``customers``, ``labels``).
Features carry the names from the ``ACCOUNT_FEATURES`` registry; whatever cannot be computed from postings is NaN.
This is an estimate of "is there a signal in the data", not a service model package: that one is released by
``ti train``.

A sample row is an account at the end of a day on which it had operations (``as_of``).
Features use only postings before ``as_of``. A mule account gives rows with 1 only starting
from the scheme's first posting (``labels.event_time``); its earlier rows are not used.

Split: accounts are divided into train / valid / test by id hash and, at the same time, by time:
train and valid are early ``as_of``, test is late. The model has not seen any test account.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ti.contracts.enums import INCOME_BAND_UPPER_EUR, IncomeBand, SubjectType
from ti.contracts.features import categorical_feature_names, feature_names

__all__ = ["build_features", "train", "NOT_COMPUTED"]

FEATURES = feature_names(SubjectType.ACCOUNT)
CATEGORICAL = categorical_feature_names(SubjectType.ACCOUNT)

# Registry features that are deliberately NaN here, and why.
NOT_COMPUTED: dict[str, str] = {
    "outflow_crypto_share": "no recipient institution type",
    "inflow_remittance_keywords": "no payment purpose",
    "account_age_days": "account opening date in the source is a constant; the feature would become a day counter",
    "reported_fraud_count": "no victim complaints",
    "shared_device_clients": "no devices",
    "hops_to_known_mule": "graph is not built",
    "contact_change_days": "no AccountEvent",
    "age": "KYC is a constant",
    "employment_status": "KYC is a constant",
    "income_band": "KYC is a constant",
    "analyst_dismissed_days": "no dismissed alerts",
}


def build_features(upload_dir: Path, out_path: Path) -> pd.DataFrame:
    """The "account × end of day" table with features and target ``y``. Writes Parquet, returns a DataFrame."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    for name in ("transactions", "accounts", "customers", "labels"):
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet(?)", [str(upload_dir / f"{name}.parquet")])
    con.execute(
        """CREATE TABLE t AS
           SELECT account_id, booking_datetime AS ts, direction AS d, amount_eur AS a, counterparty_iban AS cp,
                  category, balance_after AS bal, split_part(transaction_id, '_', 2)::BIGINT AS rn
           FROM transactions"""
    )
    con.execute("CREATE TABLE fs AS SELECT account_id, cp, d, min(ts) AS first_ts FROM t GROUP BY ALL")
    con.execute(
        "CREATE TABLE snap AS SELECT DISTINCT account_id, date_trunc('day', ts) + INTERVAL 1 DAY AS as_of FROM t"
    )
    con.execute(
        """CREATE TABLE agg AS
           SELECT s.account_id, s.as_of,
                  coalesce(sum(a) FILTER (d = 'CREDIT' AND ts >= as_of - INTERVAL 24 HOUR), 0) AS inflow_24h,
                  coalesce(sum(a) FILTER (d = 'DEBIT' AND ts >= as_of - INTERVAL 24 HOUR), 0) AS outflow_24h,
                  coalesce(sum(a) FILTER (d = 'DEBIT' AND ts >= as_of - INTERVAL 24 HOUR
                                          AND first_ts >= as_of - INTERVAL 24 HOUR), 0) AS outflow_new_24h,
                  coalesce(sum(a) FILTER (d = 'DEBIT' AND ts >= as_of - INTERVAL 24 HOUR
                                          AND category = 'CASH_WITHDRAWAL'), 0) AS cash_24h,
                  count(DISTINCT cp) FILTER (d = 'CREDIT' AND ts >= as_of - INTERVAL 48 HOUR
                                             AND first_ts >= as_of - INTERVAL 48 HOUR) AS new_senders_48h,
                  count(DISTINCT cp) FILTER (d = 'DEBIT' AND ts >= as_of - INTERVAL 24 HOUR
                                             AND first_ts >= as_of - INTERVAL 24 HOUR) AS outflow_new_payees_count,
                  avg((a % 100 = 0)::INT) FILTER (d = 'CREDIT' AND ts >= as_of - INTERVAL 7 DAY) AS inflow_round_share,
                  coalesce(sum(a) FILTER (d = 'CREDIT' AND ts >= as_of - INTERVAL 30 DAY), 0) AS inflow_30d,
                  arg_max(bal, (ts, rn, d)) AS bal_asof,
                  max(ts) FILTER (ts < as_of - INTERVAL 24 HOUR) AS last_before,
                  min(ts) FILTER (ts >= as_of - INTERVAL 24 HOUR) AS first_in
           FROM snap s JOIN t USING (account_id) JOIN fs USING (account_id, cp, d)
           WHERE t.ts < s.as_of
           GROUP BY s.account_id, s.as_of"""
    )
    # dwell_minutes: for each cash-out, the minutes since the nearest preceding inflow.
    con.execute(
        """CREATE TABLE dwell AS
           SELECT s.account_id, s.as_of, median(date_diff('minute', c.ts, o.ts)) AS dwell_minutes
           FROM snap s
           JOIN (SELECT * FROM t WHERE d = 'DEBIT') o
             ON o.account_id = s.account_id AND o.ts < s.as_of AND o.ts >= s.as_of - INTERVAL 24 HOUR
           ASOF JOIN (SELECT account_id, ts FROM t WHERE d = 'CREDIT') c
             ON c.account_id = o.account_id AND o.ts >= c.ts
           WHERE c.ts >= s.as_of - INTERVAL 24 HOUR
           GROUP BY s.account_id, s.as_of"""
    )
    income = INCOME_BAND_UPPER_EUR
    con.register("income", pd.DataFrame([(b.value, income[b]) for b in IncomeBand], columns=["band", "upper"]))
    df = con.execute(
        """WITH lab AS (SELECT subject_id AS account_id, arg_max(label, known_at) AS label,
                               arg_max(event_time, known_at) AS label_event_time
                        FROM labels WHERE subject_type = 'ACCOUNT' GROUP BY subject_id)
           SELECT g.account_id, ac.customer_id, g.as_of, lab.label, lab.label_event_time,
                  g.new_senders_48h::DOUBLE AS new_senders_48h,
                  CASE WHEN g.inflow_24h >= greatest(1000, 0.5 * (g.bal_asof - g.inflow_24h + g.outflow_24h))
                       THEN least(1, g.outflow_new_24h / g.inflow_24h) END AS passthrough_ratio_24h,
                  dw.dwell_minutes::DOUBLE AS dwell_minutes,
                  g.inflow_24h,
                  g.inflow_24h / greatest(g.bal_asof - g.inflow_24h + g.outflow_24h, 1) AS inflow_vs_balance,
                  g.outflow_new_payees_count::DOUBLE AS outflow_new_payees_count,
                  CASE WHEN g.outflow_24h > 0 THEN g.cash_24h / g.outflow_24h END AS cash_withdrawal_share,
                  g.inflow_round_share,
                  date_diff('hour', g.last_before, g.first_in) / 24.0 AS dormant_then_active,
                  g.inflow_30d / i.upper AS turnover_30d_vs_income,
                  cu.customer_type
           FROM agg g JOIN accounts ac USING (account_id) JOIN customers cu USING (customer_id)
           JOIN income i ON i.band = cu.income_band_monthly_eur
           LEFT JOIN dwell dw USING (account_id, as_of) LEFT JOIN lab USING (account_id)
           ORDER BY g.as_of, g.account_id"""
    ).df()
    for name in FEATURES:
        if name not in df.columns:
            df[name] = None if name in CATEGORICAL else np.nan
    df["y"] = np.where(df["label"] == "MULE", 1.0, np.where(df["label"] == "NOT_MULE", 0.0, np.nan))
    df.loc[(df["label"] == "MULE") & (df["as_of"] < df["label_event_time"]), "y"] = np.nan
    df = df[["account_id", "customer_id", "as_of", *FEATURES, "label", "label_event_time", "y"]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def _bucket(account_id: str) -> float:
    return int(hashlib.sha256(account_id.encode()).hexdigest()[:8], 16) / 16**8


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "brier": float(brier_score_loss(y, p)),
    }


def _account_level(test: pd.DataFrame, p: np.ndarray) -> dict[str, Any]:
    """An account is caught if its maximum score is above the threshold at which the given share of honest accounts
    gets an alert."""
    acc = test.assign(p=p).groupby("account_id").agg(p=("p", "max"), y=("y", "max"))
    honest, mules = acc.loc[acc["y"] == 0, "p"], acc.loc[acc["y"] == 1, "p"]
    out: dict[str, Any] = {"accounts": int(len(acc)), "mule_accounts": int(len(mules))}
    for share in (0.001, 0.01, 0.05):
        thr = float(np.quantile(honest, 1 - share))
        out[f"recall_at_{share:g}_honest_alerted"] = float((mules > thr).mean())
    return out


def train(
    features_path: Path,
    out_dir: Path,
    *,
    time_cut_quantile: float = 0.65,
    test_share: float = 0.25,
    valid_share: float = 0.15,
    iterations: int = 600,
    seed: int = 42,
) -> dict[str, Any]:
    """Train CatBoost, calibrate isotonic on valid, evaluate on test. Writes model.cbm and report.json."""
    df = pd.read_parquet(features_path)
    df = df[df["y"].notna()].copy()
    cut = df["as_of"].sort_values().iloc[int(len(df) * time_cut_quantile)]
    bucket = df["account_id"].map(_bucket)
    early = df["as_of"] <= cut
    parts = {
        "train": df[early & (bucket >= test_share + valid_share)],
        "valid": df[early & (bucket >= test_share) & (bucket < test_share + valid_share)],
        "test": df[~early & (bucket < test_share)],
    }

    def pool(part: pd.DataFrame) -> Pool:
        x = part[FEATURES].copy()
        for c in CATEGORICAL:
            x[c] = x[c].fillna("__NA__").astype(str)
        return Pool(x, part["y"].to_numpy(), cat_features=CATEGORICAL)

    model = CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=0.05, loss_function="Logloss", eval_metric="PRAUC",
        random_seed=seed, verbose=False, od_type="Iter", od_wait=80,
    )
    model.fit(pool(parts["train"]), eval_set=pool(parts["valid"]), use_best_model=True)

    raw = {k: model.predict_proba(pool(v))[:, 1] for k, v in parts.items()}
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw["valid"], parts["valid"]["y"])
    cal_test = iso.predict(raw["test"])
    y_test = parts["test"]["y"].to_numpy()

    importance = dict(sorted(zip(FEATURES, model.get_feature_importance().round(2).tolist()), key=lambda kv: -kv[1]))
    report: dict[str, Any] = {
        "features_path": str(features_path),
        "time_cut": str(cut),
        "split": {k: {"rows": int(len(v)), "accounts": int(v["account_id"].nunique()), "positives": int(v["y"].sum())}
                  for k, v in parts.items()},
        "best_iteration": int(model.get_best_iteration() or 0),
        "test_raw": _metrics(y_test, raw["test"]),
        "test_calibrated": _metrics(y_test, cal_test),
        "test_account_level": _account_level(parts["test"], raw["test"]),
        "feature_importance": {k: v for k, v in importance.items() if v > 0},
        "not_computed": NOT_COMPUTED,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_dir / "model.cbm"))
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
