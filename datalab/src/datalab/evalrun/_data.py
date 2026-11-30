"""Test set: /v1/serving/decisions requests from the upload form, customer attributes, labels, synthetic truth."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from ti.contracts import LabelRow, PaymentRequest, SubjectType, effective_labels, read_labels

SESSION_FIELDS = [
    "login_at", "payee_added_in_session", "iban_pasted", "limit_changed_in_session", "password_reset_last_7d",
    "on_active_call", "remote_access_active", "screen_sharing_active", "ip_country", "vpn_or_proxy",
    "session_duration_s", "amount_pasted",
]
REQUEST_FIELDS = [
    "payment_id", "customer_id", "debtor_account_id", "amount", "currency", "creditor_iban", "creditor_name",
    "creditor_bic", "remittance_info", "payment_type", "vop_result", "vop_overridden", "channel", "device_id",
    "requested_at", "mode", "bank_fraud_score",
]
# Payment class from the effective label (data-spec.md, "Labels"): only fraud and honest count in recall and FPR.
PAYMENT_CLASS = {"FRAUD": "fraud", "HONEST": "honest", "FRAUD_OTHER": "mule_withdrawal",
                 "PROBABLE_FRAUD": "probable_fraud"}


def read_entity(upload_dir: Path, entity: str) -> pd.DataFrame:
    """An upload-form entity (Parquet; CSV if there is no Parquet). No file means an empty table."""
    p = Path(upload_dir) / f"{entity}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    c = Path(upload_dir) / f"{entity}.csv"
    if c.exists():
        return pd.read_csv(c)
    return pd.DataFrame()


def _latest(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """The latest row by known_at per key."""
    if df.empty:
        return df
    if "known_at" in df.columns:
        df = df.sort_values("known_at", kind="stable")
    return df.drop_duplicates(key, keep="last")


def _py(v: Any) -> Any:
    """pandas value → JSON-compatible (missing → None)."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, pd.Timestamp):
        return v.tz_convert("UTC").isoformat() if v.tzinfo else v.tz_localize("UTC").isoformat()
    if hasattr(v, "item"):
        return v.item()
    return v


def build_requests(upload_dir: Path, eval_from: datetime | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """A PaymentRequest for each payment (session taken from sessions by session_id), in requested_at order.

    A payment from which no valid request can be built (no session, a required field missing)
    is skipped; the reasons are counted in ``skipped``.
    """
    pay = read_entity(upload_dir, "payments")
    skipped: dict[str, int] = {}
    if pay.empty:
        return [], skipped
    pay = _latest(pay, "payment_id")
    pay["requested_at"] = pd.to_datetime(pay["requested_at"], utc=True)
    if eval_from is not None:
        before = int((pay["requested_at"] < pd.Timestamp(eval_from)).sum())
        if before:
            skipped["before_eval_from"] = before
        pay = pay[pay["requested_at"] >= pd.Timestamp(eval_from)]
    pay = pay.sort_values(["requested_at", "payment_id"], kind="stable")
    ses = _latest(read_entity(upload_dir, "sessions"), "session_id")
    ses_map: dict[str, dict[str, Any]] = {}
    if not ses.empty:
        cols = ["session_id", *[c for c in SESSION_FIELDS if c in ses.columns]]
        for row in ses[cols].to_dict("records"):
            ses_map[str(row["session_id"])] = {k: _py(v) for k, v in row.items()}
    out: list[dict[str, Any]] = []
    for row in pay.to_dict("records"):
        sid = _py(row.get("session_id"))
        if sid is None or str(sid) not in ses_map:
            skipped["no_session"] = skipped.get("no_session", 0) + 1
            continue
        body = {k: _py(row.get(k)) for k in REQUEST_FIELDS if k in row}
        body["session"] = ses_map[str(sid)]
        try:
            req = PaymentRequest.model_validate(body)
        except ValidationError as exc:
            key = "invalid:" + ",".join(sorted({str(e["loc"][0]) for e in exc.errors()}))
            skipped[key] = skipped.get(key, 0) + 1
            continue
        out.append(req.model_dump(mode="json", exclude_none=True))
    return out, skipped


def customer_attributes(upload_dir: Path) -> pd.DataFrame:
    """customer_id → customer_type, vulnerable (age 70+ or ENHANCED; unknown → None)."""
    c = _latest(read_entity(upload_dir, "customers"), "customer_id")
    if c.empty:
        return pd.DataFrame(columns=["customer_id", "customer_type", "vulnerable"])
    age = pd.to_numeric(c["age"], errors="coerce") if "age" in c.columns else pd.Series(float("nan"), index=c.index)
    mode = c["protection_mode"].astype(object) if "protection_mode" in c.columns else pd.Series(None, index=c.index)
    vul = []
    for a, m in zip(age, mode):
        known = pd.notna(a) or pd.notna(m)
        vul.append(bool((pd.notna(a) and a >= 70) or m == "ENHANCED") if known else None)
    return pd.DataFrame({"customer_id": c["customer_id"].astype(str),
                         "customer_type": c["customer_type"].astype(object) if "customer_type" in c.columns else None,
                         "vulnerable": vul})


def dataset_labels(dataset_dir: Path) -> list[LabelRow]:
    p = Path(dataset_dir) / "labels.parquet"
    return read_labels(p) if p.exists() else []


def payment_label_frame(rows: list[LabelRow]) -> pd.DataFrame:
    """The payment's effective label (the latest known_at): label, cls, scheme, case_id, source."""
    eff = effective_labels(rows)
    recs = [
        {"payment_id": r.subject_id, "label": str(r.label), "scheme": r.scam_type.value if r.scam_type else None,
         "case_id": r.case_id, "label_source": r.source.value}
        for (st, _), r in eff.items() if st == SubjectType.PAYMENT
    ]
    df = pd.DataFrame(recs, columns=["payment_id", "label", "scheme", "case_id", "label_source"])
    df["cls"] = df["label"].map(PAYMENT_CLASS).fillna(df["label"].str.lower())
    return df


def truth_frame(upload_dir: Path) -> pd.DataFrame | None:
    """Synthetic truth: transactions.fraud_label via payments.transaction_id.

    None if the set has no fraud_label or no payment is linked to a posting.
    """
    tx = read_entity(upload_dir, "transactions")
    pay = read_entity(upload_dir, "payments")
    if tx.empty or pay.empty or "fraud_label" not in tx.columns or "transaction_id" not in pay.columns:
        return None
    tx = _latest(tx[["transaction_id", "fraud_label", *(["known_at"] if "known_at" in tx.columns else [])]], "transaction_id")
    m = pay[["payment_id", "transaction_id"]].dropna().merge(tx, on="transaction_id", how="inner")
    m = m[m["fraud_label"].notna()]
    if m.empty:
        return None
    fl = m["fraud_label"].astype(str)
    return pd.DataFrame({
        "payment_id": m["payment_id"].astype(str),
        "truth_label": fl,
        "truth_cls": fl.map(lambda v: "honest" if v == "LEGIT" else ("fraud" if v.startswith("FRAUD_") else v.lower())),
        "truth_scheme": fl.map(lambda v: v.removeprefix("FRAUD_") if v.startswith("FRAUD_") else None),
    })
