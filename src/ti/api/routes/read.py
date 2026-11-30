"""Reads for the dashboard and the operator screen (read key or higher). Responses contain no plain IBANs:
journal requests carry the IBAN hash (old records with a plain IBAN are hashed on output), the account graph
uses IBAN hashes and account_id."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Iterable, Literal

import pandas as pd
from fastapi import APIRouter, Query

from ti import mule
from ti.api import pipeline
from ti.api.deps import MODEL_VERSION, ApiError, ReadSvc, check_id
from ti.contracts import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    DecisionEventType,
    DecisionLogQuery,
    DecisionMode,
    DecisionRecord,
    MuleAlertStatus,
    PaymentAction,
    SubjectType,
    paths,
    read_training_report,
    redact_decision_record,
)

router = APIRouter()

Limit = Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)]
ACCOUNT_ID = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")
DECISION_ID = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")
FRAUD_LABELS = {"FRAUD", "PROBABLE_FRAUD"}
MAX_SCAN = 200_000
"""Maximum number of journal records that /v1/monitoring/timeseries reads per request."""


def _aware(t: datetime | None) -> datetime | None:
    return None if t is None else pipeline.to_aware(t)


def record_view(rec: DecisionRecord, key: bytes, *, include_features: bool = False) -> dict[str, Any]:
    out = redact_decision_record(rec, key).model_dump(mode="json")
    req = out.get("request") or {}
    req.pop("creditor_iban", None)
    if not include_features:
        out.pop("features", None)
    return out


# ---------------------------------------------------------------------------
# Decision journal
# ---------------------------------------------------------------------------


@router.get("/v1/serving/decisions", tags=["serving-decisions"])
def list_decisions(
    svc: ReadSvc,
    since: datetime | None = None,
    until: datetime | None = None,
    event_type: DecisionEventType | None = None,
    decision: PaymentAction | None = None,
    applied_action: PaymentAction | None = None,
    mode: DecisionMode | None = None,
    customer_id: str | None = None,
    payment_id: str | None = None,
    segment: str | None = None,
    degraded: bool | None = None,
    descending: bool = True,
    include_features: bool = False,
    cursor: str | None = None,
    limit: Limit = DEFAULT_PAGE_LIMIT,
) -> dict[str, Any]:
    """Journal records matching the filters (combined with AND), newest first by default; ``next_cursor`` is the next page.
    Feature vectors are included only with ``include_features=true``."""
    q = DecisionLogQuery(since=_aware(since), until=_aware(until), event_type=event_type, decision=decision,
                         applied_action=applied_action, mode=mode, customer_id=customer_id, payment_id=payment_id,
                         segment=segment, degraded=degraded, descending=descending)
    page = svc.storage.decisions.query(q, cursor=cursor, limit=limit)
    key = svc.settings.iban_hash_key
    return {"items": [record_view(r, key, include_features=include_features) for r in page.items],
            "next_cursor": page.next_cursor}


@router.get("/v1/serving/decisions/{decision_id}", tags=["serving-decisions"])
def get_decision(decision_id: str, svc: ReadSvc, include_features: bool = True) -> dict[str, Any]:
    """Latest record of the decision (with the customer's answers, if any)."""
    check_id(decision_id, DECISION_ID, "decision_id")
    rec = svc.storage.decisions.get(decision_id)
    if rec is None:
        raise ApiError(404, "not_found", f"decision {decision_id} is not in the journal")
    return record_view(rec, svc.settings.iban_hash_key, include_features=include_features)


# ---------------------------------------------------------------------------
# Mule alerts
# ---------------------------------------------------------------------------


@router.get("/v1/serving/mule-alerts", tags=["serving-mule-alerts"])
def list_mule_alerts(
    svc: ReadSvc,
    status: MuleAlertStatus | None = None,
    account_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    min_score: Annotated[float | None, Query(ge=0, le=1)] = None,
    cursor: Annotated[str | None, Query(pattern=r"^\d{1,9}$")] = None,
    limit: Limit = DEFAULT_PAGE_LIMIT,
) -> dict[str, Any]:
    """Alerts, newest first. The status takes labels after the alert into account (NOT_MULE → DISMISSED, MULE → CONFIRMED)."""
    alerts = pipeline.effective_alerts(mule.read_alerts(paths.mule_alerts_path(svc.settings.data_root)),
                                       pipeline.all_labels(svc.settings))
    s, u = _aware(since), _aware(until)
    sel = [a for a in alerts
           if (status is None or a.status == status)
           and (account_id is None or a.account_id == account_id)
           and (s is None or a.created_at >= s) and (u is None or a.created_at < u)
           and (min_score is None or a.mule_score >= min_score)]
    sel.sort(key=lambda a: (a.created_at, a.alert_id), reverse=True)
    start = int(cursor or 0)
    chunk = sel[start:start + limit]
    nxt = str(start + limit) if start + limit < len(sel) else None
    return {"items": [a.model_dump(mode="json") for a in chunk], "next_cursor": nxt, "total": len(sel)}


# ---------------------------------------------------------------------------
# Account graph
# ---------------------------------------------------------------------------


def _read(ds_dir: Any, entity: str, columns: list[str]) -> pd.DataFrame:
    f = ds_dir / f"{entity}.parquet"
    if not f.exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_parquet(f)
    for c in columns:
        if c not in df.columns:
            df[c] = None
    return df[columns]


def _in_period(df: pd.DataFrame, col: str, since: datetime | None, until: datetime | None) -> pd.DataFrame:
    if df.empty or (since is None and until is None):
        return df
    t = pd.to_datetime(df[col], utc=True)
    keep = pd.Series(True, index=df.index)
    if since is not None:
        keep &= t >= since
    if until is not None:
        keep &= t < until
    return df[keep]


def _iso(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NaT:
        return None
    return pd.Timestamp(v).tz_convert("UTC").isoformat() if pd.Timestamp(v).tzinfo else pd.Timestamp(v).isoformat()


def _edges(df: pd.DataFrame, key: str, amount: str, time: str, account_of: dict[str, str],
           limit: int, extra: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Group links by counterparty: count, EUR amount, first and last date; top by amount."""
    if df.empty:
        return []
    df = df[df[key].notna()]
    out = []
    for k, g in df.groupby(key, sort=False):
        t = pd.to_datetime(g[time], utc=True)
        row = {key: str(k), "count": int(len(g)), "amount_eur": round(float(pd.to_numeric(g[amount]).fillna(0).sum()), 2),
               "first_at": _iso(t.min()), "last_at": _iso(t.max())}
        if key.endswith("iban_hash"):
            row["account_id"] = account_of.get(str(k))
        for c in extra:
            vals = sorted({str(v) for v in g[c].dropna()})
            row[c] = vals[:20]
        out.append(row)
    out.sort(key=lambda r: (-r["amount_eur"], -r["count"], r[key]))
    return out[:limit]


@router.get("/v1/serving/accounts/{account_id}/graph", tags=["serving-accounts"])
def account_graph(
    account_id: str,
    svc: ReadSvc,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> dict[str, Any]:
    """Links of the account in the current dataset: senders (incoming postings and BoC customer orders
    to its IBAN), recipients (outgoing), devices the owner shares with other customers.
    Counterparties are given as an IBAN hash (plus account_id if it is a BoC account); each list holds at most ``limit``
    links with the largest amounts."""
    check_id(account_id, ACCOUNT_ID, "account_id")
    ds = pipeline.serving_dataset_id(svc.settings)  # decision engine history: SERVING
    if ds is None:
        raise ApiError(404, "not_found", "engine history is empty: no SERVING dataset versions")
    ds_dir = paths.dataset_dir(ds, svc.settings.data_root)
    accounts = _read(ds_dir, "accounts", ["account_id", "customer_id", "iban_hash"])
    acc = accounts[accounts["account_id"] == account_id]
    if acc.empty:
        raise ApiError(404, "not_found", f"account {account_id} is not in the current dataset {ds}")
    customer_id = str(acc.iloc[-1]["customer_id"])
    iban_hash = acc.iloc[-1]["iban_hash"]
    account_of = {str(h): str(a) for h, a in zip(accounts["iban_hash"], accounts["account_id"]) if h is not None}
    s, u = _aware(since), _aware(until)

    tx = _in_period(_read(ds_dir, "transactions", ["account_id", "direction", "amount_eur", "counterparty_iban_hash",
                                                   "booking_datetime"]), "booking_datetime", s, u)
    tx = tx[tx["account_id"] == account_id]
    pay = _in_period(_read(ds_dir, "payments", ["payment_id", "customer_id", "debtor_account_id", "amount_eur",
                                                "creditor_iban_hash", "requested_at", "outcome"]), "requested_at", s, u)
    incoming_pay = pay[(pay["creditor_iban_hash"] == iban_hash) & (pay["debtor_account_id"] != account_id)]
    outgoing_pay = pay[pay["debtor_account_id"] == account_id]

    senders = _edges(tx[tx["direction"] == "CREDIT"], "counterparty_iban_hash", "amount_eur", "booking_datetime",
                     account_of, limit)
    internal_senders = _edges(incoming_pay, "debtor_account_id", "amount_eur", "requested_at", account_of, limit,
                              extra=("customer_id",))
    receivers = _edges(tx[tx["direction"] == "DEBIT"], "counterparty_iban_hash", "amount_eur", "booking_datetime",
                       account_of, limit)
    payment_receivers = _edges(outgoing_pay, "creditor_iban_hash", "amount_eur", "requested_at", account_of, limit)

    devices = _read(ds_dir, "devices", ["device_id", "customer_id", "first_seen_at"])
    own = set(devices.loc[devices["customer_id"] == customer_id, "device_id"].dropna())
    shared = []
    for dev in sorted(own):
        others = sorted({str(c) for c in devices.loc[devices["device_id"] == dev, "customer_id"].dropna()} - {customer_id})
        if others:
            shared.append({"device_id": dev, "other_customers": others[:50], "other_count": len(others)})
    shared.sort(key=lambda d: (-d["other_count"], d["device_id"]))

    return {
        "account_id": account_id,
        "customer_id": customer_id,
        "iban_hash": iban_hash,
        "dataset_id": ds,
        "senders": senders,
        "internal_senders": internal_senders,
        "receivers": receivers,
        "payment_receivers": payment_receivers,
        "shared_devices": shared[:limit],
    }


# ---------------------------------------------------------------------------
# Model report
# ---------------------------------------------------------------------------


@router.get("/v1/training/models/{version}/report", tags=["training-models"])
def model_report(version: str, svc: ReadSvc) -> dict[str, Any]:
    check_id(version, MODEL_VERSION, "version")
    pkg = paths.model_package_dir(version, svc.settings.data_root)
    if not pkg.exists():
        raise ApiError(404, "not_found", f"model package {version} does not exist")
    return pipeline.dump(read_training_report(pkg))


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------


def _bucket(t: datetime, by: str) -> datetime:
    t = t.astimezone(timezone.utc)
    return t.replace(minute=0, second=0, microsecond=0) if by == "hour" else t.replace(
        hour=0, minute=0, second=0, microsecond=0)


@router.get("/v1/monitoring/timeseries", tags=["monitoring"])
def timeseries(
    svc: ReadSvc,
    since: datetime | None = None,
    until: datetime | None = None,
    bucket: Literal["day", "hour"] = "day",
    mode: DecisionMode | None = None,
    segment: str | None = None,
) -> dict[str, Any]:
    """Decisions by action, euros saved and friction per day or per hour (UTC). Default: 30 days.

    The decision is taken in its latest state (with the customer's answers). ``stopped``: applied_action at least
    CHALLENGE; ``saved_eur``: total of stopped payments labelled FRAUD/PROBABLE_FRAUD;
    ``would_save_eur``: the same by ``decision`` (what the service decided, including in SHADOW);
    ``friction_rate``: share of stopped payments among payments without a fraud label.
    """
    u = _aware(until) or datetime.now(timezone.utc)
    s = _aware(since) or (u - timedelta(days=30))
    if s >= u:
        raise ApiError(400, "bad_request", "since must be earlier than until")
    q = DecisionLogQuery(since=s, until=u, mode=mode, segment=segment)
    latest: dict[str, DecisionRecord] = {}
    cursor: str | None = None
    scanned = 0
    while True:
        page = svc.storage.decisions.query(q, cursor=cursor, limit=MAX_PAGE_LIMIT)
        for r in page.items:
            prev = latest.get(r.decision_id)
            if prev is None or r.created_at >= prev.created_at:
                # decision time is the first record; state is the last one
                latest[r.decision_id] = r if prev is None else r.model_copy(update={"created_at": prev.created_at})
        scanned += len(page.items)
        if page.next_cursor is None or scanned >= MAX_SCAN:
            break
        cursor = page.next_cursor

    fraud_payments = {lab.subject_id for lab in pipeline.all_labels(svc.settings)
                      if lab.subject_type == SubjectType.PAYMENT and str(lab.label) in FRAUD_LABELS}
    stop = PaymentAction.CHALLENGE
    acc: dict[datetime, dict[str, Any]] = defaultdict(lambda: {
        "total": 0, "by_decision": defaultdict(int), "by_applied_action": defaultdict(int), "stopped": 0,
        "stopped_eur": 0.0, "saved_eur": 0.0, "would_save_eur": 0.0, "honest_total": 0, "honest_stopped": 0,
        "degraded": 0})
    for r in latest.values():
        b = acc[_bucket(r.created_at, bucket)]
        d, a = PaymentAction(r.decision.decision), PaymentAction(r.decision.applied_action)
        eur = float(r.facts.amount_eur) if r.facts is not None else 0.0
        fraud = r.payment_id in fraud_payments
        b["total"] += 1
        b["by_decision"][d.value] += 1
        b["by_applied_action"][a.value] += 1
        b["degraded"] += int(bool(r.degraded))
        if a.at_least(stop):
            b["stopped"] += 1
            b["stopped_eur"] += eur
            if fraud:
                b["saved_eur"] += eur
        if fraud and d.at_least(stop):
            b["would_save_eur"] += eur
        if not fraud:
            b["honest_total"] += 1
            b["honest_stopped"] += int(a.at_least(stop))
    points = []
    for t in sorted(acc):
        b = acc[t]
        points.append({
            "t": t.isoformat(), "total": b["total"], "by_decision": dict(b["by_decision"]),
            "by_applied_action": dict(b["by_applied_action"]), "stopped": b["stopped"],
            "stopped_eur": round(b["stopped_eur"], 2), "saved_eur": round(b["saved_eur"], 2),
            "would_save_eur": round(b["would_save_eur"], 2), "degraded": b["degraded"],
            "friction_rate": round(b["honest_stopped"] / b["honest_total"], 4) if b["honest_total"] else None,
        })
    return {"since": s.isoformat(), "until": u.isoformat(), "bucket": bucket, "points": points,
            "truncated": scanned >= MAX_SCAN}
