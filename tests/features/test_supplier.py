"""Supplier features (model 1): familiar supplier, new IBAN, known_at, online = offline."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

from ti.contracts import (
    Action,
    Decision,
    DecisionMode,
    FEATURE_SET_VERSION,
    PaymentAction,
    PaymentRequest,
    ReasonCode,
    REASON_CATALOG,
    SubjectType,
    feature_spec,
    read_control_cases,
)
from ti.features import InMemoryOnlineStore, build_online_store
from ti.features.offline import compute_table

from .conftest import DATASET, IBAN_KEY, all_payment_ids, request_from_upload, same_value, ts

SUPPLIER_FEATURES = (
    "supplier_known",
    "supplier_prior_payments_count",
    "supplier_days_since_first_payment",
    "supplier_distinct_ibans_count",
    "iban_new_for_known_supplier",
    "supplier_iban_changed_days_ago",
)
NEW_IBAN = "CY91005001280000000000000999"  # never seen in the sample


@pytest.fixture(scope="module")
def offline() -> pd.DataFrame:
    df, *_ = compute_table(DATASET, SubjectType.PAYMENT)
    return df.set_index("payment_id")


@pytest.fixture(scope="module")
def store() -> InMemoryOnlineStore:
    s = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    assert isinstance(s, InMemoryOnlineStore)
    return s


def _cases() -> dict[str, PaymentRequest]:
    return {c.case_id: c.request for c in read_control_cases(DATASET / "control_cases.json").cases}


def _decision(payment_id: str, action: PaymentAction = PaymentAction.ALLOW) -> Decision:
    return Decision(decision_id=f"dec_{payment_id}", payment_id=payment_id, decision=action, risk_score=0.1,
                    action=Action(type=action), model_version="test", mode=DecisionMode.LIVE)


def _features(ds: Path) -> pd.DataFrame:
    df, *_ = compute_table(ds, SubjectType.PAYMENT)
    return df.set_index("payment_id")


def test_registry_and_reason() -> None:
    assert FEATURE_SET_VERSION == "fs-1.3"
    spec = feature_spec(SubjectType.PAYMENT, "iban_new_for_known_supplier")
    assert spec.reason_code == ReasonCode.SUPPLIER_IBAN_CHANGED and spec.kind.value == "bool"
    assert REASON_CATALOG[ReasonCode.SUPPLIER_IBAN_CHANGED].fallback_ru


def test_offline_values(offline: pd.DataFrame) -> None:
    # pmt_0030: Andreas → Olive Supplies (TIN in the payee directory), preceded by 4 transactions to this supplier
    usual = offline.loc["pmt_0030"]
    assert usual["supplier_known"] == 1.0 and usual["supplier_prior_payments_count"] == 4.0
    assert usual["supplier_distinct_ibans_count"] == 1.0 and usual["iban_new_for_known_supplier"] == 0.0
    assert math.isnan(usual["supplier_iban_changed_days_ago"])
    assert usual["supplier_days_since_first_payment"] == pytest.approx(70.0)
    # pmt_0032: same supplier (TIN in the order), new IBAN
    new = offline.loc["pmt_0032"]
    assert new["supplier_known"] == 1.0 and new["iban_new_for_known_supplier"] == 1.0
    assert new["supplier_prior_payments_count"] == 5.0 and new["supplier_distinct_ibans_count"] == 1.0
    assert new["payee_is_new"] == 1.0
    # Unknown supplier: 0, not NaN (there is a key, no history); days since the first payment is NaN
    first = offline.loc["pmt_0001"]
    assert first["supplier_known"] == 0.0 and first["supplier_prior_payments_count"] == 0.0
    assert first["iban_new_for_known_supplier"] == 0.0 and math.isnan(first["supplier_days_since_first_payment"])


@pytest.mark.parametrize("payment_id", all_payment_ids())
def test_online_matches_offline(store: InMemoryOnlineStore, offline: pd.DataFrame, payment_id: str) -> None:
    snap = store.snapshot(request_from_upload(payment_id))
    row = offline.loc[payment_id]
    assert {f: (snap.features[f], row[f]) for f in SUPPLIER_FEATURES if not same_value(snap.features[f], row[f])} == {}


def test_online_as_of_matches_offline(offline: pd.DataFrame) -> None:
    """The store at the moment of a payment to a new IBAN gives the same features as the offline row."""
    req = request_from_upload("pmt_0032")
    early = build_online_store(DATASET, iban_hash_key=IBAN_KEY, as_of=req.requested_at)
    snap = early.snapshot(req)
    assert all(same_value(snap.features[f], offline.loc["pmt_0032", f]) for f in SUPPLIER_FEATURES)


def test_control_cases(store: InMemoryOnlineStore) -> None:
    cases = _cases()
    # No identifiers in the request: supplier recognised by directory TIN (its IBAN) and by name (new IBAN)
    usual = store.snapshot(cases["andreas_usual_supplier"]).features
    assert usual["supplier_known"] == 1.0 and usual["iban_new_for_known_supplier"] == 0.0
    new = store.snapshot(cases["andreas_new_iban"]).features
    assert new["supplier_known"] == 1.0 and new["iban_new_for_known_supplier"] == 1.0
    # by this moment Olive has two IBANs: the old one and the executed pmt_0032
    assert new["supplier_distinct_ibans_count"] == 2.0
    # the newest of the past IBANs: first payment pmt_0032 (12.11 09:00)
    since_change = cases["andreas_new_iban"].requested_at - ts("2026-11-12T09:00:00Z")
    assert new["supplier_iban_changed_days_ago"] == pytest.approx(since_change.total_seconds() / 86400)


def test_name_fallback_and_normalization(store: InMemoryOnlineStore) -> None:
    """Nicosia Logistics without identifiers: the key is the name without legal form, case and spaces."""
    base = request_from_upload("pmt_0031")
    req = base.model_copy(update={"payment_id": "t_nicosia", "creditor_iban": NEW_IBAN,
                                  "creditor_name": "NICOSIA  logistics LTD."})
    f = store.snapshot(req).features
    assert f["supplier_known"] == 1.0 and f["iban_new_for_known_supplier"] == 1.0
    assert f["supplier_prior_payments_count"] == 4.0


def test_vat_with_spaces_matches(store: InMemoryOnlineStore) -> None:
    """VAT written with spaces in the directory; unspaced and under another name in the request: same supplier."""
    base = request_from_upload("pmt_0031")
    req = base.model_copy(update={"payment_id": "t_vat", "creditor_iban": NEW_IBAN,
                                  "creditor_name": "LP Packaging Cyprus", "supplier_vat": "cy10047733k"})
    f = store.snapshot(req).features
    assert f["supplier_known"] == 1.0 and f["iban_new_for_known_supplier"] == 1.0


def test_other_tin_same_name_is_other_supplier(store: InMemoryOnlineStore) -> None:
    """Both sides have identifiers and they differ: a different supplier, the name does not help."""
    base = request_from_upload("pmt_0030")
    req = base.model_copy(update={"payment_id": "t_tin", "creditor_iban": NEW_IBAN, "supplier_tin": "CY99999999Z"})
    f = store.snapshot(req).features
    assert f["supplier_known"] == 0.0 and f["iban_new_for_known_supplier"] == 0.0


def test_no_supplier_key_is_nan(store: InMemoryOnlineStore) -> None:
    """No identifiers, no name (only a legal form), payee not in the directory → NaN, not 0."""
    base = request_from_upload("pmt_0030")
    req = base.model_copy(update={"payment_id": "t_nokey", "creditor_iban": NEW_IBAN, "creditor_name": "Ltd"})
    f = store.snapshot(req).features
    assert all(math.isnan(f[name]) for name in SUPPLIER_FEATURES)


def test_late_known_payment_not_counted(dataset_copy: Callable[..., Path], offline: pd.DataFrame) -> None:
    """pmt_0030 became known after pmt_0032, so it is not part of its features (known_at)."""
    def late(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[df["payment_id"] == "pmt_0030", "known_at"] = ts("2026-11-20T00:00:00Z")
        return df

    ds = dataset_copy({"payments": late})
    row = _features(ds).loc["pmt_0032"]
    assert row["supplier_prior_payments_count"] == offline.loc["pmt_0032", "supplier_prior_payments_count"] - 1
    req = request_from_upload("pmt_0032")
    snap = build_online_store(ds, iban_hash_key=IBAN_KEY, as_of=req.requested_at).snapshot(req)
    assert all(same_value(snap.features[f], row[f]) for f in SUPPLIER_FEATURES)


def test_only_executed_payments_count(dataset_copy: Callable[..., Path], offline: pd.DataFrame) -> None:
    """An IBAN is familiar only after an executed payment: a HELD order does not count."""
    def held(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[df["payment_id"] == "pmt_0032", "outcome"] = "HELD"
        return df

    ds = dataset_copy({"payments": held})
    feats = _features(ds)
    assert feats.loc["pmt_0032", "supplier_known"] == 1.0  # the payment itself is still counted
    store = build_online_store(ds, iban_hash_key=IBAN_KEY)
    f = store.snapshot(_cases()["andreas_new_iban"]).features
    assert f["supplier_distinct_ibans_count"] == 1.0 and math.isnan(f["supplier_iban_changed_days_ago"])
    # The same IBAN as the held pmt_0032 is still new for the supplier
    again = request_from_upload("pmt_0032").model_copy(
        update={"payment_id": "t_again", "requested_at": _cases()["andreas_new_iban"].requested_at})
    assert store.snapshot(again).features["iban_new_for_known_supplier"] == 1.0


def test_online_history_after_decisions() -> None:
    """ALLOW makes the IBAN familiar at once; CHALLENGE only after confirm_execution."""
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = _cases()["andreas_new_iban"]
    assert store.snapshot(first).features["iban_new_for_known_supplier"] == 1.0

    held = first.model_copy(update={"payment_id": "t_held"})
    store.record_decision(held, _decision("t_held", PaymentAction.CHALLENGE))
    later = first.model_copy(update={"payment_id": "t_later", "requested_at": first.requested_at + timedelta(hours=1)})
    assert store.snapshot(later).features["iban_new_for_known_supplier"] == 1.0
    store.confirm_execution("t_held", executed_at=first.requested_at + timedelta(minutes=30))
    f = store.snapshot(later).features
    assert f["iban_new_for_known_supplier"] == 0.0 and f["supplier_distinct_ibans_count"] == 3.0
    assert f["supplier_iban_changed_days_ago"] == pytest.approx(1 / 24)


def test_b2b_payments_without_device_and_session(dataset_copy: Callable[..., Path]) -> None:
    """B2B: payments has no device_id or session_id; device and session features are NaN, the rest are computed."""
    ds = dataset_copy({"payments": lambda df: df.drop(columns=["device_id", "session_id"])})
    feats = _features(ds)
    for f in ("device_age_hours", "device_is_trusted", "minutes_since_login", "on_active_call", "payee_added_in_session"):
        assert feats[f].map(lambda v: isinstance(v, float) and math.isnan(v)).all(), f
    assert feats["device_platform"].isna().all()
    assert feats.loc["pmt_0032", "iban_new_for_known_supplier"] == 1.0
