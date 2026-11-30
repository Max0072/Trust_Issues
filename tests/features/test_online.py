"""InMemoryOnlineStore: parity with the offline table and updates."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from ti.contracts import (
    Action,
    ContractMismatch,
    Decision,
    DecisionMode,
    FEATURE_SET_VERSION,
    LabelRow,
    OnlineStore,
    PaymentAction,
    SubjectType,
    feature_names,
    read_control_cases,
)
from ti.features import InMemoryOnlineStore, build_feature_table, build_online_store
from ti.features.offline import compute_table

from .conftest import DATASET, IBAN_KEY, all_payment_ids, request_from_upload, same_value


@pytest.fixture(scope="module")
def store() -> InMemoryOnlineStore:
    s = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    assert isinstance(s, InMemoryOnlineStore)
    return s


@pytest.fixture(scope="module")
def offline() -> pd.DataFrame:
    df, *_ = compute_table(DATASET, SubjectType.PAYMENT)
    return df.set_index("payment_id")


def _decision(payment_id: str) -> Decision:
    return Decision(
        decision_id=f"dec_{payment_id}",
        payment_id=payment_id,
        decision=PaymentAction.ALLOW,
        risk_score=0.1,
        action=Action(type=PaymentAction.ALLOW),
        model_version="test",
        mode=DecisionMode.LIVE,
    )


def test_protocol(store: InMemoryOnlineStore) -> None:
    assert isinstance(store, OnlineStore)
    assert store.feature_set_version == FEATURE_SET_VERSION


@pytest.mark.parametrize("payment_id", all_payment_ids())
def test_parity_with_feature_table(store: InMemoryOnlineStore, offline: pd.DataFrame, payment_id: str) -> None:
    """The online vector of a sample payment matches its feature table row."""
    snap = store.snapshot(request_from_upload(payment_id))
    row = offline.loc[payment_id]
    diff = {
        f: (snap.features[f], row[f])
        for f in feature_names(SubjectType.PAYMENT)
        if not same_value(snap.features[f], row[f])
    }
    assert diff == {}
    facts = snap.facts.model_dump(mode="json")
    fact_diff = {k: (v, row["fact_" + k]) for k, v in facts.items() if not same_value(v, row["fact_" + k])}
    assert fact_diff == {}
    assert list(snap.features) == feature_names(SubjectType.PAYMENT)
    assert not snap.missing


def test_control_cases_facts(store: InMemoryOnlineStore) -> None:
    cases = {c.case_id: c for c in read_control_cases(DATASET / "control_cases.json").cases}
    maria = store.snapshot(cases["maria_safe_account"].request)
    assert maria.facts.payee_is_internal and maria.facts.payee_account_id == "acc_student_mule"
    assert maria.features["payee_is_new"] == 1.0
    assert maria.features["on_active_call"] == 1.0
    assert maria.features["savings_moved_7d"] == 45000.0
    assert maria.features["device_is_trusted"] == 0.0  # new device
    assert maria.facts.amount_eur == 48000.0
    usual = store.snapshot(cases["andreas_usual_supplier"].request)
    assert usual.features["payee_is_new"] == 0.0 and usual.facts.payee_established
    assert usual.facts.customer_type.value == "RETAIL"  # self-employed, as in data-spec.md
    new = store.snapshot(cases["andreas_new_iban"].request)
    assert new.features["payee_is_new"] == 1.0 and not new.facts.payee_established


def test_unknown_device_and_customer_degrade(store: InMemoryOnlineStore) -> None:
    req = request_from_upload("pmt_0030").model_copy(update={"device_id": "dev_unknown"})
    snap = store.snapshot(req)
    assert "device" in snap.missing
    assert math.isnan(snap.features["device_age_hours"]) and snap.features["device_platform"] is None
    req2 = req.model_copy(update={"customer_id": "cust_nobody", "debtor_account_id": "acc_nobody"})
    snap2 = store.snapshot(req2)
    assert {"customer", "debtor_account", "device"} <= set(snap2.missing)
    assert math.isnan(snap2.features["age"]) and snap2.features["customer_type"] is None
    assert snap2.facts.customer_type.value == "RETAIL"  # the fact is required: default value


def test_wrong_iban_key_rejected() -> None:
    with pytest.raises(ContractMismatch):
        build_online_store(DATASET, iban_hash_key=b"other-key")


def test_record_decision_updates_history() -> None:
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = read_control_cases(DATASET / "control_cases.json").cases[2].request  # Andreas's new IBAN
    s1 = store.snapshot(first)
    assert s1.features["payee_is_new"] == 1.0 and s1.features["count_to_new_payees_24h"] == 1.0
    store.record_decision(first, _decision(first.payment_id))
    store.record_decision(first, _decision(first.payment_id))  # a repeat does not duplicate
    second = first.model_copy(
        update={"payment_id": "cc_andreas_new_2", "requested_at": first.requested_at + timedelta(hours=1)}
    )
    s2 = store.snapshot(second)
    assert s2.features["payee_is_new"] == 0.0
    assert s2.features["payee_prior_payments_60d"] == 1.0
    assert s2.features["count_to_new_payees_24h"] == 1.0  # the same new payee counts once
    assert s2.features["amount_to_new_payees_24h"] == pytest.approx(2 * first.amount)
    assert s2.features["n_payments_180d"] == s1.features["n_payments_180d"] + 1
    assert s2.features["payee_boc_senders_30d"] == 1.0
    # A time before the recorded payment does not see it.
    early = first.model_copy(update={"payment_id": "cc_early", "requested_at": first.requested_at - timedelta(hours=1)})
    assert store.snapshot(early).features["payee_is_new"] == 1.0


def test_mule_scores_and_labels() -> None:
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    req = read_control_cases(DATASET / "control_cases.json").cases[0].request  # Maria → student
    assert math.isnan(store.snapshot(req).features["payee_mule_score"])
    store.load_mule_scores({"acc_student_mule": 0.91, "acc_maria_cur": 0.02})
    snap = store.snapshot(req)
    assert snap.features["payee_mule_score"] == pytest.approx(0.91)
    assert snap.facts.payee_mule_score == pytest.approx(0.91)
    assert snap.features["sender_mule_score"] == pytest.approx(0.02)
    assert not snap.facts.payee_on_watchlist
    t = req.requested_at
    store.add_labels(
        [
            LabelRow(
                subject_type=SubjectType.ACCOUNT,
                subject_id="acc_student_mule",
                label="MULE",
                event_time=t - timedelta(days=2),
                known_at=t + timedelta(hours=1),  # becomes known after the request time
                source="AML",
            )
        ]
    )
    assert not store.snapshot(req).facts.payee_on_watchlist
    later = req.model_copy(update={"payment_id": "cc_later", "requested_at": t + timedelta(hours=2)})
    assert store.snapshot(later).facts.payee_on_watchlist


def test_empty_store_works() -> None:
    store = InMemoryOnlineStore()
    req = request_from_upload("pmt_0001")
    snap = store.snapshot(req)
    assert snap.missing
    assert snap.features["n_payments_180d"] == 0.0
    assert snap.features["payee_is_new"] == 1.0


def test_store_as_of_hides_later_rows(offline: pd.DataFrame) -> None:
    """A store as of a time before the payment gives the same features as the full one (no leak)."""
    req = request_from_upload("pmt_0032")
    early = build_online_store(DATASET, iban_hash_key=IBAN_KEY, as_of=req.requested_at)
    snap = early.snapshot(req)
    row = offline.loc["pmt_0032"]
    assert all(same_value(snap.features[f], row[f]) for f in feature_names(SubjectType.PAYMENT))
