"""fs-1.3: familiarity with the payee and the device comes from payment history, not from the record.

A case from live operation: the customer pays to a manually typed IBAN (no payees record). The second
and later payments to that IBAN looked like the first: a warning with the reason "New payee", or a
warning with no reasons. The features payee_prior_payments_180d / days_since_first_payment_to_payee
and payee_is_new (neither a past accepted payment nor an established record) are computed from history;
a cancelled / rejected payment does not make the payee familiar. Parity SQL ↔ Python ↔ offline table.
"""

from __future__ import annotations

import math
from datetime import timedelta

import pandas as pd
import pytest

from ti.contracts import (
    PAYMENT_FEATURES,
    Action,
    Decision,
    DecisionMode,
    PaymentAction,
    ReasonCode,
    SubjectType,
    hash_iban,
    iban_bank_code,
    iban_country,
    read_control_cases,
)
from ti.features import build_online_store
from ti.features.offline import compute_table
from ti.models import contributions_to_reasons

from .conftest import DATASET, IBAN_KEY, UPLOAD, request_from_upload
from .test_point import FLAGS, diff_rows

TYPED_IBAN = "DE89370400440532013000"  # nobody has a payees record for it
TYPED_IBAN_2 = "GB82WEST12345698765432"


def _decision(payment_id: str, action: PaymentAction) -> Decision:
    return Decision(
        decision_id=f"dec_{payment_id}", payment_id=payment_id, decision=action, risk_score=0.5,
        action=Action(type=action), model_version="test", mode=DecisionMode.LIVE, latency_ms=1,
    )


def _andreas_new_iban():
    """Control case: Andreas pays to a new IBAN — we replace it with a manually typed one."""
    req = read_control_cases(DATASET / "control_cases.json").cases[2].request
    return req.model_copy(update={"creditor_iban": TYPED_IBAN})


def _assert_engines_agree(store, req) -> dict:
    py = store.snapshot_record(req, "python")
    sql = store.snapshot_record(req, "sql")
    assert diff_rows(py, sql) == {}
    return py


# Model contributions as from a model that learned "no payee record = just added".
_CONTRIB = {"minutes_since_payee_added": 0.9, "days_since_first_payment_to_payee": 0.3, "payee_is_new": 0.05,
            "payee_prior_payments_180d": 0.1}


def _codes(features: dict) -> list[ReasonCode]:
    return [r.code for r in contributions_to_reasons(_CONTRIB, SubjectType.PAYMENT, features)]


# ---------------------------------------------------------------------------
# Online: twice to an unknown IBAN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", [PaymentAction.ALLOW, PaymentAction.WARN])
def test_unknown_iban_twice_second_not_new(action: PaymentAction) -> None:
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = _andreas_new_iban()
    s1 = _assert_engines_agree(store, first)
    assert s1["payee_is_new"] == 1.0 and math.isnan(s1["minutes_since_payee_added"])
    assert s1["payee_prior_payments_180d"] == 0.0 and math.isnan(s1["days_since_first_payment_to_payee"])
    assert ReasonCode.NEW_PAYEE in _codes(s1)  # first payment: "new payee" is true

    store.record_decision(first, _decision(first.payment_id, action))
    second = first.model_copy(update={"payment_id": "cc_typed_2", "requested_at": first.requested_at + timedelta(hours=6)})
    s2 = _assert_engines_agree(store, second)
    assert s2["payee_is_new"] == 0.0
    assert math.isnan(s2["minutes_since_payee_added"])  # still no record
    assert s2["payee_prior_payments_180d"] == 1.0
    assert s2["days_since_first_payment_to_payee"] == pytest.approx(0.25)
    assert ReasonCode.NEW_PAYEE not in _codes(s2)  # second payment: no "first payment" reason
    assert store.snapshot(second).facts.payee_established


@pytest.mark.parametrize("stop", ["cancel", "stopped_unconfirmed"])
def test_rejected_first_payment_does_not_make_payee_familiar(stop: str) -> None:
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = _andreas_new_iban()
    if stop == "cancel":  # entered history (WARN), then rejected / cancelled
        store.record_decision(first, _decision(first.payment_id, PaymentAction.WARN))
        assert store.cancel_payment(first.payment_id)
    else:  # stopped (HOLD), execution not confirmed
        store.record_decision(first, _decision(first.payment_id, PaymentAction.HOLD))
    second = first.model_copy(update={"payment_id": "cc_typed_2", "requested_at": first.requested_at + timedelta(hours=6)})
    s2 = _assert_engines_agree(store, second)
    assert s2["payee_is_new"] == 1.0 and s2["payee_prior_payments_180d"] == 0.0
    assert math.isnan(s2["days_since_first_payment_to_payee"])
    assert ReasonCode.NEW_PAYEE in _codes(s2)


# ---------------------------------------------------------------------------
# Offline table = online: repeat to a typed IBAN, rejected first payment, established record
# ---------------------------------------------------------------------------


def _offline_case(dataset_copy):
    """Andreas: two payments to TYPED_IBAN (no record), a rejected and then a repeated one to TYPED_IBAN_2,
    a payment to an IBAN with a 10-day-old record (never paid) and one with a 2-day-old record."""
    base_req = request_from_upload(_base_payment_id())
    t0 = pd.Timestamp(base_req.requested_at)
    plan = [  # payment_id, iban, offset from t0, outcome
        ("pmt_typed_1", TYPED_IBAN, -timedelta(days=3), "EXECUTED"),
        ("pmt_typed_2", TYPED_IBAN, -timedelta(days=1), "EXECUTED"),
        ("pmt_rej_1", TYPED_IBAN_2, -timedelta(days=2), "REJECTED"),
        ("pmt_rej_2", TYPED_IBAN_2, -timedelta(hours=20), "EXECUTED"),
        ("pmt_rec_old", "FR1420041010050500013M02606", -timedelta(hours=10), "EXECUTED"),
        ("pmt_rec_new", "NL91ABNA0417164300", -timedelta(hours=9), "EXECUTED"),
    ]
    records = {"FR1420041010050500013M02606": timedelta(days=10), "NL91ABNA0417164300": timedelta(days=2)}

    def payments(df: pd.DataFrame) -> pd.DataFrame:
        src = df[df.payment_id == base_req.payment_id].iloc[0]
        rows = []
        for pid, iban, shift, outcome in plan:
            r = src.copy()
            t = t0 + shift
            r["payment_id"], r["requested_at"], r["event_time"], r["known_at"] = pid, t, t, t
            r["creditor_iban_hash"] = hash_iban(iban, IBAN_KEY)
            r["creditor_country"], r["creditor_bank_code"] = iban_country(iban), iban_bank_code(iban)
            r["outcome"], r["transaction_id"] = outcome, None
            rows.append(r)
        return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)

    def payees(df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for iban, age in records.items():
            r = df[df.customer_id == base_req.customer_id].iloc[0].copy()
            t = t0 - timedelta(hours=10) - age
            r["payee_id"] = f"pye_{iban[:6]}"
            r["iban_hash"] = hash_iban(iban, IBAN_KEY)
            r["created_at"], r["event_time"], r["known_at"] = t, t, t
            r["is_own_account"] = False
            rows.append(r)
        return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)

    ds = dataset_copy({"payments": payments, "payees": payees})
    reqs = {pid: base_req.model_copy(update={"payment_id": pid, "creditor_iban": iban,
                                             "requested_at": (t0 + shift).to_pydatetime()})
            for pid, iban, shift, _ in plan}
    return ds, reqs


def _base_payment_id() -> str:
    pays = pd.read_parquet(UPLOAD / "payments.parquet")
    p = pays[pays.customer_id == "cust_andreas"].sort_values("requested_at")
    return str(p.payment_id.iloc[-1])


_SESSION_ONLY = {f.name for f in PAYMENT_FEATURES if f.group == "session" and not f.name.startswith("device")
                 } | {"minutes_since_login"}


def test_offline_table_history_familiarity_and_parity(dataset_copy) -> None:
    ds, reqs = _offline_case(dataset_copy)
    df, *_ = compute_table(ds, SubjectType.PAYMENT)
    off = df.set_index("payment_id")

    two = off.loc["pmt_typed_2"]
    assert two.payee_is_new == 0.0 and math.isnan(two.minutes_since_payee_added)
    assert two.payee_prior_payments_180d == 1.0 and two.days_since_first_payment_to_payee == pytest.approx(2.0)
    assert bool(two.fact_payee_established)
    one = off.loc["pmt_typed_1"]
    assert one.payee_is_new == 1.0 and one.payee_prior_payments_180d == 0.0

    rej = off.loc["pmt_rej_2"]  # first payment rejected: payee is not familiar
    assert rej.payee_is_new == 1.0 and rej.payee_prior_payments_180d == 0.0
    assert math.isnan(rej.days_since_first_payment_to_payee) and not bool(rej.fact_payee_established)

    # record older than 7 days: payee not new; 2 days: new (that is how payees are added on a fraudster's instructions)
    assert off.loc["pmt_rec_old"].payee_is_new == 0.0 and off.loc["pmt_rec_old"].payee_prior_payments_180d == 0.0
    assert off.loc["pmt_rec_new"].payee_is_new == 1.0

    # online snapshot (Python and SQL) = offline table row
    store = build_online_store(ds, iban_hash_key=IBAN_KEY)
    for pid, req in reqs.items():
        py = _assert_engines_agree(store, req)
        row = off.loc[pid].to_dict()
        row = {k: (None if (v is pd.NA or (not isinstance(v, str) and pd.isna(v))) else v) for k, v in row.items()}
        row.update({k: py[k] for k in FLAGS})
        # payments are shifted before their session (its known_at = login is later): online the session comes in
        # the request, offline it is not yet visible at payment time, so these features are not compared here
        diff = {k: v for k, v in diff_rows(py, row).items() if k not in _SESSION_ONLY}
        assert diff == {}, pid


# ---------------------------------------------------------------------------
# Reasons: INFORMATIVE_MISSING and NEW_PAYEE only when payee_is_new
# ---------------------------------------------------------------------------


def test_missing_record_on_known_payee_is_not_a_reason() -> None:
    known = {"minutes_since_payee_added": math.nan, "days_since_first_payment_to_payee": 12.0,
             "payee_is_new": 0.0, "payee_prior_payments_180d": 3.0}
    assert _codes(known) == []
    new = {"minutes_since_payee_added": math.nan, "days_since_first_payment_to_payee": math.nan,
           "payee_is_new": 1.0, "payee_prior_payments_180d": 0.0}
    reasons = contributions_to_reasons(_CONTRIB, SubjectType.PAYMENT, new)
    assert [r.code for r in reasons] == [ReasonCode.NEW_PAYEE] and reasons[0].weight == pytest.approx(1.35)


# ---------------------------------------------------------------------------
# Device: "new" means by its age for the customer (record or history), not by the confirmation flag
# ---------------------------------------------------------------------------


def test_untrusted_but_old_device_is_not_new() -> None:
    contrib = {"device_is_trusted": 0.4, "device_age_hours": 0.2}
    old = {"device_is_trusted": 0.0, "device_age_hours": 24.0 * 90}
    assert ReasonCode.NEW_DEVICE_24H not in [r.code for r in contributions_to_reasons(contrib, SubjectType.PAYMENT, old)]
    young = {"device_is_trusted": 1.0, "device_age_hours": 3.0}
    assert [r.code for r in contributions_to_reasons(contrib, SubjectType.PAYMENT, young)] == [ReasonCode.NEW_DEVICE_24H]


def test_device_age_from_payment_history() -> None:
    """Device without a devices record (or with a later one): age counts from the customer's first operation on it."""
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = _andreas_new_iban().model_copy(update={"device_id": "dev_andreas_tablet"})
    s1 = _assert_engines_agree(store, first)
    assert math.isnan(s1["device_age_hours"])  # neither record nor history
    store.record_decision(first, _decision(first.payment_id, PaymentAction.ALLOW))
    later = first.model_copy(update={"payment_id": "cc_tablet_2", "requested_at": first.requested_at + timedelta(days=3)})
    s2 = _assert_engines_agree(store, later)
    assert s2["device_age_hours"] == pytest.approx(72.0)

    # record exists but first_seen_at is after the first operation (reinstall): age comes from history
    maria = read_control_cases(DATASET / "control_cases.json").cases[0].request
    early = maria.model_copy(update={"payment_id": "cc_maria_new_dev_early", "device_id": "dev_maria_new",
                                     "requested_at": pd.Timestamp("2026-11-10T09:00:00Z").to_pydatetime()})
    store.record_decision(early, _decision(early.payment_id, PaymentAction.ALLOW))
    now = maria.model_copy(update={"payment_id": "cc_maria_new_dev_now", "device_id": "dev_maria_new",
                                   "requested_at": pd.Timestamp("2026-11-25T10:00:00Z").to_pydatetime()})
    s3 = _assert_engines_agree(store, now)
    assert s3["device_is_trusted"] == 0.0
    assert s3["device_age_hours"] == pytest.approx(15 * 24 + 1)  # not 1 h from first_seen_at
