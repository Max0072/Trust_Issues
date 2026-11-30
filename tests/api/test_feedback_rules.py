"""Feedback rules (ti.api.feedback): one label per served payment, honest only after maturity, nothing
immature or unconfirmed labelled honest; holdout sample weights in training (ti.training._data)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from ti.api.feedback import ServedPayment, harvest_labels
from ti.contracts import (
    CancelledAfterWarning,
    LabelRow,
    LabelSource,
    PaymentAction,
    SubjectType,
    TrainingParams,
)
from ti.datasets import _checks as C
from ti.training._data import holdout_weights

T0 = datetime(2026, 9, 1, 12, tzinfo=timezone.utc)
AS_OF = T0 + timedelta(days=60)
PA = PaymentAction


def _lab(pid: str, label: str, source: LabelSource, days: float, scam: str | None = None) -> LabelRow:
    return LabelRow(subject_type=SubjectType.PAYMENT, subject_id=pid, label=label, scam_type=scam,
                    event_time=T0, known_at=T0 + timedelta(days=days), source=source)


def _one(p: ServedPayment, labels: list[LabelRow] = (), as_of: datetime = AS_OF,
         policy: CancelledAfterWarning = CancelledAfterWarning.EXCLUDE) -> tuple[str, LabelRow]:
    h = harvest_labels([p], list(labels), as_of=as_of, maturation_days=30, cancelled_after_warning=policy)
    rows = [r for r in h.labels if r.subject_type == SubjectType.PAYMENT]
    assert len(rows) == 1, rows  # exactly one label per payment
    return h.rules[p.payment_id], rows[0]


def _pay(outcome: str | None = None, action: PaymentAction | None = PA.ALLOW, days: float = 0,
         holdout: bool = False) -> ServedPayment:
    return ServedPayment(payment_id="p1", requested_at=T0 + timedelta(days=days), outcome=outcome,
                         applied_action=action, holdout=holdout)


# --- FRAUD -------------------------------------------------------------------


def test_complaint_is_fraud() -> None:
    rule, r = _one(_pay("EXECUTED"), [_lab("p1", "FRAUD", LabelSource.CUSTOMER_COMPLAINT, 5, "INVESTMENT")])
    assert rule == "fraud" and r.label == "FRAUD" and r.source == LabelSource.CUSTOMER_COMPLAINT
    assert r.scam_type == "INVESTMENT"


def test_operator_rejected_as_fraud_is_fraud() -> None:
    rule, r = _one(_pay("REJECTED", PA.HOLD), [_lab("p1", "FRAUD", LabelSource.ANALYST, 1)])
    assert (rule, r.label, r.source) == ("fraud", "FRAUD", LabelSource.ANALYST)


def test_complaint_after_maturity_replaces_honest() -> None:
    rule, r = _one(_pay("EXECUTED"), [_lab("p1", "FRAUD", LabelSource.CUSTOMER_COMPLAINT, 45)])
    assert rule == "fraud" and r.label == "FRAUD"


def test_label_known_after_as_of_does_not_exist_yet() -> None:
    rule, r = _one(_pay("EXECUTED"), [_lab("p1", "FRAUD", LabelSource.CUSTOMER_COMPLAINT, 70)])
    assert rule == "matured" and r.label == "HONEST"


# --- HONEST ------------------------------------------------------------------


def test_passed_and_matured_is_honest() -> None:
    rule, r = _one(_pay(None, PA.ALLOW))
    assert (rule, r.label, r.source) == ("matured", "HONEST", LabelSource.MATURATION)
    assert r.known_at == T0 + timedelta(days=30)


def test_executed_after_stop_without_verdict_matures() -> None:
    rule, r = _one(_pay("EXECUTED", PA.HOLD))
    assert (rule, r.label) == ("matured", "HONEST")


def test_immature_is_excluded_not_honest() -> None:
    rule, r = _one(_pay("EXECUTED", PA.ALLOW, days=45))
    assert (rule, r.label, r.source) == ("immature", "UNKNOWN", LabelSource.SERVING_EXPORT)
    assert r.known_at == r.event_time  # blocks maturity at commit


def test_operator_release_counts_only_after_execution_and_maturity() -> None:
    honest = [_lab("p1", "HONEST", LabelSource.ANALYST, 1)]
    rule, r = _one(_pay("EXECUTED", PA.HOLD), honest)
    assert (rule, r.label, r.source) == ("released_matured", "HONEST", LabelSource.ANALYST)
    assert r.known_at == T0 + timedelta(days=30)  # not before maturity
    assert _one(_pay("EXECUTED", PA.HOLD, days=45), honest)[0] == "immature"
    assert _one(_pay(None, PA.HOLD), honest)[0] == "released_not_executed"
    assert _one(_pay("CANCELLED_BY_CUSTOMER", PA.HOLD), honest)[0] == "released_not_executed"


# --- stopped, never executed -------------------------------------------------


def test_stopped_without_outcome_is_excluded() -> None:
    for action in (PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD):
        rule, r = _one(_pay(None, action))
        assert (rule, r.label) == ("stopped_pending", "UNKNOWN")


def test_rejected_without_fraud_label_is_excluded() -> None:
    rule, r = _one(_pay("REJECTED", PA.HOLD))
    assert (rule, r.label) == ("rejected_unconfirmed", "UNKNOWN")


@pytest.mark.parametrize("action", [PA.WARN, PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD])
def test_cancelled_after_warning_excluded_by_default(action: PaymentAction) -> None:
    rule, r = _one(_pay("CANCELLED_BY_CUSTOMER", action))
    assert (rule, r.label, r.source) == ("cancelled_after_warning", "UNKNOWN", LabelSource.SERVING_EXPORT)


def test_cancelled_after_warning_as_probable_fraud_when_set() -> None:
    rule, r = _one(_pay("CANCELLED_BY_CUSTOMER", PA.WARN), policy=CancelledAfterWarning.PROBABLE_FRAUD)
    assert (rule, r.label, r.source) == ("cancelled_after_warning_probable", "PROBABLE_FRAUD",
                                         LabelSource.SERVING_EXPORT)
    # without a warning a cancellation is not evidence, even with PROBABLE_FRAUD
    rule, r = _one(_pay("CANCELLED_BY_CUSTOMER", PA.ALLOW), policy=CancelledAfterWarning.PROBABLE_FRAUD)
    assert (rule, r.label) == ("cancelled", "UNKNOWN")


def test_cancelled_after_warning_then_confirmed_is_fraud() -> None:
    rule, r = _one(_pay("CANCELLED_BY_CUSTOMER", PA.WARN), [_lab("p1", "FRAUD", LabelSource.ANALYST, 3)])
    assert (rule, r.label) == ("fraud", "FRAUD")


def test_maturation_rows_from_history_are_ignored() -> None:
    """Maturity of the earlier history (by period end) is not carried over: the export at as_of decides."""
    rule, r = _one(_pay(None, PA.HOLD), [_lab("p1", "HONEST", LabelSource.MATURATION, 30)])
    assert (rule, r.label) == ("stopped_pending", "UNKNOWN")


def test_account_labels_pass_through_once() -> None:
    acc = LabelRow(subject_type=SubjectType.ACCOUNT, subject_id="a1", label="MULE", event_time=T0,
                   known_at=T0 + timedelta(days=2), source=LabelSource.AML)
    h = harvest_labels([_pay()], [acc, acc], as_of=AS_OF, maturation_days=30)
    assert [r for r in h.labels if r.subject_type == SubjectType.ACCOUNT] == [acc]


def test_unknown_markers_block_commit_maturation() -> None:
    """commit (datasets.mature_labels) does not make an excluded payment HONEST, even later, in a version union."""
    pays = [ServedPayment(payment_id=f"p{i}", requested_at=T0, outcome=o, applied_action=a)
            for i, (o, a) in enumerate([(None, PA.HOLD), ("REJECTED", PA.HOLD), (None, PA.ALLOW)])]
    h = harvest_labels(pays, [], as_of=T0 + timedelta(days=10), maturation_days=30)
    assert set(h.rules.values()) == {"stopped_pending", "rejected_unconfirmed", "immature"}
    table = pa.table({"payment_id": [p.payment_id for p in pays], "event_time": [T0] * 3,
                      "outcome": [None, "REJECTED", None]})
    later = C.mature_labels(h.labels, table, period_to=T0 + timedelta(days=90), maturation_days=30)
    assert {r.label for r in later} == {"UNKNOWN"} and len(later) == 3


# --- holdout weights ---------------------------------------------------------


def test_no_holdout_column_no_weights() -> None:
    w, notes = holdout_weights(pd.DataFrame({"x": [1, 2]}), TrainingParams())
    assert w is None and notes == []


def test_holdout_rows_weighted_inverse_share_capped() -> None:
    rows = pd.DataFrame({"holdout": [True, False, True, True], "holdout_share": [0.05, 0.05, 0.01, None]})
    w, notes = holdout_weights(rows, TrainingParams())
    assert np.allclose(w, [20.0, 1.0, 20.0, 1.0])  # 1/0.05 = 20; 1/0.01 = 100 -> cap 20; no share -> 1
    w, _ = holdout_weights(rows, TrainingParams(holdout_weight_cap=10))
    assert np.allclose(w, [10.0, 1.0, 10.0, 1.0])
    assert holdout_weights(rows, TrainingParams(holdout_weight_cap=0))[0] is None
    assert notes and "holdout rows weighted" in notes[0]


def test_holdout_column_without_holdout_rows_changes_nothing() -> None:
    rows = pd.DataFrame({"holdout": [False, False], "holdout_share": [0.05, 0.05]})
    assert holdout_weights(rows, TrainingParams())[0] is None
