"""PSI on known distributions, the drift report and the retraining policy, on the samples."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from ti import monitoring as MON
from ti.contracts import (
    DecisionRecord,
    LabelRow,
    LabelSource,
    SubjectType,
    read_decision_config,
    read_decision_log,
    read_feature_table,
    read_model_manifest,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


# --- PSI -------------------------------------------------------------------------------


def test_psi_from_counts_exact() -> None:
    # 50/50 → 25/75: (0.25-0.5)·ln(0.5) + (0.75-0.5)·ln(1.5)
    want = -0.25 * math.log(0.5) + 0.25 * math.log(1.5)
    assert MON.psi_from_counts([50, 50], [25, 75]) == pytest.approx(want)
    assert MON.psi_from_counts([10, 20, 30], [1, 2, 3]) == pytest.approx(0.0)


def test_psi_categorical_exact_and_new_category() -> None:
    e = ["a"] * 50 + ["b"] * 50
    want = -0.25 * math.log(0.5) + 0.25 * math.log(1.5)
    assert MON.psi_categorical(e, ["a"] * 25 + ["b"] * 75) == pytest.approx(want, abs=1e-3)
    assert MON.psi_categorical(e, e) == pytest.approx(0.0)
    # a new category and missing values are a noticeable shift
    assert MON.psi_categorical(e, ["c"] * 50 + [None] * 50) > 1.0
    assert MON.psi_categorical([], e) is None


def test_psi_numeric_known_distributions() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, 20_000)
    same = rng.normal(0, 1, 20_000)
    shift_small = rng.normal(0.1, 1, 20_000)
    shift_big = rng.normal(1.0, 1, 20_000)
    assert MON.psi_numeric(ref, same) < 0.01
    assert 0.005 < MON.psi_numeric(ref, shift_small) < 0.1
    assert MON.psi_numeric(ref, shift_big) > 0.25
    # a growing share of missing values (NaN / None) is drift even if the values are the same
    with_nan = list(same[:10_000]) + [float("nan")] * 5_000 + [None] * 5_000
    assert MON.psi_numeric(ref, with_nan) > 1.0
    # bool 0/1: share of ones 10% → 50%
    assert MON.psi_numeric([1.0] * 10 + [0.0] * 90, [1.0] * 50 + [0.0] * 50) > 0.25


# --- report ----------------------------------------------------------------------------


@pytest.fixture()
def base() -> DecisionRecord:
    return next(r for r in read_decision_log(FIX / "decisions") if r.fraud is not None)


@pytest.fixture()
def reference():
    m = read_model_manifest(FIX / "models" / "fraud-0001")
    _, df = read_feature_table(FIX / "features" / m.feature_table_id, m.feature_set_version)
    return m, df


def _records(base: DecisionRecord, df, n: int, *, shift: float = 0.0, start: datetime, p: float = 0.1) -> list[DecisionRecord]:
    rows = df.to_dict("records")
    out = []
    for i in range(n):
        feats = dict(base.features)
        src = rows[i % len(rows)]
        for k in feats:
            if k in src:
                v = src[k]
                feats[k] = v + shift if isinstance(v, float) and not math.isnan(v) and k == "amount_eur_log" else v
        out.append(base.model_copy(update={
            "decision_id": f"dec_t{start:%d}_{i:04d}", "payment_id": f"pmt_t{start:%d}_{i:04d}",
            "created_at": start + timedelta(minutes=i), "features": feats,
            "fraud": base.fraud.model_copy(update={"probability": p}),
        }))
    return out


def test_report_no_drift_on_training_rows(base, reference) -> None:
    m, df = reference
    recs = _records(base, df, 60, start=NOW - timedelta(days=1))
    rep = MON.drift_report(recs, df, features=m.features, categorical=m.categorical_features,
                           feature_set_version=m.feature_set_version, model_version=m.version, now=NOW,
                           config=read_decision_config(FIX / "config" / "decision" / "dc-0001.json"))
    assert rep.source == "features" and rep.drift_evaluated and rep.recent_decisions == 60
    assert rep.missing_journal_fields == []
    amount = next(f for f in rep.features if f.feature == "amount_eur_log")
    assert amount.psi is not None and amount.psi < 0.25
    assert "amount_eur_log" not in rep.drifted_features
    assert rep.actions.decisions == 60 and sum(rep.actions.by_action.values()) == pytest.approx(1.0)
    assert {s.segment for s in rep.actions.segments} >= {"retail_payment"}
    assert MON.retrain_reasons(rep, MON.RetrainPolicy()) == []


def test_report_drift_triggers_policy(base, reference) -> None:
    m, df = reference
    recs = _records(base, df, 60, shift=5.0, start=NOW - timedelta(days=1))
    rep = MON.drift_report(recs, df, features=m.features, categorical=m.categorical_features,
                           feature_set_version=m.feature_set_version, now=NOW)
    assert rep.drifted_features[0] == "amount_eur_log" and rep.max_feature_psi > 0.25
    reasons = MON.retrain_reasons(rep, MON.RetrainPolicy())
    assert len(reasons) == 1 and "amount_eur_log" in reasons[0]
    # too few decisions: not evaluated and does not trigger
    rep_small = MON.drift_report(recs[:10], df, features=m.features, categorical=m.categorical_features,
                                 feature_set_version=m.feature_set_version, now=NOW)
    assert not rep_small.drift_evaluated and MON.retrain_reasons(rep_small, MON.RetrainPolicy()) == []
    # drift already auto-triggered a run for this release (quality=False) → labels only
    assert MON.retrain_reasons(rep, MON.RetrainPolicy(), quality=False) == []


def test_score_drift_and_new_labels(base, reference) -> None:
    m, df = reference
    prev = _records(base, df, 60, start=NOW - timedelta(days=10), p=0.05)
    recent = _records(base, df, 60, start=NOW - timedelta(days=1), p=0.85)
    labels = [LabelRow(subject_type=SubjectType.PAYMENT, subject_id=r.payment_id, label="HONEST",
                       event_time=r.created_at, known_at=r.created_at + timedelta(hours=2), source=LabelSource.ANALYST)
              for r in recent]
    rep = MON.drift_report(prev + recent, df, features=m.features, categorical=m.categorical_features,
                           feature_set_version=m.feature_set_version, labels=labels, now=NOW,
                           new_labels_since=NOW - timedelta(days=2))
    assert rep.scores.psi > 1.0 and rep.scores.recent_count == 60 and rep.scores.reference_count == 60
    assert "calibration" not in rep.model_dump()
    assert rep.label_delay_days["p50"] == pytest.approx(2 / 24)
    # serving labels (labels) are observation only: they do not count as "new labels" for a run
    assert rep.new_labels == 0
    assert not any("labels" in x for x in MON.retrain_reasons(rep, MON.RetrainPolicy(min_new_labels=60)))
    # new labels of the training track (training_labels) do
    rep = MON.drift_report(prev + recent, df, features=m.features, categorical=m.categorical_features,
                           feature_set_version=m.feature_set_version, labels=labels, training_labels=labels,
                           now=NOW, new_labels_since=NOW - timedelta(days=2))
    assert rep.new_labels == 60
    reasons = MON.retrain_reasons(rep, MON.RetrainPolicy(min_new_labels=60))
    assert any("labels 60" in x for x in reasons)
    assert len(reasons) == 2 and any("score" in x for x in reasons)
    # wider tolerances: does not trigger
    loose = MON.RetrainPolicy(max_score_psi=50, max_feature_psi=50)
    assert MON.retrain_reasons(rep, loose) == []


def test_fallback_without_feature_vectors(base, reference) -> None:
    m, df = reference
    prev = [r.model_copy(update={"features": {}}) for r in _records(base, df, 60, start=NOW - timedelta(days=10))]
    recent = [r.model_copy(update={"features": {}}) for r in _records(base, df, 60, start=NOW - timedelta(days=1))]
    rep = MON.drift_report(prev + recent, df, features=m.features, categorical=m.categorical_features,
                           feature_set_version=m.feature_set_version, now=NOW)
    assert rep.source == "request" and rep.missing_journal_fields == ["features"]
    assert {f.feature for f in rep.features} == {"amount_eur_log", "payment_type", "channel", "vop_result", "currency"}
    assert rep.drift_evaluated and rep.drifted_features == []  # identical requests


def test_due_and_new_labels() -> None:
    p = MON.RetrainPolicy(check_interval_minutes=30)
    assert MON.due(None, p, NOW)
    assert not MON.due(NOW - timedelta(minutes=29), p, NOW)
    assert MON.due(NOW - timedelta(minutes=30), p, NOW)
    labels = read_labels_fixture()
    assert MON.count_new_labels(labels, None) == len({(r.subject_type, r.subject_id, r.label, r.known_at) for r in labels})
    assert MON.count_new_labels(labels, NOW + timedelta(days=3650)) == 0


def read_labels_fixture() -> list[LabelRow]:
    from ti.contracts import read_labels

    return read_labels(FIX / "labels")


def test_policy_bounds() -> None:
    with pytest.raises(ValueError):
        MON.RetrainPolicy(min_new_labels=0)
    with pytest.raises(ValueError):
        MON.RetrainPolicy.model_validate({"unknown": 1})


def test_old_policy_with_calibration_fields_reads() -> None:
    """A saved policy with the removed fresh-label check fields still loads; those fields are dropped."""
    old = {"min_new_labels": 120, "max_calibration_error": 0.05, "min_calibration_labels": 30,
           "calibration_window_days": 14, "window_days": 5}
    p = MON.RetrainPolicy.model_validate(old)
    assert p.min_new_labels == 120 and p.window_days == 5
    dumped = p.model_dump()
    assert not {"max_calibration_error", "min_calibration_labels", "calibration_window_days"} & dumped.keys()
    assert p.lookback() == timedelta(days=10)
