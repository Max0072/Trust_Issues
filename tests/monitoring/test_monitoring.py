"""Сводка мониторинга на журнале решений образцов, метках ds_0001 + labels/ и dc-0001."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from ti import monitoring as MON
from ti.contracts import (
    DecisionConfig,
    DecisionEventType,
    DecisionMode,
    DecisionRecord,
    LabelRow,
    OverrideCode,
    PaymentAction as PA,
    read_decision_config,
    read_decision_log,
    read_labels,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def records() -> list[DecisionRecord]:
    return read_decision_log(FIX / "decisions")


@pytest.fixture()
def labels() -> list[LabelRow]:
    return read_labels(FIX / "datasets" / "ds_0001" / "labels.parquet") + read_labels(FIX / "labels")


@pytest.fixture()
def config() -> DecisionConfig:
    return read_decision_config(FIX / "config" / "decision" / "dc-0001.json")


def test_counts_and_budgets(records, labels, config) -> None:
    s = MON.summarize(records, labels, config, now=NOW)
    assert s.generated_at == NOW and s.decisions_total == 6
    assert s.by_action == {PA.ALLOW: 3, PA.WARN: 1, PA.COOLING_OFF: 1, PA.HOLD: 1}
    assert s.by_mode == {DecisionMode.LIVE: 6}
    seg = {x.segment: x for x in s.by_segment}
    assert [x.segment for x in s.by_segment] == ["retail_enhanced", "sme_payment", "retail_payment"]
    # Андреас (pmt_0030) — RETAIL; в SME только pmt_0026 (HOLD)
    assert seg["retail_payment"].decisions == 5 and seg["sme_payment"].decisions == 1
    assert seg["retail_enhanced"].decisions == 0
    assert seg["retail_payment"].challenge_or_above_share == 0.2
    assert seg["retail_payment"].cooling_off_or_above_share == 0.2
    assert seg["sme_payment"].cooling_off_or_above_share == 1.0
    assert seg["retail_payment"].budget_challenge_or_above == 0.02
    assert seg["sme_payment"].budget_cooling_off_or_above == 0.01
    assert s.override_counts == {"MATERIALITY_CAP": 1, "OWN_ACCOUNT": 1}
    assert s.holdout_count == 0 and s.degraded_count == 0
    assert s.model_versions == ["fraud-0001+scam_type-0001+mule-0001@dc-0001"]
    assert s.period_from == min(r.created_at for r in records) == datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)
    assert s.period_to == max(r.created_at for r in records)


def test_histogram_and_latency(records) -> None:
    s = MON.summarize(records, now=NOW)
    # свой счёт без модели в распределение оценок не входит; 0.34 → корзина 3, 0.71 → 7
    assert s.risk_score_histogram == [3, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    lat = [r.decision.latency_ms for r in records]
    assert s.latency_p50_ms == pytest.approx(np.percentile(lat, 50))
    assert s.latency_p99_ms == pytest.approx(np.percentile(lat, 99))
    assert s.by_segment and all(x.budget_challenge_or_above is None for x in s.by_segment)


def test_labels_and_calibration(records, labels, config) -> None:
    s = MON.summarize(records, labels, config, now=NOW)
    # pmt_0022 FRAUD (COOLING_OFF), pmt_0026 FRAUD (HOLD), pmt_0001 — поздняя жалоба FRAUD при ALLOW
    assert s.labeled_decisions == 3 and s.fraud_labeled == 3 and s.fraud_protected == 2
    assert s.honest_intervened == 0
    bins = {(c["bin_lo"], c["bin_hi"]): c for c in s.calibration}
    assert sum(c["count"] for c in s.calibration) == 3
    assert bins[(0.0, 0.1)]["fraction_positive"] == 1.0 and bins[(0.0, 0.1)]["mean_predicted"] == 0.02
    # до поздней жалобы pmt_0001 считался HONEST
    early = MON.summarize(records, labels, config, now=datetime(2026, 11, 20, tzinfo=timezone.utc))
    assert early.fraud_labeled == 2 and early.labeled_decisions == 3
    assert {(c["bin_lo"], c["fraction_positive"]) for c in early.calibration} >= {(0.0, 0.0)}


def test_honest_intervened(records, labels, config) -> None:
    rec = next(r for r in records if r.payment_id == "pmt_0026")  # HOLD
    honest = LabelRow(subject_type="PAYMENT", subject_id="pmt_0026", label="HONEST", event_time=rec.request.requested_at,
                      known_at=NOW - timedelta(hours=1), source="MATURATION")
    s = MON.summarize(records, [*labels, honest], config, now=NOW)
    assert s.honest_intervened == 1 and s.fraud_protected == 1


def test_challenge_answer_replaces_decision(records, config) -> None:
    rec = next(r for r in records if r.payment_id == "pmt_0022")
    answered = rec.model_copy(update={
        "event_type": DecisionEventType.CHALLENGE_ANSWERED,
        "created_at": rec.created_at + timedelta(hours=1),
        "applied_rules": [OverrideCode.CUSTOMER_ANSWER],
        "decision": rec.decision.model_copy(update={"decision": PA.HOLD, "override": OverrideCode.CUSTOMER_ANSWER}),
    })
    s = MON.summarize([*records, answered], config=config, now=NOW)
    assert s.decisions_total == 6
    assert s.by_action[PA.HOLD] == 2 and PA.COOLING_OFF not in s.by_action
    assert s.override_counts["CUSTOMER_ANSWER"] == 1
    assert s.period_to == answered.created_at
    assert MON.final_records([*records, answered])[0].event_type == DecisionEventType.CHALLENGE_ANSWERED


def test_holdout_and_degraded(records) -> None:
    r0 = records[0].model_copy(update={"holdout": True})
    r1 = records[1].model_copy(update={"degraded": True})
    s = MON.summarize([r0, r1, *records[2:]], now=NOW)
    assert s.holdout_count == 1 and s.degraded_count == 1


def test_empty_log() -> None:
    s = MON.summarize([], now=NOW)
    assert s.decisions_total == 0 and s.by_action == {} and s.latency_p50_ms is None
    assert s.risk_score_histogram == [0] * 10 and s.period_from is None


def test_label_delay(labels) -> None:
    d = MON.label_delay_days(labels)
    assert d["count"] > 0 and 0 <= d["p50"] <= d["p90"] <= d["max"]
    # поздняя жалоба по pmt_0001: 2026-09-14 → 2026-11-26 = 73 дня
    assert d["max"] == pytest.approx(73.0)
    assert MON.label_delay_days([])["count"] == 0


def test_shadow_decisions_are_not_interventions(records, labels, config) -> None:
    """Ревью decision №5: SHADOW HOLD (платёж прошёл) по FRAUD засчитывался как «защитили»."""
    def shadow(r: DecisionRecord) -> DecisionRecord:
        return r.model_copy(update={"decision": r.decision.model_copy(update={"mode": DecisionMode.SHADOW})})

    rec = next(r for r in records if r.payment_id == "pmt_0026")  # SME, HOLD, метка FRAUD
    s = MON.summarize([shadow(rec)], labels, config, now=NOW)
    assert s.by_mode == {DecisionMode.SHADOW: 1}
    assert s.fraud_protected == 0 and s.fraud_labeled == 0 and s.labeled_decisions == 0
    assert s.shadow_fraud_protected == 1 and s.shadow_fraud_labeled == 1 and s.shadow_labeled_decisions == 1
    sme = next(x for x in s.by_segment if x.segment == "sme_payment")
    assert sme.decisions == 0 and sme.cooling_off_or_above_share == 0.0
    assert sme.shadow_decisions == 1 and sme.shadow_cooling_off_or_above_share == 1.0
    # LIVE и SHADOW вместе: эффективность — по LIVE
    mixed = MON.summarize([*records[:1], shadow(rec), *[r for r in records[1:] if r is not rec]], labels, config,
                          now=NOW)
    assert mixed.fraud_protected == 1 and mixed.shadow_fraud_protected == 1
