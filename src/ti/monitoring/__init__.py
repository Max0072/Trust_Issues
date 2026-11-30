"""Monitoring (minimal): one summary over the decision journal and labels.

Input: decision journal records (artifact 5) and labels (artifact 6), read by the assembly
layer via ti.contracts.read_decision_log / read_labels; the decision configuration, for
comparison with budgets. Output: ti.contracts.MonitoringSummary.

Imports only ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from ti.contracts import DecisionConfig, DecisionRecord, LabelRow, MonitoringSummary
from ti.monitoring import _summary
from ti.monitoring._summary import final_records, label_delay_days
from ti.monitoring._drift import psi_categorical, psi_from_counts, psi_numeric
from ti.monitoring._retrain import (
    ActionShares,
    DriftReport,
    FeatureDrift,
    RetrainCheck,
    RetrainPolicy,
    ScoreDrift,
    SegmentShare,
    count_new_labels,
    drift_report,
    due,
    retrain_reasons,
)

POLICY_KEY = "monitoring.retrain_policy"
"""Service state key: RetrainPolicy (JSON)."""
STATE_KEY = "monitoring.state"
"""Service state key: last check, report, last automatic run and run history."""


def summarize(
    records: Sequence[DecisionRecord],
    labels: Sequence[LabelRow] = (),
    config: DecisionConfig | None = None,
    *,
    now: datetime | None = None,
) -> MonitoringSummary:
    """Summary: number of decisions by action, mode and segment (with budgets from ``config``),
    holdout and degraded, rule firings (override), risk_score histogram (10 bins),
    p50/p99 latency_ms, agreement with labels (the effective label per payment_id via
    ti.contracts.effective_labels): FRAUD with COOLING_OFF+ (protected), HONEST with CHALLENGE+.
    CHALLENGE_ANSWERED records replace the decision
    of their DECISION record (by decision_id). Effectiveness (fraud_protected, honest_intervened,
    labeled_decisions, fraud_labeled) and segment shares are LIVE only; SHADOW (the payment was
    not stopped) goes separately in the shadow_* fields."""
    return _summary.summarize(records, labels, config, now=now)
