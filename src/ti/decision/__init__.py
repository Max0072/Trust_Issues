"""Decision layer: probability → action, threshold fitting from budgets, control cases.

Not trained. Input: model scores (Prediction), payment facts (PaymentFacts),
the decision configuration (artifact 4). Output: a decision-journal record (artifact 5) with a
Decision; when fitting, a draft decision configuration.

Order for a payment (models-and-features.md, "Decision layer"):

1. facts.is_own_account → config.own_account_action (ALLOW), override=OWN_ACCOUNT, no model needed;
2. segment = the first SegmentPolicy whose match contains (customer_type, protection_mode);
   threshold action = the first Threshold with risk_score >= min;
3. materiality cap: amount_eur < materiality_min_amount_eur → no higher than WARN, except
   MaterialityExceptions (CRYPTO_VASP/EMI institution, foreign payee, payee_mule_score >= threshold);
4. watchlist: payee_on_watchlist → HOLD for any amount; if payee_established and payee_is_internal
   and the amount is below the materiality threshold → COOLING_OFF; result = max of steps 2–3 and
   the rule;
5. holdout (is_holdout): only steps 1 and 4 are applied, the model's decision goes to model_action;
6. mode: SHADOW if config.mode=SHADOW or request.mode=SHADOW.

Decision.action: type = decision; flow_id = challenge.scam_type_flows[top_class of model 2]
(or default_flow) for CHALLENGE and above; the segment's cooling_off_hours for COOLING_OFF and
above; notify_trusted_contact = has_trusted_contact and decision >= notify_trusted_contact_from.

Imports only ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd

from ti.contracts import (
    ChallengeAnswer,
    ControlCase,
    ControlCaseResult,
    DecisionConfig,
    DecisionRecord,
    ModelVersions,
    OnlineSnapshot,
    PaymentAction,
    PaymentFacts,
    PaymentRequest,
    Prediction,
    SegmentPolicy,
    ThresholdFitReport,
)
from ti.decision import _decide, _defaults, _fit, _rules
from ti.decision._decide import log_decision
from ti.decision._fit import SegmentSimulation, simulate_detailed


def default_config(models: ModelVersions, *, version: str, created_at: datetime | None = None) -> DecisionConfig:
    """Starting configuration (system-design.md, YAML decision_config): segments
    retail_enhanced (ENHANCED, 48 h pause), sme_payment (SME, CORPORATE; materiality 5000),
    retail_payment (RETAIL STANDARD; 1000); budgets from the example; thresholds from the example
    (before fitting); holdout_share 0.01; question flows challenge.flows; account_policy with the
    ladder MONITOR/HOLD_INBOUND/RESTRICT_OUTBOUND/FREEZE_AND_REPORT. status=DRAFT."""
    return _defaults.default_config(models, version=version, created_at=created_at)


def select_segment(config: DecisionConfig, facts: PaymentFacts) -> SegmentPolicy:
    """The first segment matching customer_type and protection_mode. None found → ValueError."""
    return _rules.select_segment(config, facts)


def threshold_action(segment: SegmentPolicy, risk_score: float) -> PaymentAction:
    """Action from the segment's thresholds."""
    return _rules.threshold_action(segment, risk_score)


def is_holdout(payment_id: str, holdout_share: float) -> bool:
    """Deterministic holdout selection: sha256(payment_id) → [0, 1) < holdout_share."""
    return _rules.is_holdout(payment_id, holdout_share)


def decide(
    request: PaymentRequest,
    snapshot: OnlineSnapshot,
    fraud: Prediction | None,
    scam_type: Prediction | None,
    config: DecisionConfig,
    *,
    decision_id: str | None = None,
    now: datetime | None = None,
) -> DecisionRecord:
    """Decision for a payment and the journal record.

    ``fraud`` may be None only when snapshot.facts.is_own_account (otherwise ValueError): there are
    no decisions without model 1 ("rules on facts only"). ``DecisionRecord.degraded`` = non-empty
    ``snapshot.missing``.
    Versions ``fraud.model_version``/``scam_type.model_version`` must match config.models
    (otherwise ContractMismatch). risk_score = fraud.probability (0.0 without a model).
    reasons = fraud.reasons; on watchlist, Reason(PAYEE_ON_WATCHLIST, 1.0) comes first.
    scam_type_guess = top_class of model 2 (UNKNOWN without it). model_version =
    format_model_version(config.models, config.version). latency_ms = 0 (set by the assembly layer).
    ``decision_id`` defaults to ``dec_<uuid4 hex[:16]>``; ``now`` is the record's created_at.
    """
    return _decide.decide(request, snapshot, fraud, scam_type, config, decision_id=decision_id, now=now)


def apply_challenge_answers(
    record: DecisionRecord,
    answers: Sequence[ChallengeAnswer],
    config: DecisionConfig,
    *,
    now: datetime | None = None,
) -> DecisionRecord:
    """Answers to questions can only raise the decision: an alarming answer
    (AnswerOption.alarming) → challenge.alarming_answer_action (HOLD), override=CUSTOMER_ANSWER.
    Returns a new journal record with event_type=CHALLENGE_ANSWERED and the same decision_id.
    Unknown question_id or answer → ValueError."""
    return _decide.apply_challenge_answers(record, answers, config, now=now)


def fit_thresholds(
    payment_table_dir: Path,
    fraud_scores: pd.DataFrame,
    base_config: DecisionConfig,
    *,
    models: ModelVersions,
    version: str,
    now: datetime | None = None,
) -> DecisionConfig:
    """Fit each segment's thresholds from the friction budgets; return a draft (status=DRAFT).

    ``payment_table_dir`` is the payment feature table (columns fact_*, label, as_of);
    ``fraud_scores`` is models.score_feature_table: payment_id + probability.
    Uses payments without a complaint — label=HONEST (budget base) and FRAUD (saved EUR in the
    report) — from the last third of the period by as_of. Shares are computed on final decisions,
    after the rules (own account, materiality, watchlist). The CHALLENGE+ share of payments without
    a complaint ≤ challenge_or_above + expected_unreported_fraud_share, COOLING_OFF+ ≤
    cooling_off_or_above + expected_unreported_fraud_share (at most 1), HOLD per day ≤
    hold_cases_per_day (no correction);
    WARN threshold = half of the mildest stopping threshold (usually CHALLENGE). Result:
    base_config with new thresholds, models, version, based_on=base_config.version, fit_report.

    A level's threshold = max(the lowest threshold within budget — strictly above a tie of scores
    at the boundary, the lower bound config.threshold_fit.min_<level>_score) and strictly above the
    threshold of the milder assigned action; otherwise the action is not assigned in the segment
    (basis=not_separable), with a warning — except HOLD: it is set strictly above the previous one
    (basis=above_cooling_off). A segment with fewer than threshold_fit.min_segment_payments payments
    or min_segment_fraud FRAUD is fitted on the payments of segments of the same customer type, then
    of all segments (with their own budgets and rules), with a warning; if there are no honest
    payments there either — base_config thresholds. Where each threshold came from:
    fit_report.segments[].threshold_source, fitted_on, levels.
    If a budget is unreachable on history at any threshold (e.g. honest payments score exactly 1.0
    or the rules on facts alone exceed the budget), the action is not assigned, and the budget is
    written to fit_report.segments[].unreachable_budgets and fit_report.warnings.
    """
    return _fit.fit_thresholds(payment_table_dir, fraud_scores, base_config, models=models, version=version, now=now)


def simulate(payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig) -> ThresholdFitReport:
    """POST /v1/settings/decision-config/simulate: run the configuration on history without
    fitting — intervention shares per segment, HOLD per day, saved EUR; exceeded budgets go to
    unreachable_budgets and warnings. Threshold origin comes from config.fit_report if the
    segment's thresholds were not changed since fitting, otherwise threshold_source=config;
    warnings list coinciding thresholds, thresholds below the threshold_fit lower bounds, and
    segments that fitting would take from the pooled fit."""
    return _fit.simulate(payment_table_dir, fraud_scores, config)


def check_control_case(
    case: ControlCase, record: DecisionRecord, config: DecisionConfig | None = None
) -> ControlCaseResult:
    """Compare the decision with the control case's expectation (ControlCase.check). With
    ``config`` the result shows the segment threshold at the expectation boundary
    (ControlCaseResult.threshold)."""
    return _decide.check_control_case(case, record, config)
