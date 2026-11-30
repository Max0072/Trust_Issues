"""Core of the decision layer: segment, thresholds, rules on facts, holdout.

Shared functions for ``decide`` (online), ``fit_thresholds`` and ``simulate`` (history),
so that the decision on history is computed exactly as in production.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from ti.contracts import (
    DecisionConfig,
    FlowId,
    OverrideCode,
    PaymentAction,
    PaymentFacts,
    Prediction,
    ScamType,
    ScamTypeGuess,
    SegmentPolicy,
)

PA = PaymentAction


@dataclass(frozen=True)
class RuleOutcome:
    """Decision-layer outcome for one payment (without building a Decision)."""

    segment: SegmentPolicy | None
    threshold_action: PaymentAction | None
    """Threshold decision before rules; None only for a transfer to own account (model not called)."""
    model_action: PaymentAction
    """What the model together with the rules would decide (differs from final_action for holdout)."""
    final_action: PaymentAction
    applied_rules: list[OverrideCode] = field(default_factory=list)
    override: OverrideCode | None = None
    holdout: bool = False
    watchlist_hit: bool = False


def select_segment(config: DecisionConfig, facts: PaymentFacts) -> SegmentPolicy:
    for seg in config.segments:
        if facts.customer_type in seg.match.customer_types and facts.protection_mode in seg.match.protection_modes:
            return seg
    raise ValueError(
        f"decision_config {config.version}: no segment for customer_type={facts.customer_type}, "
        f"protection_mode={facts.protection_mode}"
    )


def try_segment(config: DecisionConfig, facts: PaymentFacts) -> SegmentPolicy | None:
    try:
        return select_segment(config, facts)
    except ValueError:
        return None


def segment_by_name(config: DecisionConfig, name: str | None) -> SegmentPolicy | None:
    for seg in config.segments:
        if seg.name == name:
            return seg
    return None


def threshold_action(segment: SegmentPolicy, risk_score: float) -> PaymentAction:
    for t in segment.thresholds:
        if risk_score >= t.min:
            return t.action
    # The SegmentPolicy validator guarantees the last threshold has min=0; only score < 0 gets here.
    return segment.thresholds[-1].action


def holdout_point(payment_id: str) -> float:
    """sha256(payment_id) → a number in [0, 1)."""
    digest = hashlib.sha256(payment_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def is_holdout(payment_id: str, holdout_share: float) -> bool:
    return holdout_point(payment_id) < holdout_share


def materiality_capped(facts: PaymentFacts, segment: SegmentPolicy, config: DecisionConfig) -> bool:
    """Amount below the materiality threshold and no exceptions (crypto/EMI, foreign, high mule_score)."""
    if facts.amount_eur >= segment.materiality_min_amount_eur:
        return False
    exc = config.materiality_exceptions
    if facts.payee_institution_type in exc.institution_types:
        return False
    if exc.foreign_payee and facts.payee_country_differs is True:
        return False
    if facts.payee_mule_score is not None and facts.payee_mule_score >= exc.payee_mule_score_min:
        return False
    return True


def watchlist_rule(
    facts: PaymentFacts, segment: SegmentPolicy, config: DecisionConfig
) -> tuple[PaymentAction, OverrideCode] | None:
    if not facts.payee_on_watchlist:
        return None
    if (
        facts.payee_established
        and facts.payee_is_internal
        and facts.amount_eur < segment.materiality_min_amount_eur
    ):
        return config.watchlist.established_payee_action, OverrideCode.WATCHLIST_ESTABLISHED_PAYEE
    return config.watchlist.action, OverrideCode.PAYEE_ON_WATCHLIST


def apply_rules(
    thr: PaymentAction,
    facts: PaymentFacts,
    segment: SegmentPolicy,
    config: DecisionConfig,
    *,
    holdout: bool,
) -> RuleOutcome:
    """Steps 3–5 of the order: materiality, watchlist, holdout. ``thr`` is model 1's threshold action."""
    applied: list[OverrideCode] = []
    override: OverrideCode | None = None
    model = thr

    # The cap is recorded in applied_rules when the threshold decision reached it (>= WARN);
    # override only if the cap actually lowered the decision.
    if thr.at_least(PA.WARN) and materiality_capped(facts, segment, config):
        applied.append(OverrideCode.MATERIALITY_CAP)
        capped = PA.min(model, PA.WARN)
        if capped != model:
            override = OverrideCode.MATERIALITY_CAP
            model = capped

    hard = PA.ALLOW
    wl = watchlist_rule(facts, segment, config)
    if wl is not None:
        action, code = wl
        applied.append(code)
        hard = action
        if action.rank >= model.rank:
            override = code
        model = PA.max(model, action)

    final = model
    if holdout:
        applied.append(OverrideCode.HOLDOUT)
        final = hard
        if final != model:
            override = OverrideCode.HOLDOUT

    return RuleOutcome(
        segment=segment,
        threshold_action=thr,
        model_action=model,
        final_action=final,
        applied_rules=applied,
        override=override,
        holdout=holdout,
        watchlist_hit=wl is not None,
    )


def evaluate(
    facts: PaymentFacts,
    risk_score: float | None,
    config: DecisionConfig,
    payment_id: str,
    *,
    holdout: bool | None = None,
) -> RuleOutcome:
    """The full decision-layer order without customer answers."""
    if facts.is_own_account:
        action = config.own_account_action
        return RuleOutcome(
            segment=try_segment(config, facts),
            threshold_action=None,
            model_action=action,
            final_action=action,
            applied_rules=[OverrideCode.OWN_ACCOUNT],
            override=OverrideCode.OWN_ACCOUNT,
        )
    if risk_score is None:
        raise ValueError(f"{payment_id}: no score from model 1; without it only own-account transfers are decided")
    segment = select_segment(config, facts)
    hold = is_holdout(payment_id, config.holdout_share) if holdout is None else holdout
    return apply_rules(threshold_action(segment, risk_score), facts, segment, config, holdout=hold)


# ---------------------------------------------------------------------------
# Question flow
# ---------------------------------------------------------------------------


def top_scam_class(scam_type: Prediction | None) -> str | None:
    if scam_type is None:
        return None
    if scam_type.top_class:
        return scam_type.top_class
    if scam_type.class_probabilities:
        return max(scam_type.class_probabilities.items(), key=lambda kv: kv[1])[0]
    return None


def scam_type_guess(scam_type: Prediction | None) -> ScamTypeGuess:
    cls = top_scam_class(scam_type)
    try:
        return ScamTypeGuess(cls) if cls is not None else ScamTypeGuess.UNKNOWN
    except ValueError:
        return ScamTypeGuess.UNKNOWN


def choose_flow(config: DecisionConfig, scam_type: Prediction | None) -> FlowId:
    """Flow for the most likely scam type; PURCHASE and OTHER → general_scam (via scam_type_flows)."""
    cls = top_scam_class(scam_type)
    try:
        st = ScamType(cls) if cls is not None else None
    except ValueError:
        st = None
    if st is None:
        return config.challenge.default_flow
    return config.challenge.scam_type_flows.get(st, config.challenge.default_flow)
