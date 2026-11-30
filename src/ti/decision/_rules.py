"""Ядро слоя решений: сегмент, пороги, правила на фактах, holdout.

Общие функции для ``decide`` (онлайн), ``fit_thresholds`` и ``simulate`` (история),
чтобы решение на истории считалось ровно так же, как в работе.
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
    """Итог слоя решений для одного платежа (без оформления Decision)."""

    segment: SegmentPolicy | None
    threshold_action: PaymentAction | None
    """Решение по порогам до правил; None — только для перевода на свой счёт (модель не вызывается)."""
    model_action: PaymentAction
    """Что решила бы модель вместе с правилами (для holdout отличается от final_action)."""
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
    # Валидатор SegmentPolicy гарантирует последний порог min=0; сюда попадает только score < 0.
    return segment.thresholds[-1].action


def holdout_point(payment_id: str) -> float:
    """sha256(payment_id) → число в [0, 1)."""
    digest = hashlib.sha256(payment_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def is_holdout(payment_id: str, holdout_share: float) -> bool:
    return holdout_point(payment_id) < holdout_share


def materiality_capped(facts: PaymentFacts, segment: SegmentPolicy, config: DecisionConfig) -> bool:
    """Сумма ниже порога существенности и нет исключений (крипто/EMI, зарубеж, высокий mule_score)."""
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
    """Пункты 3–5 порядка: существенность, watchlist, holdout. ``thr`` — действие по порогам модели 1."""
    applied: list[OverrideCode] = []
    override: OverrideCode | None = None
    model = thr

    # Потолок записывается в applied_rules, когда решение по порогам дошло до него (>= WARN);
    # override — только если потолок действительно понизил решение.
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
    """Полный порядок слоя решений без ответов клиента."""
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
# Сценарий вопросов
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
    """Сценарий по самому вероятному типу схемы; PURCHASE и OTHER → general_scam (через scam_type_flows)."""
    cls = top_scam_class(scam_type)
    try:
        st = ScamType(cls) if cls is not None else None
    except ValueError:
        st = None
    if st is None:
        return config.challenge.default_flow
    return config.challenge.scam_type_flows.get(st, config.challenge.default_flow)
