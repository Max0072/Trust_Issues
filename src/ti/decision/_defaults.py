"""Starting decision configuration (system-design.md, YAML decision_config)."""

from __future__ import annotations

from datetime import datetime, timezone

from ti.contracts import (
    AccountAction,
    AccountPolicy,
    AccountThreshold,
    AnswerOption,
    Budgets,
    ChallengePolicy,
    ConfigStatus,
    CustomerType,
    DecisionConfig,
    DecisionMode,
    FlowId,
    MaterialityExceptions,
    ModelVersions,
    PaymentAction,
    ProtectionMode,
    Question,
    ScamType,
    SegmentMatch,
    SegmentPolicy,
    Threshold,
    WatchlistRule,
)

PA = PaymentAction


def _thresholds() -> list[Threshold]:
    return [
        Threshold(min=0.62, action=PA.HOLD),
        Threshold(min=0.31, action=PA.COOLING_OFF),
        Threshold(min=0.12, action=PA.CHALLENGE),
        Threshold(min=0.04, action=PA.WARN),
        Threshold(min=0.0, action=PA.ALLOW),
    ]


def _q(question_id: str, text: str, answers: list[str]) -> Question:
    """An answer marked with "!" in the system-design YAML is alarming."""
    return Question(
        question_id=question_id,
        text=text,
        answers=[AnswerOption(code=a.lstrip("!"), alarming=a.startswith("!")) for a in answers],
    )


CALLED_BY = ("called_by", "Did someone call you and ask you to transfer money?", ["no", "!bank_police_support", "other_person"])
HELPER = ("helper", "Is someone helping you with this transfer?", ["no", "relative", "!remote_access"])
PURPOSE = "What is this transfer for?"


def default_flows() -> dict[FlowId, list[Question]]:
    return {
        FlowId.SAFE_ACCOUNT_SCAM: [
            _q(*CALLED_BY),
            _q("purpose", PURPOSE, ["purchase", "family", "!safe_or_new_account", "other"]),
            _q(*HELPER),
        ],
        FlowId.INVESTMENT_SCAM: [
            _q("purpose", PURPOSE, ["own_account", "purchase", "!promised_income_or_recovery", "other"]),
            _q(*HELPER),
        ],
        FlowId.ROMANCE_SCAM: [
            _q("met_payee", "Have you met the recipient in person?", ["yes", "!online_only"]),
            _q("purpose", PURPOSE, ["family", "purchase", "!promised_income_or_recovery", "other"]),
        ],
        FlowId.INVOICE_CHANGE: [
            _q("details_source", "Where did you get these payment details?", ["contract_or_known", "!new_details_by_message"]),
        ],
        FlowId.GENERAL_SCAM: [
            _q(*CALLED_BY),
            _q(
                "purpose",
                PURPOSE,
                ["purchase", "family", "!safe_or_new_account", "!promised_income_or_recovery", "other"],
            ),
        ],
    }


SCAM_TYPE_FLOWS: dict[ScamType, FlowId] = {
    ScamType.SAFE_ACCOUNT: FlowId.SAFE_ACCOUNT_SCAM,
    ScamType.INVESTMENT: FlowId.INVESTMENT_SCAM,
    ScamType.ROMANCE: FlowId.ROMANCE_SCAM,
    ScamType.INVOICE: FlowId.INVOICE_CHANGE,
    ScamType.PURCHASE: FlowId.GENERAL_SCAM,
    ScamType.OTHER: FlowId.GENERAL_SCAM,
}


def default_config(models: ModelVersions, *, version: str, created_at: datetime | None = None) -> DecisionConfig:
    segments = [
        SegmentPolicy(
            name="retail_enhanced",
            match=SegmentMatch(customer_types=[CustomerType.RETAIL], protection_modes=[ProtectionMode.ENHANCED]),
            budgets=Budgets(challenge_or_above=0.04, cooling_off_or_above=0.02, hold_cases_per_day=10),
            thresholds=_thresholds(),
            materiality_min_amount_eur=1000.0,
            cooling_off_hours=48,
        ),
        SegmentPolicy(
            name="sme_payment",
            match=SegmentMatch(
                customer_types=[CustomerType.SME, CustomerType.CORPORATE],
                protection_modes=[ProtectionMode.STANDARD, ProtectionMode.ENHANCED],
            ),
            budgets=Budgets(challenge_or_above=0.02, cooling_off_or_above=0.01, hold_cases_per_day=10),
            thresholds=_thresholds(),
            materiality_min_amount_eur=5000.0,
            cooling_off_hours=24,
        ),
        SegmentPolicy(
            name="retail_payment",
            match=SegmentMatch(customer_types=[CustomerType.RETAIL], protection_modes=[ProtectionMode.STANDARD]),
            budgets=Budgets(challenge_or_above=0.02, cooling_off_or_above=0.01, hold_cases_per_day=40),
            thresholds=_thresholds(),
            materiality_min_amount_eur=1000.0,
            cooling_off_hours=24,
        ),
    ]
    return DecisionConfig(
        version=version,
        created_at=created_at or datetime.now(timezone.utc),
        status=ConfigStatus.DRAFT,
        mode=DecisionMode.LIVE,
        models=models,
        holdout_share=0.01,
        segments=segments,
        own_account_action=PA.ALLOW,
        materiality_exceptions=MaterialityExceptions(),
        watchlist=WatchlistRule(),
        challenge=ChallengePolicy(
            expires_after_minutes=30,
            alarming_answer_action=PA.HOLD,
            flows=default_flows(),
            scam_type_flows=dict(SCAM_TYPE_FLOWS),
            default_flow=FlowId.GENERAL_SCAM,
        ),
        account_policy=AccountPolicy(
            thresholds=[
                AccountThreshold(min=0.9, action=AccountAction.FREEZE_AND_REPORT),
                AccountThreshold(min=0.75, action=AccountAction.RESTRICT_OUTBOUND),
                AccountThreshold(min=0.5, action=AccountAction.HOLD_INBOUND),
                AccountThreshold(min=0.3, action=AccountAction.MONITOR),
            ],
            alerts_per_day=20,
            dismissed_suppress_days=30,
        ),
    )
