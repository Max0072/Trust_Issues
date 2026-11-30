"""Payment decision, customer answers, control cases, journal write."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

from ti.contracts import (
    Action,
    ChallengeAnswer,
    ContractMismatch,
    ControlCase,
    ControlCaseResult,
    Decision,
    DecisionConfig,
    DecisionEventType,
    DecisionMode,
    DecisionRecord,
    FlowId,
    ModelName,
    OnlineSnapshot,
    OverrideCode,
    PaymentAction,
    PaymentRequest,
    Prediction,
    Question,
    Reason,
    ReasonCode,
    SegmentPolicy,
    append_decision_records,
    applied_action_for,
    format_model_version,
    render_reason_text,
)
from ti.contracts.decision_api import ClientQuestion
from ti.decision._rules import choose_flow, evaluate, scam_type_guess, segment_by_name

PA = PaymentAction


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(timezone.utc)


def _rule_reason(code: ReasonCode) -> Reason:
    return Reason(code=code, weight=1.0, text=render_reason_text(code))


def with_fallback_reason(action: PaymentAction, reasons: list[Reason]) -> list[Reason]:
    """A customer is never stopped without an explanation: a decision above ALLOW with no specific
    reason (the contributor reason conditions are not met — the risk built up from many small
    contributions) gets the generic UNUSUAL_COMBINATION. With a specific reason or ALLOW, the list
    is returned as is."""
    if reasons or PaymentAction(action) == PaymentAction.ALLOW:
        return reasons
    return [Reason(code=ReasonCode.UNUSUAL_COMBINATION, weight=0.0,
                   text=render_reason_text(ReasonCode.UNUSUAL_COMBINATION))]


def _check_prediction(pred: Prediction | None, name: ModelName, expected: str) -> None:
    if pred is None:
        return
    if pred.model_name != name:
        raise ContractMismatch(f"expected a score from model {name}, got {pred.model_name}")
    if pred.model_version != expected:
        raise ContractMismatch(
            f"score from model {pred.model_version}, but the decision configuration is built for {expected}"
        )


def build_action(
    decision: PaymentAction,
    segment: SegmentPolicy | None,
    has_trusted_contact: bool,
    flow: FlowId | None,
) -> Action:
    notify_from = segment.notify_trusted_contact_from if segment is not None else PA.COOLING_OFF
    return Action(
        type=decision,
        flow_id=flow if decision.at_least(PA.CHALLENGE) else None,
        cooling_off_hours=(
            segment.cooling_off_hours if segment is not None and decision.at_least(PA.COOLING_OFF) else None
        ),
        notify_trusted_contact=bool(has_trusted_contact and decision.at_least(notify_from)),
    )


def client_questions(config: DecisionConfig, flow: FlowId | None) -> list[ClientQuestion] | None:
    """The flow's questions for the customer (without the "alarming answer" mark); no flow → None."""
    if flow is None:
        return None
    questions = config.challenge.flows.get(flow)
    if questions is None:
        return None
    return [ClientQuestion(question_id=q.question_id, text=q.text, answer_type=q.answer_type,
                           options=[o.code for o in q.answers]) for q in questions]


def intervention_fields(action: Action, config: DecisionConfig, at: datetime) -> dict:
    """Decision fields for enforcement: questions and answer deadline (CHALLENGE), "can confirm
    from" (COOLING_OFF). ``at`` is the moment the period starts (the decision or the customer's
    answer)."""
    out: dict = {"questions": None, "expires_after_minutes": None, "expires_at": None, "can_confirm_from": None}
    if action.type == PA.CHALLENGE:
        ttl = config.challenge.expires_after_minutes
        out.update(questions=client_questions(config, action.flow_id), expires_after_minutes=ttl,
                   expires_at=at + timedelta(minutes=ttl))
    elif action.type == PA.COOLING_OFF and action.cooling_off_hours is not None:
        out["can_confirm_from"] = at + timedelta(hours=action.cooling_off_hours)
    return out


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
    facts = snapshot.facts
    if snapshot.payment_id != request.payment_id:
        raise ValueError(f"snapshot {snapshot.payment_id} does not belong to payment {request.payment_id}")
    own = facts.is_own_account
    if fraud is None and not own:
        raise ValueError(f"{request.payment_id}: no score from model 1; without it a decision is made only "
                         "for transfers to the customer's own account")
    _check_prediction(fraud, ModelName.FRAUD, config.models.fraud)
    _check_prediction(scam_type, ModelName.SCAM_TYPE, config.models.scam_type)

    score = fraud.probability if (fraud is not None and not own) else None
    out = evaluate(facts, score, config, request.payment_id)

    reasons: list[Reason] = list(fraud.reasons) if (fraud is not None and not own) else []
    if out.watchlist_hit:
        reasons = [_rule_reason(ReasonCode.PAYEE_ON_WATCHLIST), *reasons]
    reasons = with_fallback_reason(out.final_action, reasons)

    # DecisionRecord.degraded: some customer data was not found (snapshot.missing); models were called
    degraded = bool(snapshot.missing)
    shadow = config.mode == DecisionMode.SHADOW or request.mode == DecisionMode.SHADOW
    did = decision_id or f"dec_{uuid.uuid4().hex[:16]}"
    flow = choose_flow(config, scam_type)
    created_at = _now(now)
    action = build_action(out.final_action, out.segment, facts.has_trusted_contact, flow)
    decision = Decision(
        decision_id=did,
        payment_id=request.payment_id,
        decision=out.final_action,
        risk_score=fraud.probability if fraud is not None else 0.0,
        reasons=reasons[:3],
        scam_type_guess=scam_type_guess(scam_type if not own else None),
        action=action,
        override=out.override,
        model_version=format_model_version(config.models, config.version),
        mode=DecisionMode.SHADOW if shadow else DecisionMode.LIVE,
        latency_ms=0,
        **intervention_fields(action, config, created_at),
    )
    return DecisionRecord(
        event_type=DecisionEventType.DECISION,
        decision_id=did,
        payment_id=request.payment_id,
        created_at=created_at,
        request=request,
        feature_set_version=snapshot.feature_set_version,
        features=dict(snapshot.features),
        facts=facts,
        degraded=degraded,
        fraud=fraud,
        scam_type=scam_type,
        segment=out.segment.name if out.segment is not None else None,
        threshold_action=out.threshold_action,
        applied_rules=list(out.applied_rules),
        holdout=out.holdout,
        model_action=out.model_action,
        decision=decision,
        models=config.models,
        decision_config_version=config.version,
    )


def _flow_questions(config: DecisionConfig, flow: FlowId) -> dict[str, Question]:
    questions = config.challenge.flows.get(flow)
    if questions is None:
        raise ValueError(f"decision_config {config.version}: no question flow {flow}")
    return {q.question_id: q for q in questions}


def apply_challenge_answers(
    record: DecisionRecord,
    answers: Sequence[ChallengeAnswer],
    config: DecisionConfig,
    *,
    now: datetime | None = None,
) -> DecisionRecord:
    flow = record.decision.action.flow_id or config.challenge.default_flow
    questions = _flow_questions(config, flow)
    alarming = False
    for a in answers:
        q = questions.get(a.question_id)
        if q is None:
            raise ValueError(f"question {a.question_id!r} is not in flow {flow}")
        option = next((o for o in q.answers if o.code == a.value), None)
        if option is None:
            raise ValueError(f"answer {a.value!r} is not an option of question {a.question_id!r}")
        alarming = alarming or option.alarming

    current = record.decision.decision
    new = PA.max(current, config.challenge.alarming_answer_action) if alarming else current
    applied = list(record.applied_rules)
    override = record.decision.override
    reasons = list(record.decision.reasons)
    if alarming:
        if OverrideCode.CUSTOMER_ANSWER not in applied:
            applied.append(OverrideCode.CUSTOMER_ANSWER)
        if new != current:
            override = OverrideCode.CUSTOMER_ANSWER
        if all(r.code != ReasonCode.CUSTOMER_ANSWER for r in reasons):
            reasons = [_rule_reason(ReasonCode.CUSTOMER_ANSWER), *reasons]
        reasons = [r for r in reasons if r.code != ReasonCode.UNUSUAL_COMBINATION]  # a specific reason exists

    segment = segment_by_name(config, record.segment)
    action = build_action(new, segment, record.facts.has_trusted_contact, flow)
    if segment is None and record.decision.action.cooling_off_hours is not None and new.at_least(PA.COOLING_OFF):
        action = action.model_copy(update={"cooling_off_hours": record.decision.action.cooling_off_hours})

    at = _now(now)
    update: dict = {"decision": new, "override": override, "reasons": reasons[:3], "action": action,
                    "applied_action": applied_action_for(new, record.decision.mode)}
    if new != current:  # decision raised: questions and answer deadline no longer apply; pause runs from the answer
        update.update(intervention_fields(action, config, at))
    decision = record.decision.model_copy(update=update)
    return record.model_copy(
        update={
            "event_type": DecisionEventType.CHALLENGE_ANSWERED,
            "created_at": at,
            "applied_rules": applied,
            "decision": decision,
            "challenge_answers": [
                *record.challenge_answers,
                *(a.model_dump(mode="json") for a in answers),
            ],
        },
        deep=True,
    )


def boundary_threshold(case: ControlCase, segment: SegmentPolicy | None) -> float | None:
    """The segment's risk_score threshold at the case's expectation boundary (see
    ControlCaseResult.threshold)."""
    if segment is None:
        return None
    if case.expect_at_least is not None:
        mins = [t.min for t in segment.thresholds if t.action.at_least(case.expect_at_least)]
    elif case.expect_at_most is not None:
        mins = [t.min for t in segment.thresholds if t.action.rank > case.expect_at_most.rank]
    else:
        return None
    return float(min(mins)) if mins else None


def check_control_case(
    case: ControlCase, record: DecisionRecord, config: DecisionConfig | None = None
) -> ControlCaseResult:
    if record.payment_id != case.request.payment_id:
        raise ValueError(f"record {record.payment_id} does not belong to case {case.case_id}")
    action = record.decision.decision
    passed = case.check(action)
    expect = []
    if case.expect_at_least is not None:
        expect.append(f">= {case.expect_at_least}")
    if case.expect_at_most is not None:
        expect.append(f"<= {case.expect_at_most}")
    rules = ",".join(r.value for r in record.applied_rules) or "-"
    cfg_version = config.version if config is not None else record.decision_config_version
    threshold = None
    if config is not None and not record.facts.is_own_account:
        threshold = boundary_threshold(case, segment_by_name(config, record.segment))
    thr_text = ""
    if threshold is not None:
        thr_text = (f" (threshold {'>=' if case.expect_at_least is not None else '<'} {threshold:.4f})")
    detail = (
        f"{'OK' if passed else 'FAIL'}: decision {action} (expected {' and '.join(expect) or 'any'}); "
        f"risk_score={record.decision.risk_score:.4f}{thr_text}, by thresholds {record.threshold_action}, "
        f"segment {record.segment}, rules {rules}"
        + (f", settings {cfg_version}" if cfg_version else "")
        + (", holdout" if record.holdout else "")
        + (", some customer data missing" if record.degraded else "")
    )
    return ControlCaseResult(
        case_id=case.case_id,
        passed=passed,
        decision=action,
        expect_at_least=case.expect_at_least,
        expect_at_most=case.expect_at_most,
        risk_score=record.decision.risk_score,
        threshold_action=record.threshold_action,
        override=record.decision.override,
        segment=record.segment,
        threshold=threshold,
        decision_config_version=cfg_version,
        detail=detail,
    )


def log_decision(log_dir: Path, record: DecisionRecord) -> int:
    """Write the decision to the decision journal (<log_dir>/<YYYY-MM-DD>.jsonl)."""
    return append_decision_records(log_dir, [record])
