"""Decisions: POST /v1/serving/decisions, customer answers, payment outcome."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import AwareDatetime, BaseModel, Field

from ti.api.deps import DataSvc
from ti.api.pipeline import dump
from ti.api.routes.monitoring import schedule_check
from ti.contracts import ChallengeAnswer, DecisionResponse, PaymentRequest

router = APIRouter(tags=["serving-decisions"])


class AnswersRequest(BaseModel):
    answers: list[ChallengeAnswer] = Field(min_length=1)


class OutcomeRequest(BaseModel):
    """Body of POST /v1/serving/payments/{payment_id}/outcome: what happened to the payment order and when."""

    outcome: Literal["EXECUTED", "CANCELLED", "REJECTED"]
    occurred_at: AwareDatetime


@router.post("/v1/serving/decisions", response_model=DecisionResponse)
def decide(req: PaymentRequest, svc: DataSvc) -> DecisionResponse:
    """``decision`` is what the service decided; ``applied_action`` is what the bank should apply (SHADOW → ALLOW).
    Models not loaded or the model failed → 503 ``not_ready`` with the reason; nothing is written to the journal.
    After the decision, the retraining policy is checked if it is due (in the background; the response does not wait for it)."""
    out = svc.engine.decide(req)
    schedule_check(svc)
    return DecisionResponse.of(out)


@router.post("/v1/serving/decisions/{decision_id}/answers", response_model=DecisionResponse)
def answers(decision_id: str, body: AnswersRequest, svc: DataSvc) -> DecisionResponse:
    """Models not loaded → 503 ``not_ready`` (answers are applied by the release engine)."""
    return DecisionResponse.of(svc.engine.answer(decision_id, body.answers))


@router.post("/v1/serving/payments/{payment_id}/outcome")
def payment_outcome(payment_id: str, body: OutcomeRequest, svc: DataSvc) -> dict[str, Any]:
    """Outcome of the payment order after the decision. EXECUTED for a stopped payment (CHALLENGE /
    COOLING_OFF / HOLD) adds it to the history of the customer and the recipient; CANCELLED / REJECTED
    clear the pending state. Idempotent: the same outcome again → repeated=true; a different one → 409."""
    return dump(svc.record_outcome(payment_id, body.outcome, body.occurred_at))
