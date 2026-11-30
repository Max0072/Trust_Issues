"""Решения: POST /v1/serving/decisions, ответы клиента, исход платежа."""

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
    """Тело POST /v1/serving/payments/{payment_id}/outcome: что стало с поручением и когда."""

    outcome: Literal["EXECUTED", "CANCELLED", "REJECTED"]
    occurred_at: AwareDatetime


@router.post("/v1/serving/decisions", response_model=DecisionResponse)
def decide(req: PaymentRequest, svc: DataSvc) -> DecisionResponse:
    """``decision`` — что решил сервис; ``applied_action`` — что применить банку (SHADOW → ALLOW).
    Модели не загружены или модель упала → 503 ``not_ready`` с причиной, в журнал ничего не пишется.
    После решения — проверка политики переобучения, если пора (в фоне, ответ её не ждёт)."""
    out = svc.engine.decide(req)
    schedule_check(svc)
    return DecisionResponse.of(out)


@router.post("/v1/serving/decisions/{decision_id}/answers", response_model=DecisionResponse)
def answers(decision_id: str, body: AnswersRequest, svc: DataSvc) -> DecisionResponse:
    """Модели не загружены → 503 ``not_ready`` (ответы применяет движок выпуска)."""
    return DecisionResponse.of(svc.engine.answer(decision_id, body.answers))


@router.post("/v1/serving/payments/{payment_id}/outcome")
def payment_outcome(payment_id: str, body: OutcomeRequest, svc: DataSvc) -> dict[str, Any]:
    """Исход поручения после решения. EXECUTED для остановленного платежа (CHALLENGE /
    COOLING_OFF / HOLD) вводит его в историю клиента и получателя; CANCELLED / REJECTED
    снимают ожидание. Идемпотентно: тот же исход повторно → repeated=true; другой → 409."""
    return dump(svc.record_outcome(payment_id, body.outcome, body.occurred_at))
