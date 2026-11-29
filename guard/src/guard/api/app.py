"""FastAPI guard: сборка lifecycle, cases, support, storage и core_client.

Маршруты банка (X-API-Key = GUARD_BANK_KEY): /v1/payments...
Маршруты оператора (X-API-Key = GUARD_OPERATOR_KEY, X-Operator = имя): /v1/cases..., /v1/operator-log,
POST /v1/payments/expire-due, GET /v1/payments/unscreened.

Ядро не дало решения по новому платежу (недоступно, таймаут, 5xx, 503 not_ready): при
GUARD_FAIL_MODE=open (по умолчанию) платёж пропускается без проверки — PASSED_UNSCREENED, запись
UnscreenedPayment, строка журнала ``unscreened``; при closed — 503. Уже остановленные платежи отказ
ядра не ослабляет: их правила и сроки действуют как раньше.
"""


import hashlib
import hmac
import json
import logging
import os
import re
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any, Callable, Literal

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from guard import cases as case_ops
from guard import lifecycle, support
from guard.api.settings import GuardSettings
from guard.contracts import (
    FINAL_TO_OUTCOME,
    Case,
    CaseFilter,
    CaseKind,
    CaseStatus,
    ChallengeAnswer,
    Conflict,
    CoreClient,
    CoreRejected,
    CoreUnavailable,
    FailMode,
    FinalState,
    FlowId,
    GuardError,
    GuardStore,
    MuleAlert,
    NotFound,
    OperatorDecision,
    OperatorLogEntry,
    OutcomeRejection,
    Page,
    PaymentAction,
    PaymentEvent,
    PaymentOp,
    PaymentRequest,
    PaymentStatus,
    Reason,
    ResolutionEffects,
    ScamTypeGuess,
    StoppedPayment,
    ClientQuestion,
    UnscreenedPayment,
    UnscreenedReason,
)
from guard.core_client import HttpCoreClient
from guard.storage import FileStore

log = logging.getLogger("guard.api")

_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_OPERATOR = re.compile(r"[^\x00-\x1f\x7f]{1,100}")
"""Проверяются через fullmatch: ``$`` пропустил бы перевод строки в конце."""

LogAction = Literal["create", "assign", "resolve", "takeover", "close", "expire_due", "core_rejected", "unscreened"]
RESERVED_PAYMENT_IDS = frozenset({"expire-due", "unscreened"})
"""Заняты маршрутами оператора под /v1/payments/: такой payment_id был бы недоступен."""

Clock = Callable[[], datetime]
Probe = Callable[[], tuple[str, str]]
"""Короткая проба готовности ядра: (состояние CoreLink, ошибка). См. HttpCoreClient.probe_ready."""

PROBE_TIMEOUT_S = 0.5
PROBE_TTL_S = 3.0
"""/healthz guard пробует ядро не чаще раза в PROBE_TTL_S; сама проба — не дольше PROBE_TIMEOUT_S."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Runtime:
    settings: GuardSettings
    store: GuardStore
    core: CoreClient
    clock: Clock = field(default=utc_now)
    probe: Probe | None = None
    """Проба ядра для /healthz; None — состояние связи только по вызовам ядра."""

    @classmethod
    def from_settings(cls, settings: GuardSettings) -> "Runtime":
        settings.validate()
        core = HttpCoreClient(settings.core_url, settings.core_key, settings.core_timeout_s)
        return cls(settings=settings, store=FileStore(settings.data_dir), core=core,
                   probe=lambda: core.probe_ready(PROBE_TIMEOUT_S))


# ---------------------------------------------------------------------------
# Тела и ответы
# ---------------------------------------------------------------------------


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnswersBody(_Body):
    answers: list[ChallengeAnswer] = Field(min_length=1)


class NewCaseBody(_Body):
    kind: Literal["MULE_ALERT"] = "MULE_ALERT"
    alert: MuleAlert
    priority: int | None = None


class AssignBody(_Body):
    assignee: str | None = Field(default=None, max_length=100)
    """По умолчанию — оператор из X-Operator."""


class ResolveBody(_Body):
    decision: OperatorDecision
    comment: str = Field(default="", max_length=2000)
    scam_type: str | None = None
    takeover: bool = False
    """Решить кейс, назначенный на другого оператора; пишется в журнал (action=takeover)."""


class ClientReason(BaseModel):
    """Причина для клиента: код из справочника ядра и текст ядра как есть. Язык интерфейс
    выбирает сам по коду; вес модели клиенту не показывается."""

    code: str
    text: str


class ClientDisplay(BaseModel):
    """Что показать клиенту. Тексты ядра — как есть; интерфейс переводит по кодам
    (``reasons[].code``, ``questions[].question_id``, ``questions[].options``)."""

    warning: bool
    reasons: list[ClientReason] = Field(default_factory=list)
    flow_id: FlowId | None = None
    questions: list[ClientQuestion] = Field(default_factory=list)
    confirm_from: datetime | None = None
    """Пауза: подтвердить можно с этого момента."""
    expires_at: datetime | None = None


class PaymentView(BaseModel):
    payment_id: str
    decision_id: str | None
    """None — решения ядра нет (PASSED_UNSCREENED)."""
    status: PaymentStatus
    decision: PaymentAction | None
    """Что решило ядро; None — решения нет."""
    applied_action: PaymentAction | None
    """Что применяется; None — решения нет, платёж пропущен без проверки."""
    mode: str | None
    passes: bool
    """Платёж можно исполнять: ALLOW, подтверждён клиентом или пропущен без проверки (fail-open)."""
    unscreened_reason: UnscreenedReason | None = None
    """Только PASSED_UNSCREENED: core_unavailable / core_not_ready / core_timeout."""
    can_confirm: bool = False
    can_answer: bool = False
    can_request_review: bool = False
    show: ClientDisplay
    case_ids: list[str] = Field(default_factory=list)
    review_case_id: str | None = None
    final_at: datetime | None = None
    outcome_reported: bool | None = None
    outcome_error: str | None = None
    """Ядро отклонило исход (4xx): исход не доставлен и не повторяется."""
    undelivered: list[dict[str, str]] = Field(default_factory=list)
    """Что ещё не дошло до ядра и будет повторено: ``[{"what": "outcome", "message"}]``."""
    outcome_not_sent: str | None = None
    """Только PASSED_UNSCREENED: исход в ядро не шлётся — ядро платежа не видело или решения по нему нет."""


class UnscreenedItem(BaseModel):
    """Строка списка «пропущено без проверки» для оператора. Открытого IBAN нет."""

    payment_id: str
    customer_id: str
    debtor_account_id: str
    amount: float
    currency: str
    creditor_name: str | None
    requested_at: datetime
    passed_at: datetime
    unscreened_reason: UnscreenedReason
    core_error: str
    outcome_reported: bool
    outcome_error: str | None = None
    undelivered: bool
    """Исход EXECUTED ещё не доставлен в ядро (повтор при обращении или POST /v1/payments/expire-due)."""
    outcome_not_sent: str | None = None
    """Исход в ядро не шлётся: ядро платежа не видело или решения по нему нет (не ошибка, без повтора)."""


NOT_SENT_NEVER_SAW = "not sent: core never saw this payment"
NOT_SENT_NO_DECISION = "not sent: core has no decision for this payment"
_NEVER_SAW = frozenset({"core_unavailable", "core_not_ready"})
"""Причины, при которых запрос решения до ядра не дошёл или ядро его не приняло: исход слать некуда."""

_OUTCOME_PENDING = "исход EXECUTED не доставлен в ядро: повтор при обращении к платежу или POST /v1/payments/expire-due"


def _unscreened_view(u: UnscreenedPayment) -> PaymentView:
    return PaymentView(
        payment_id=u.payment_id, decision_id=None, status=PaymentStatus.PASSED_UNSCREENED, decision=None,
        applied_action=None, mode=None, passes=True, unscreened_reason=u.unscreened_reason,
        show=ClientDisplay(warning=False), final_at=u.passed_at, outcome_reported=u.outcome_reported,
        outcome_error=u.outcome_rejected.message if u.outcome_rejected is not None else None,
        undelivered=[{"what": "outcome", "message": _OUTCOME_PENDING}] if u.outcome_pending else [],
        outcome_not_sent=u.outcome_not_sent,
    )


def _unscreened_item(u: UnscreenedPayment) -> UnscreenedItem:
    return UnscreenedItem(
        payment_id=u.payment_id, customer_id=u.customer_id, debtor_account_id=u.debtor_account_id, amount=u.amount,
        currency=u.currency, creditor_name=u.creditor_name, requested_at=u.requested_at, passed_at=u.passed_at,
        unscreened_reason=u.unscreened_reason, core_error=u.core_error, outcome_reported=u.outcome_reported,
        outcome_error=u.outcome_rejected.message if u.outcome_rejected is not None else None,
        undelivered=u.outcome_pending, outcome_not_sent=u.outcome_not_sent,
    )


class PaymentCard(BaseModel):
    """Платёж в карточке оператора (GET /v1/cases/{id}): структурированные поля, без открытого IBAN."""

    payment_id: str
    decision_id: str
    customer_id: str
    debtor_account_id: str
    amount: float
    currency: str
    requested_at: datetime
    creditor_name: str | None = None
    creditor_country: str | None = None
    creditor_iban_masked: str | None = None
    """«•••• 1234», только если ядро вернуло последние 4 символа IBAN."""
    status: PaymentStatus
    core_decision: PaymentAction
    applied_action: PaymentAction
    mode: str
    risk_score: float
    scam_type_guess: ScamTypeGuess
    reasons: list[Reason] = Field(default_factory=list)
    """Причины ядра: код, вес, текст."""
    flow_id: FlowId | None = None
    questions: list[ClientQuestion] = Field(default_factory=list)
    answers: list[ChallengeAnswer] = Field(default_factory=list)
    confirm_from: datetime | None = None
    expires_at: datetime | None = None
    released_by_operator: bool = False
    notify_trusted_contact: bool = False
    """Ядро рекомендует связаться с доверенным лицом клиента; guard сам никого не уведомляет."""
    history: list[PaymentEvent] = Field(default_factory=list)
    final_at: datetime | None = None
    outcome_reported: bool | None = None
    outcome_rejected: OutcomeRejection | None = None


def _card(p: StoppedPayment, now: datetime) -> PaymentCard:
    return PaymentCard(
        payment_id=p.payment_id, decision_id=p.decision_id, customer_id=p.customer_id,
        debtor_account_id=p.debtor_account_id, amount=p.amount, currency=p.currency, requested_at=p.requested_at,
        creditor_name=p.creditor_name, creditor_country=p.creditor_country,
        creditor_iban_masked=f"•••• {p.creditor_iban_last4}" if p.creditor_iban_last4 else None,
        status=lifecycle.status(p, now), core_decision=p.core_decision, applied_action=p.action, mode=p.mode.value,
        risk_score=p.risk_score, scam_type_guess=p.scam_type_guess, reasons=list(p.reasons), flow_id=p.flow_id,
        questions=list(p.questions), answers=list(p.answers), confirm_from=p.confirm_from, expires_at=p.expires_at,
        released_by_operator=p.released_by_operator, notify_trusted_contact=p.notify_trusted_contact,
        history=list(p.history), final_at=p.final_at,
        outcome_reported=p.outcome_reported if p.final is not None else None,
        outcome_rejected=p.outcome_rejected,
    )


def _view(p: StoppedPayment, now: datetime) -> PaymentView:
    st = lifecycle.status(p, now)
    return PaymentView(
        payment_id=p.payment_id, decision_id=p.decision_id, status=st, decision=p.core_decision,
        applied_action=p.action, mode=p.mode.value, passes=st == PaymentStatus.CONFIRMED,
        can_confirm=lifecycle.can_confirm(p, now), can_answer=lifecycle.can_answer(p, now),
        can_request_review=lifecycle.can_request_review(p, now),
        show=ClientDisplay(
            warning=p.action != PaymentAction.ALLOW,
            reasons=[ClientReason(code=str(r.code), text=r.text) for r in p.reasons], flow_id=p.flow_id,
            questions=p.questions if lifecycle.can_answer(p, now) else [],
            confirm_from=p.confirm_from, expires_at=p.expires_at,
        ),
        case_ids=list(p.case_ids), review_case_id=p.review_case_id, final_at=p.final_at,
        outcome_reported=p.outcome_reported if p.final is not None else None,
        outcome_error=p.outcome_rejected.message if p.outcome_rejected is not None else None,
        undelivered=[{"what": "outcome", "message": _OUTCOME_PENDING.replace(" EXECUTED", "")}]
        if lifecycle.needs_outcome(p) else [],
    )


# ---------------------------------------------------------------------------
# Связь с ядром
# ---------------------------------------------------------------------------


@dataclass
class CoreLink:
    """Состояние связи с ядром (в памяти процесса) для /healthz: по последнему вызову ядра и по пробе
    GET /readyz из /healthz (не чаще раза в PROBE_TTL_S)."""

    state: Literal["unknown", "ok", "core_unavailable", "core_not_ready", "core_timeout"] = "unknown"
    at: datetime | None = None
    since: datetime | None = None
    """С какого момента держится текущее состояние."""
    error: str = ""


class _TrackedCore:
    """Клиент ядра, который отмечает исход каждого вызова в CoreLink. 4xx — ядро ответило: связь есть."""

    def __init__(self, core: CoreClient, link: CoreLink, clock: Clock) -> None:
        self._core, self._link, self._clock = core, link, clock

    def mark(self, state: str, error: str = "", decides: bool = True) -> None:
        if state == "ok" and not decides and self._link.state == "core_not_ready":
            return  # ядро отвечает, но решений по-прежнему не принимает: это знает только решение
        now = self._clock()
        if state != self._link.state:
            self._link.since = now
        self._link.state, self._link.at, self._link.error = state, now, error[:300]  # type: ignore[assignment]

    def _run(self, decides: bool, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            out = fn(*args)
        except CoreUnavailable as e:
            self.mark(e.reason, str(e))
            raise
        except CoreRejected:
            self.mark("ok", decides=decides)
            raise
        self.mark("ok", decides=decides)
        return out

    def decide(self, request: PaymentRequest) -> Any:
        return self._run(True, self._core.decide, request)

    def answer(self, decision_id: str, answers: Any) -> Any:
        return self._run(True, self._core.answer, decision_id, answers)

    def report_outcome(self, payment_id: str, outcome: Any, occurred_at: datetime) -> None:
        self._run(False, self._core.report_outcome, payment_id, outcome, occurred_at)

    def send_label(self, label: Any) -> None:
        self._run(False, self._core.send_label, label)

    def add_watchlist(self, entry: Any) -> None:
        self._run(False, self._core.add_watchlist, entry)

    def challenge_info(self, flow_id: FlowId) -> Any:
        return self._core.challenge_info(flow_id)  # ошибки не поднимает: состояние связи не меняет


# ---------------------------------------------------------------------------
# Сервис: операции поверх пакетов
# ---------------------------------------------------------------------------


class GuardService:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self.store = rt.store
        self.core_link = CoreLink()
        self._tracked = _TrackedCore(rt.core, self.core_link, rt.clock)
        self.core: CoreClient = self._tracked  # type: ignore[assignment]
        self._probe_lock = threading.Lock()
        self._probed_at: datetime | None = None
        self.policy = rt.settings.policy
        self.unscreened_since_start = 0
        """Сколько платежей пропущено без проверки с момента старта процесса."""
        self.last_mode: str | None = None
        """Режим (SHADOW/LIVE) последнего решения ядра, которое видел guard; в памяти процесса."""
        self.last_mode_at: datetime | None = None

    def now(self) -> datetime:
        return self.rt.clock()

    def probe_core(self) -> None:
        """Проба ядра для /healthz: не чаще раза в PROBE_TTL_S, без блокировки хранилища. Пока идёт
        чужая проба, отдаётся последнее известное состояние (запрос не ждёт)."""
        probe = self.rt.probe
        if probe is None:
            return
        now = self.now()
        if self._probed_at is not None and (now - self._probed_at).total_seconds() < PROBE_TTL_S:
            return
        if not self._probe_lock.acquire(blocking=False):
            return
        try:
            self._probed_at = now
            try:
                state, error = probe()
            except Exception as e:  # проба не должна ронять /healthz
                state, error = "core_unavailable", f"проба ядра: {e.__class__.__name__}"
            self._tracked.mark(state, error)  # readyz 200 — ядро решения принимает: снимает core_not_ready
        finally:
            self._probe_lock.release()

    def _saw_mode(self, mode: str) -> None:
        self.last_mode, self.last_mode_at = mode, self.now()

    # --- платёж: загрузка с ленивым истечением и досылкой исхода -------------
    #
    # Хранилище — один процесс, transaction() без отката (README, «Хранилище»). Поэтому порядок записей:
    #   * платёж пишется раньше своего кейса (номер кейса заранее в case_ids): сбой между записями даёт
    #     платёж со ссылкой на несуществующий кейс, а не кейс без платежа; _settle при следующем обращении
    #     (или POST /v1/payments/expire-due) создаёт кейс с этим номером;
    #   * resolve: ядро → решение закреплено в кейсе (sent.decision) → платёж (событие с case_id) →
    #     кейс HOLD, если нужен → журнал → кейс RESOLVED. Повтор после сбоя видит по case_id в истории
    #     платежа, что решение уже применено, и доделывает остальное.

    def _load(self, payment_id: str) -> StoppedPayment:
        p = self.store.get_payment(payment_id)
        if p is None:
            if self.store.get_unscreened(payment_id) is not None:
                raise Conflict(f"платёж {payment_id} пропущен без проверки (ядро не ответило): "
                               "он не остановлен, действий с ним нет")
            raise NotFound(f"остановленного платежа {payment_id} нет")
        return self._settle(p)

    def _settle(self, p: StoppedPayment) -> StoppedPayment:
        """Истечение срока, закрытие кейсов отменённого или истёкшего платежа, кейс для HOLD, досылка исхода."""
        p, changed = lifecycle.expire_if_due(p, self.now())
        if changed:
            log.info("платёж %s: срок истёк", p.payment_id)
            self.store.put_payment(p)
        if p.final in (FinalState.CANCELLED, FinalState.EXPIRED):
            self._close_cases(p, "платёж отменён клиентом" if p.final == FinalState.CANCELLED else "срок платежа истёк")
        p = self._ensure_hold_case(p)
        return self._report(p)

    def _report(self, p: StoppedPayment) -> StoppedPayment:
        """Сообщить ядру исход завершённого платежа. Ядро недоступно — повтор при следующем обращении
        или POST /v1/payments/expire-due. Ядро отклонило (4xx) — отдельное состояние и запись в журнал."""
        if not lifecycle.needs_outcome(p):
            return p
        assert p.final is not None and p.final_at is not None
        outcome = FINAL_TO_OUTCOME[p.final]
        try:
            self.core.report_outcome(p.payment_id, outcome, p.final_at)
        except CoreUnavailable:
            log.warning("платёж %s: исход %s не доставлен в ядро, повтор позже", p.payment_id, p.final.value)
            return p
        except CoreRejected as e:
            log.warning("платёж %s: ядро не приняло исход (%s)", p.payment_id, e.core_status)
            p = lifecycle.mark_outcome_rejected(p, e.core_status, str(e), self.now())
            self.store.put_payment(p)
            self._log("guard", None, "core_rejected", payment_id=p.payment_id,
                      comment=f"исход {outcome} не принят ядром (HTTP {e.core_status}): {str(e)[:300]}")
            return p
        p = lifecycle.mark_reported(p)
        self.store.put_payment(p)
        return p

    def _report_unscreened(self, u: UnscreenedPayment) -> UnscreenedPayment:
        """Исход EXECUTED пропущенного без проверки платежа — в ядро, только после таймаута (ядро могло
        принять решение): при core_unavailable / core_not_ready ядро платежа не видело и исход не шлётся
        (``outcome_not_sent``). Ядро всё ещё недоступно — отметка остаётся (``undelivered``), повтор при
        следующем обращении или expire-due; 404 — у ядра решения нет, исход не шлётся, это не ошибка;
        прочие 4xx — как у остановленных: ``outcome_rejected`` и запись core_rejected в журнале, без повтора."""
        if not u.outcome_pending:
            return u
        if u.unscreened_reason in _NEVER_SAW:  # записи до этой правки: исход тогда ещё пытались слать
            u = u.model_copy(update={"outcome_not_sent": NOT_SENT_NEVER_SAW})
            self.store.put_unscreened(u)
            return u
        now = self.now()
        try:
            self.core.report_outcome(u.payment_id, "EXECUTED", u.passed_at)
        except CoreUnavailable:
            log.warning("платёж %s (без проверки): исход не доставлен в ядро, повтор позже", u.payment_id)
            u = u.model_copy(update={"outcome_attempt_at": now})
        except CoreRejected as e:
            if e.core_status == 404:
                log.info("платёж %s (без проверки): у ядра нет решения по нему, исход не шлётся", u.payment_id)
                u = u.model_copy(update={"outcome_attempt_at": now, "outcome_not_sent": NOT_SENT_NO_DECISION})
                self.store.put_unscreened(u)
                return u
            log.warning("платёж %s (без проверки): ядро не приняло исход (%s)", u.payment_id, e.core_status)
            u = u.model_copy(update={"outcome_attempt_at": now, "outcome_rejected": OutcomeRejection(
                core_status=e.core_status, message=str(e)[:500], at=now)})
            self._log("guard", None, "core_rejected", payment_id=u.payment_id,
                      comment=f"исход EXECUTED (платёж без проверки) не принят ядром (HTTP {e.core_status}): "
                              f"{str(e)[:300]}")
        else:
            u = u.model_copy(update={"outcome_attempt_at": now, "outcome_reported": True})
        self.store.put_unscreened(u)
        return u

    def _pass_unscreened(self, req: PaymentRequest, fp: str, e: CoreUnavailable) -> PaymentView:
        """Fail-open: ядро не дало решения — платёж проходит без проверки. Запись, журнал, счётчик;
        кейса нет. Ядро платежа не видело (core_unavailable, core_not_ready) — исход не шлётся вовсе;
        после таймаута — позже (банк уже ждал GUARD_CORE_TIMEOUT_S): ядро могло успеть решить."""
        now = self.now()
        u = UnscreenedPayment(
            payment_id=req.payment_id, customer_id=req.customer_id, debtor_account_id=req.debtor_account_id,
            amount=req.amount, currency=req.currency, requested_at=req.requested_at, passed_at=now,
            creditor_name=req.creditor_name or None, unscreened_reason=e.reason, core_error=str(e)[:300],
            request_fingerprint=fp, outcome_not_sent=NOT_SENT_NEVER_SAW if e.reason in _NEVER_SAW else None,
        )
        self.store.put_unscreened(u)
        self.unscreened_since_start += 1
        self._log("guard", None, "unscreened", payment_id=u.payment_id,
                  comment=f"платёж пропущен без проверки ({e.reason}): {u.amount:.2f} {u.currency}, "
                          f"клиент {u.customer_id}; {str(e)[:200]}")
        log.warning("платёж %s пропущен без проверки: %s", u.payment_id, e.reason)
        return _unscreened_view(u)

    def list_unscreened(self, offset: int, limit: int) -> dict[str, Any]:
        with self.store.transaction():
            page = self.store.list_unscreened(offset, limit)
            return {"items": [_unscreened_item(u) for u in page.items], "total": page.total, "offset": page.offset,
                    "limit": page.limit, "since_start": self.unscreened_since_start,
                    "undelivered": len(self.store.undelivered_unscreened())}

    def _open_case(self, kind: CaseKind, p: StoppedPayment) -> StoppedPayment:
        """Новый кейс по платежу: сначала платёж с номером кейса, затем кейс. Номер из case_ids, по
        которому кейса нет (сбой между записями), используется повторно."""
        missing = next((cid for cid in p.case_ids if cid != p.review_case_id and self.store.get_case(cid) is None),
                       None)
        cid = missing or self.store.next_case_id()
        if missing is None:
            p = p.model_copy(update={"case_ids": [*p.case_ids, cid]})
            self.store.put_payment(p)
        self.store.put_case(case_ops.payment_case(cid, kind, p, self.now()))
        log.info("кейс %s (%s) по платежу %s", cid, kind.value, p.payment_id)
        return p

    def _ensure_hold_case(self, p: StoppedPayment, exclude: str | None = None,
                          kind: CaseKind | None = None) -> StoppedPayment:
        """Платёж в HOLD всегда в очереди: есть открытый кейс PAYMENT_HOLD или ALARMING_ANSWER (кроме
        ``exclude`` — кейса, который сейчас решается). Нет — создаётся (``kind``, иначе по последнему
        событию: тревожный ответ → ALARMING_ANSWER, остальное → PAYMENT_HOLD)."""
        if p.final is not None or p.action != PaymentAction.HOLD:
            return p
        hold_kinds = (CaseKind.PAYMENT_HOLD, CaseKind.ALARMING_ANSWER)
        found = [c for c in self.store.payment_cases(p.payment_id)
                 if c.kind in hold_kinds and c.case_id != exclude]
        if found:
            orphans = [c.case_id for c in found if c.case_id not in p.case_ids]
            if orphans:
                p = p.model_copy(update={"case_ids": [*p.case_ids, *orphans]})
                self.store.put_payment(p)
            return p
        if kind is None:
            raised = bool(p.history) and p.history[-1].event == "raised_by_answers"
            kind = CaseKind.ALARMING_ANSWER if raised else CaseKind.PAYMENT_HOLD
        return self._open_case(kind, p)

    def _close_cases(self, p: StoppedPayment, reason: str) -> None:
        for c in self.store.payment_cases(p.payment_id):
            self.store.put_case(case_ops.auto_close(c, reason, self.now()))
            self._log("guard", c.case_id, "close", payment_id=p.payment_id, comment=reason)
            log.info("кейс %s закрыт: %s", c.case_id, reason)

    def _fingerprint(self, req: PaymentRequest) -> str:
        """Отпечаток тела запроса банка. HMAC (ключ — ключ банка), чтобы по отпечатку на диске нельзя
        было перебором восстановить IBAN."""
        body = json.dumps(req.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        key = (self.rt.settings.bank_key or "guard-no-auth").encode()
        return hmac.new(key, body.encode(), hashlib.sha256).hexdigest()

    # --- банк ------------------------------------------------------------------
    def create_payment(self, req: PaymentRequest) -> PaymentView | dict[str, Any]:
        with self.store.transaction():
            fp = self._fingerprint(req)
            stored = self.store.get_payment(req.payment_id)
            unscreened = self.store.get_unscreened(req.payment_id) if stored is None else None
            prev = stored or unscreened
            if prev is not None:
                if prev.request_fingerprint is not None and not hmac.compare_digest(prev.request_fingerprint, fp):
                    raise Conflict(f"payment_id {req.payment_id} уже использован с другим телом запроса: "
                                   "реквизиты, сумма или другие поля отличаются; новый платёж — новый payment_id")
                if unscreened is not None:  # уже пропущен и исполняется банком: повтор отдаёт то же
                    return _unscreened_view(self._report_unscreened(unscreened))
                p = self._load(req.payment_id)
                return _view(p, self.now())
            try:
                core = self.core.decide(req)
                if core.decision.payment_id != req.payment_id:
                    raise CoreUnavailable("ядро вернуло решение по другому платежу")
            except CoreUnavailable as e:
                if self.rt.settings.fail_mode == FailMode.CLOSED:
                    raise
                return self._pass_unscreened(req, fp, e)
            d = core.decision
            self._saw_mode(d.mode.value)
            # Запасной путь: вопросы и срок из конфигурации решений, если их нет в ответе ядра
            no_ttl = core.applied_action == PaymentAction.CHALLENGE and core.expires_at is None \
                and core.expires_after_minutes is None
            need_info = d.action.flow_id is not None and lifecycle.is_stopping(core.applied_action) \
                and (core.questions is None or no_ttl)
            info = self.core.challenge_info(d.action.flow_id) if need_info and d.action.flow_id else None
            now = self.now()
            p = lifecycle.open_payment(req, core, info, self.policy, now)
            if p is None:
                log.info("платёж %s: применяется ALLOW (решение ядра %s)", req.payment_id, d.decision.value)
                return {
                    "payment_id": req.payment_id, "decision_id": d.decision_id, "status": PaymentStatus.ALLOWED,
                    "decision": d.decision, "applied_action": core.applied_action, "mode": d.mode.value,
                    "passes": True, "show": {"warning": False, "reasons": [], "questions": []},
                }
            p = p.model_copy(update={"request_fingerprint": fp})
            p = self._ensure_hold_case(p)  # HOLD: платёж с номером кейса, затем кейс
            self.store.put_payment(p)
            log.info("платёж %s: %s", p.payment_id, p.action.value)
            return _view(p, now)

    def get_payment(self, payment_id: str) -> PaymentView:
        with self.store.transaction():
            u = self.store.get_unscreened(payment_id)
            if u is not None:
                return _unscreened_view(self._report_unscreened(u))
            p = self._load(payment_id)
            return _view(p, self.now())

    def answers(self, payment_id: str, answers: list[ChallengeAnswer]) -> PaymentView:
        with self.store.transaction():
            p = self._load(payment_id)
            now = self.now()
            if not lifecycle.can_answer(p, now):
                raise Conflict(f"ответы не принимаются: {lifecycle.status(p, now).value}")
            core = self.core.answer(p.decision_id, answers)
            self._saw_mode(core.decision.mode.value)
            p, raised = lifecycle.apply_core_update(p, core, answers, self.policy, self.now())
            if raised:
                if p.action == PaymentAction.HOLD:
                    p = self._ensure_hold_case(p)
                elif not any(c.kind == CaseKind.ALARMING_ANSWER for c in self.store.payment_cases(payment_id)):
                    p = self._open_case(CaseKind.ALARMING_ANSWER, p)
            self.store.put_payment(p)
            return _view(p, self.now())

    def confirm(self, payment_id: str) -> PaymentView:
        with self.store.transaction():
            p = self._load(payment_id)
            p = lifecycle.confirm(p, self.now())
            self.store.put_payment(p)
            p = self._report(p)
            return _view(p, self.now())

    def cancel(self, payment_id: str) -> PaymentView:
        with self.store.transaction():
            p = self._load(payment_id)
            p = lifecycle.cancel(p, self.now())
            self.store.put_payment(p)
            p = self._settle(p)  # закрыть кейсы платежа и сообщить исход
            return _view(p, self.now())

    def review_request(self, payment_id: str) -> dict[str, Any]:
        with self.store.transaction():
            p = self._load(payment_id)
            now = self.now()
            existing = self.store.find_case(CaseKind.REVIEW_REQUEST, payment_id=payment_id)
            in_pause = lifecycle.can_request_review(p, now)
            new_id = ""
            if existing is None and in_pause:
                dangling = p.review_case_id is not None and self.store.get_case(p.review_case_id) is None
                new_id = p.review_case_id if dangling and p.review_case_id else self.store.next_case_id()
            case, created = support.review_case(p, in_cooling_off=in_pause, existing=existing,
                                                new_case_id=new_id, now=now)
            if created:
                ids = p.case_ids if case.case_id in p.case_ids else [*p.case_ids, case.case_id]
                p = p.model_copy(update={"review_case_id": case.case_id, "case_ids": ids, "updated_at": now})
                self.store.put_payment(p)  # сначала платёж, затем кейс
                self.store.put_case(case)
                log.info("кейс %s: клиент просит ускорить паузу %s", case.case_id, payment_id)
            return {"case_id": case.case_id, "created": created, "payment": _view(p, now)}

    # --- оператор ----------------------------------------------------------------
    def _case(self, case_id: str) -> Case:
        c = self.store.get_case(case_id)
        if c is None:
            raise NotFound(f"кейса {case_id} нет")
        return c

    def _log(self, operator: str, case_id: str | None, action: LogAction,
             decision: OperatorDecision | None = None, comment: str = "", payment_id: str | None = None) -> None:
        self.store.append_log(OperatorLogEntry(entry_id=f"log_{uuid.uuid4().hex[:16]}", at=self.now(),
                                               operator=operator, case_id=case_id, payment_id=payment_id,
                                               action=action, decision=decision, comment=comment))

    def get_case(self, case_id: str) -> dict[str, Any]:
        with self.store.transaction():
            c = self._case(case_id)
            payment = card = None
            if c.payment_id is not None and self.store.get_payment(c.payment_id) is not None:
                p = self._load(c.payment_id)
                c = self._case(case_id)  # _load мог закрыть кейс (платёж отменён или истёк)
                payment, card = _view(p, self.now()), _card(p, self.now())
            return {"case": c, "payment": payment, "card": card}

    def create_case(self, body: NewCaseBody, operator: str) -> tuple[Case, bool]:
        with self.store.transaction():
            existing = self.store.find_case(CaseKind.MULE_ALERT, alert_id=body.alert.alert_id, open_only=False)
            if existing is not None:
                return existing, False
            case = case_ops.mule_case(self.store.next_case_id(), body.alert, self.now(), body.priority)
            self.store.put_case(case)
            self._log(operator, case.case_id, "create", comment=f"алерт {body.alert.alert_id}")
            return case, True

    def assign(self, case_id: str, assignee: str, operator: str) -> Case:
        with self.store.transaction():
            c = case_ops.assign(self._case(case_id), assignee, self.now())
            self.store.put_case(c)
            self._log(operator, case_id, "assign", comment=f"исполнитель {assignee}")
            return c

    def expire_due(self, operator: str) -> dict[str, Any]:
        """Маршрут оператора (или планировщика снаружи): зафиксировать истёкшие сроки, закрыть их кейсы,
        создать недостающие кейсы HOLD и дослать недоставленные исходы. Фоновых потоков нет."""
        with self.store.transaction():
            out: dict[str, list[str]] = {"expired": [], "reported": [], "rejected": [], "pending": [],
                                         "not_sent": [], "cases_opened": []}
            for before in self.store.unsettled_payments():
                missing = [c for c in before.case_ids
                           if c != before.review_case_id and self.store.get_case(c) is None]
                after = self._settle(before)
                pid = after.payment_id
                if before.final is None and after.final == FinalState.EXPIRED:
                    out["expired"].append(pid)
                if after.outcome_reported and not before.outcome_reported:
                    out["reported"].append(pid)
                elif after.outcome_rejected is not None and before.outcome_rejected is None:
                    out["rejected"].append(pid)
                elif lifecycle.needs_outcome(after):
                    out["pending"].append(pid)
                if len(after.case_ids) > len(before.case_ids) or any(self.store.get_case(c) for c in missing):
                    out["cases_opened"].append(pid)
            for before_u in self.store.undelivered_unscreened():
                after_u = self._report_unscreened(before_u)
                if after_u.outcome_reported:
                    out["reported"].append(after_u.payment_id)
                elif after_u.outcome_rejected is not None:
                    out["rejected"].append(after_u.payment_id)
                elif after_u.outcome_not_sent is not None:
                    out["not_sent"].append(after_u.payment_id)
                else:
                    out["pending"].append(after_u.payment_id)
            self._log(operator, None, "expire_due",
                      comment=f"истекло {len(out['expired'])}, исходов доставлено {len(out['reported'])}, "
                              f"отклонено ядром {len(out['rejected'])}, ждут ядра {len(out['pending'])}")
            return out

    def _send(self, case: Case, fx: ResolutionEffects, decision: OperatorDecision, now: datetime) -> Case:
        """Метка и запись watchlist в ядро, каждая не больше одного раза на кейс: после каждой
        доставки кейс сохраняется с отметкой (``case.sent``), повтор после сбоя шлёт только недошедшее.
        Метка ушла, а watchlist ядро отклонило (4xx) — отказ записывается в кейс и журнал, кейс решается."""
        sent = case.sent
        if sent.decision is not None and sent.decision != decision:
            raise Conflict(f"по кейсу {case.case_id} в ядро уже ушло решение {sent.decision.value}; "
                           "повторите его же")
        if fx.label is not None and sent.label_at is None:
            self.core.send_label(fx.label)
            sent = sent.model_copy(update={"decision": decision, "label": fx.label.label, "label_at": now})
            case = case.model_copy(update={"sent": sent})
            self.store.put_case(case)
        if fx.watchlist is not None and sent.watchlist_at is None and sent.watchlist_rejected is None:
            try:
                self.core.add_watchlist(fx.watchlist)
            except CoreRejected as e:
                if sent.label_at is None:
                    raise  # ничего не ушло: оператор может выбрать другое решение
                sent = sent.model_copy(update={"decision": decision, "watchlist_rejected": str(e)[:500],
                                               "watchlist_rejected_at": now})
                case = case.model_copy(update={"sent": sent})
                self.store.put_case(case)
                self._log("guard", case.case_id, "core_rejected", decision, payment_id=case.payment_id,
                          comment=f"запись watchlist не принята ядром (HTTP {e.core_status}): {str(e)[:300]}")
                log.warning("кейс %s: ядро отклонило watchlist (%s), метка уже ушла", case.case_id, e.core_status)
            else:
                sent = sent.model_copy(update={"decision": decision, "watchlist_at": now})
                case = case.model_copy(update={"sent": sent})
                self.store.put_case(case)
        return case

    @staticmethod
    def _check_same_state(case: Case, payment: StoppedPayment) -> None:
        """Решение кейса применяется только к тому состоянию платежа, в котором кейс открыт."""
        if case.payment_action is None or payment.action == case.payment_action:
            return
        others = [c for c in payment.case_ids if c != case.case_id]
        raise Conflict(
            f"кейс {case.case_id} открыт, когда к платежу применялось {case.payment_action.value}, а сейчас "
            f"{payment.action.value}: состояние изменило другое событие (кейсы платежа: {', '.join(others) or '—'}). "
            "Решение этого кейса к платежу не применяется: решите кейс текущего состояния, этот закройте решением keep")

    def resolve(self, case_id: str, body: ResolveBody, operator: str) -> dict[str, Any]:
        failed: GuardError | None = None
        with self.store.transaction():
            case = self._case(case_id)
            payment: StoppedPayment | None = None
            if case.payment_id is not None and self.store.get_payment(case.payment_id) is not None:
                payment = self._load(case.payment_id)
                case = self._case(case_id)  # _load мог закрыть кейс
            now = self.now()
            fx = case_ops.effects(case, body.decision, now, body.scam_type)
            takeover_from = case_ops.check_operator(case, operator, body.takeover)
            if case.sent.decision is not None and case.sent.decision != body.decision:
                raise Conflict(f"по кейсу {case_id} уже начато решение {case.sent.decision.value}; повторите его же")
            new_payment = payment
            applied = payment is not None and lifecycle.applied_by_case(payment, case_id)
            if payment is not None and not applied and fx.payment_op not in (None, PaymentOp.KEEP):
                if payment.final is not None:
                    if fx.label is None:
                        raise Conflict(f"платёж уже завершён: {payment.final.value}")
                else:
                    self._check_same_state(case, payment)
                    new_payment = lifecycle.apply_operator(payment, fx.payment_op, self.policy, now, operator,
                                                           case_id)
            # Сначала ядро: если оно недоступно, кейс и платёж не меняются и оператор повторит.
            # Ошибка не выходит из transaction(): отметки о доставленном должны сохраниться.
            try:
                case = self._send(case, fx, body.decision, now)
            except (CoreUnavailable, CoreRejected) as e:
                failed = e
            else:
                return self._finish_resolve(case, body, operator, takeover_from, payment, new_payment, fx, now)
        assert failed is not None
        log.warning("кейс %s: ядро не приняло итог (%s), кейс не решён", case_id, failed.code)
        raise failed

    def _finish_resolve(self, case: Case, body: ResolveBody, operator: str, takeover_from: str | None,
                        payment: StoppedPayment | None, new_payment: StoppedPayment | None,
                        fx: ResolutionEffects, now: datetime) -> dict[str, Any]:
        case_id = case.case_id
        if case.sent.decision is None:  # решение закреплено за кейсом до изменения платежа
            case = case.model_copy(update={"sent": case.sent.model_copy(update={"decision": body.decision})})
            self.store.put_case(case)
        if new_payment is not None:
            if new_payment is not payment:
                self.store.put_payment(new_payment)
            new_payment = self._ensure_hold_case(new_payment, exclude=case_id, kind=CaseKind.PAYMENT_HOLD)
        if not any(e.action == "resolve" for e in self.store.read_log(0, 10_000, case_id).items):
            if takeover_from is not None:
                self._log(operator, case_id, "takeover", body.decision,
                          comment=f"кейс был назначен на {takeover_from}")
            self._log(operator, case_id, "resolve", body.decision, body.comment)
        resolved = case_ops.resolve(case, body.decision, operator, body.comment, now, takeover_from)
        self.store.put_case(resolved)
        view = None
        if new_payment is not None:
            new_payment = self._report(new_payment)
            view = _view(new_payment, now)
        log.info("кейс %s решён: %s", case_id, body.decision.value)
        undelivered = []
        if resolved.sent.watchlist_rejected is not None:
            undelivered.append({"what": "watchlist", "message": resolved.sent.watchlist_rejected})
        return {"case": resolved, "payment": view,
                "sent": {"label": fx.label.label if fx.label else None,
                         "watchlist": fx.watchlist is not None and resolved.sent.watchlist_at is not None},
                "undelivered": undelivered}


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------


def _err(status: int, error: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "message": message})


def _check_id(value: str, what: str) -> str:
    if not _ID.fullmatch(value):
        raise GuardError(f"некорректный {what}")
    return value


DEMO_RESET_ENV = "GUARD_DEMO_RESET_ENABLED"


def create_app(runtime: Runtime | None = None) -> FastAPI:
    """Без ``runtime`` настройки читаются из окружения при старте (без ключей и без
    GUARD_ALLOW_NO_AUTH=1 — RuntimeError, процесс не стартует)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            rt = runtime or Runtime.from_settings(GuardSettings.from_env())
            rt.settings.validate()
            app.state.service = GuardService(rt)
        yield

    app = FastAPI(title="Trust Issues guard", version="0.1.0", lifespan=lifespan)

    def service(request: Request) -> GuardService:
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            raise GuardError("сервис ещё не запущен")
        return svc

    def _key_ok(given: str | None, expected: str | None, settings: GuardSettings) -> bool:
        if not settings.auth_enabled:
            return settings.allow_no_auth
        return bool(given and expected and hmac.compare_digest(given.encode(), expected.encode()))

    def bank(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> GuardService:
        svc = service(request)
        if not _key_ok(x_api_key, svc.rt.settings.bank_key, svc.rt.settings):
            raise _AuthError()
        return svc

    def operator(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> GuardService:
        svc = service(request)
        if not _key_ok(x_api_key, svc.rt.settings.operator_key, svc.rt.settings):
            raise _AuthError()
        return svc

    def operator_name(x_operator: Annotated[str | None, Header()] = None) -> str:
        if not x_operator or not _OPERATOR.fullmatch(x_operator.strip()):
            raise GuardError("нужен заголовок X-Operator: кто действует")
        return x_operator.strip()

    Bank = Annotated[GuardService, Depends(bank)]
    Op = Annotated[GuardService, Depends(operator)]
    OpName = Annotated[str, Depends(operator_name)]

    @app.exception_handler(_AuthError)
    async def _auth(_: Request, exc: _AuthError) -> JSONResponse:
        return _err(401, "unauthorized", "нужен верный X-API-Key")

    @app.exception_handler(GuardError)
    async def _guard(_: Request, exc: GuardError) -> JSONResponse:
        return _err(exc.status, exc.code, str(exc))

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        return _err(400, "bad_request", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Без значений полей: в теле платежа есть IBAN
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": "validation", "message": "тело запроса не по схеме",
                                                      "details": details})

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _err(exc.status_code, "http", str(exc.detail))

    @app.exception_handler(Exception)
    async def _internal(request: Request, exc: Exception) -> JSONResponse:
        log.exception("ошибка на %s %s", request.method, request.url.path)
        return _err(500, "internal", "внутренняя ошибка guard")

    @app.get("/healthz")
    def healthz(request: Request) -> dict[str, Any]:
        svc = getattr(request.app.state, "service", None)
        if svc is not None:
            svc.probe_core()
        link = svc.core_link if svc is not None else None
        iso = lambda t: t.isoformat() if t is not None else None  # noqa: E731
        return {"status": "ok" if svc is not None and svc.store.ping() else "starting",
                "core_mode": svc.last_mode if svc is not None else None,
                "core_mode_at": iso(svc.last_mode_at) if svc is not None else None,
                "fail_mode": svc.rt.settings.fail_mode.value if svc is not None else None,
                "core_link": {"state": link.state, "at": iso(link.at), "since": iso(link.since)}
                if link is not None else None,
                "unscreened_since_start": svc.unscreened_since_start if svc is not None else 0}

    # --- сброс демо-истории (только GUARD_DEMO_RESET_ENABLED=1, ключ банка) ---------------
    @app.post("/v1/demo/reset")
    def demo_reset(svc: Bank) -> Any:
        if os.environ.get(DEMO_RESET_ENV, "") != "1":
            return _err(404, "not_found", "Not Found")
        try:  # сначала ядро: отказало — guard ничего не стирает
            core = svc.rt.core.demo_reset()
        except GuardError as e:
            return JSONResponse(status_code=502, content={
                "error": "core_reset_refused", "message": f"ядро не сбросило демо-историю: {e}",
                "core_status": getattr(e, "core_status", None)})
        removed = svc.store.demo_reset()
        svc.unscreened_since_start = 0
        svc.last_mode = None
        svc.last_mode_at = None
        return {"reset": True, "removed": removed, "core": core}

    # --- банк ----------------------------------------------------------------
    @app.post("/v1/payments")
    def create_payment(req: PaymentRequest, svc: Bank) -> Any:
        _check_id(req.payment_id, "payment_id")
        if req.payment_id in RESERVED_PAYMENT_IDS:
            raise GuardError(f"payment_id {req.payment_id!r} занят маршрутом guard")
        return svc.create_payment(req)

    @app.post("/v1/payments/expire-due")
    def expire_due(svc: Op, who: OpName) -> dict[str, Any]:
        """Оператор: зафиксировать истёкшие сроки и дослать исходы (вызывать по расписанию снаружи)."""
        return svc.expire_due(who)

    @app.get("/v1/payments/unscreened")
    def list_unscreened(
        svc: Op,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        """Оператор: платежи, пропущенные без проверки (ядро не ответило), новые первыми. ``total`` —
        всего в хранилище, ``since_start`` — с момента старта процесса, ``undelivered`` — исход ещё не в ядре."""
        return svc.list_unscreened(offset, limit)

    @app.get("/v1/payments/{payment_id}", response_model=PaymentView)
    def get_payment(payment_id: str, svc: Bank) -> PaymentView:
        return svc.get_payment(_check_id(payment_id, "payment_id"))

    @app.post("/v1/payments/{payment_id}/answers", response_model=PaymentView)
    def post_answers(payment_id: str, body: AnswersBody, svc: Bank) -> PaymentView:
        return svc.answers(_check_id(payment_id, "payment_id"), body.answers)

    @app.post("/v1/payments/{payment_id}/confirm", response_model=PaymentView)
    def confirm(payment_id: str, svc: Bank) -> PaymentView:
        return svc.confirm(_check_id(payment_id, "payment_id"))

    @app.post("/v1/payments/{payment_id}/cancel", response_model=PaymentView)
    def cancel(payment_id: str, svc: Bank) -> PaymentView:
        return svc.cancel(_check_id(payment_id, "payment_id"))

    @app.post("/v1/payments/{payment_id}/review-request")
    def review_request(payment_id: str, svc: Bank) -> dict[str, Any]:
        return svc.review_request(_check_id(payment_id, "payment_id"))

    # --- оператор --------------------------------------------------------------
    @app.get("/v1/cases", response_model=Page[Case])
    def list_cases(
        svc: Op,
        status: CaseStatus | None = None,
        kind: CaseKind | None = None,
        assignee: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> Page[Case]:
        with svc.store.transaction():
            return svc.store.list_cases(CaseFilter(status=status, kind=kind, assignee=assignee), offset, limit)

    @app.get("/v1/cases/{case_id}")
    def get_case(case_id: str, svc: Op) -> dict[str, Any]:
        return svc.get_case(_check_id(case_id, "case_id"))

    @app.post("/v1/cases")
    def create_case(body: NewCaseBody, svc: Op, who: OpName) -> JSONResponse:
        case, created = svc.create_case(body, who)
        return JSONResponse(status_code=201 if created else 200,
                            content={"case": case.model_dump(mode="json"), "created": created})

    @app.post("/v1/cases/{case_id}/assign", response_model=Case)
    def assign(case_id: str, svc: Op, who: OpName, body: AssignBody | None = None) -> Case:
        assignee = (body.assignee if body and body.assignee else None) or who
        return svc.assign(_check_id(case_id, "case_id"), assignee, who)

    @app.post("/v1/cases/{case_id}/resolve")
    def resolve(case_id: str, body: ResolveBody, svc: Op, who: OpName) -> dict[str, Any]:
        return svc.resolve(_check_id(case_id, "case_id"), body, who)

    @app.get("/v1/operator-log", response_model=Page[OperatorLogEntry])
    def operator_log(
        svc: Op,
        case_id: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> Page[OperatorLogEntry]:
        return svc.store.read_log(offset, limit, case_id)

    return app


class _AuthError(Exception):
    pass
