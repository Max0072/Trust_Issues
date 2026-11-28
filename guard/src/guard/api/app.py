"""FastAPI guard: сборка lifecycle, cases, support, storage и core_client.

Маршруты банка (X-API-Key = GUARD_BANK_KEY): /payments...
Маршруты оператора (X-API-Key = GUARD_OPERATOR_KEY, X-Operator = имя): /cases..., /operator-log.
"""


import hmac
import logging
import re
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
    FlowId,
    GuardError,
    GuardStore,
    MuleAlert,
    NotFound,
    OperatorDecision,
    OperatorLogEntry,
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
)
from guard.core_client import HttpCoreClient
from guard.storage import FileStore

log = logging.getLogger("guard.api")

_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_OPERATOR = re.compile(r"^[^\x00-\x1f]{1,100}$")

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Runtime:
    settings: GuardSettings
    store: GuardStore
    core: CoreClient
    clock: Clock = field(default=utc_now)

    @classmethod
    def from_settings(cls, settings: GuardSettings) -> "Runtime":
        settings.validate()
        return cls(settings=settings, store=FileStore(settings.data_dir),
                   core=HttpCoreClient(settings.core_url, settings.core_key, settings.core_timeout_s))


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
    decision_id: str
    status: PaymentStatus
    decision: PaymentAction
    """Что решило ядро."""
    applied_action: PaymentAction
    """Что применяется."""
    mode: str
    passes: bool
    """Платёж можно исполнять: ALLOW или подтверждён клиентом."""
    can_confirm: bool = False
    can_answer: bool = False
    can_request_review: bool = False
    show: ClientDisplay
    case_ids: list[str] = Field(default_factory=list)
    review_case_id: str | None = None
    final_at: datetime | None = None
    outcome_reported: bool | None = None


class PaymentCard(BaseModel):
    """Платёж в карточке оператора (GET /cases/{id}): структурированные поля, без открытого IBAN."""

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
    )


# ---------------------------------------------------------------------------
# Сервис: операции поверх пакетов
# ---------------------------------------------------------------------------


class GuardService:
    def __init__(self, rt: Runtime) -> None:
        self.rt = rt
        self.store = rt.store
        self.core = rt.core
        self.policy = rt.settings.policy
        self.last_mode: str | None = None
        """Режим (SHADOW/LIVE) последнего решения ядра, которое видел guard; в памяти процесса."""
        self.last_mode_at: datetime | None = None

    def now(self) -> datetime:
        return self.rt.clock()

    def _saw_mode(self, mode: str) -> None:
        self.last_mode, self.last_mode_at = mode, self.now()

    # --- платёж: загрузка с ленивым истечением и досылкой исхода -------------
    def _load(self, payment_id: str) -> StoppedPayment:
        p = self.store.get_payment(payment_id)
        if p is None:
            raise NotFound(f"остановленного платежа {payment_id} нет")
        now = self.now()
        p, changed = lifecycle.expire_if_due(p, now)
        if changed:
            log.info("платёж %s: срок истёк", p.payment_id)
            self.store.put_payment(p)
        return self._report(p)

    def _report(self, p: StoppedPayment) -> StoppedPayment:
        """Сообщить ядру исход завершённого платежа. Ядро недоступно — повтор при следующем обращении."""
        if not lifecycle.needs_outcome(p):
            return p
        assert p.final is not None and p.final_at is not None
        try:
            self.core.report_outcome(p.payment_id, FINAL_TO_OUTCOME[p.final], p.final_at)
        except CoreUnavailable:
            log.warning("платёж %s: исход %s не доставлен в ядро, повтор позже", p.payment_id, p.final.value)
            return p
        except CoreRejected as e:
            log.warning("платёж %s: ядро не приняло исход (%s)", p.payment_id, e.core_status)
        p = lifecycle.mark_reported(p)
        self.store.put_payment(p)
        return p

    def _payment_case(self, kind: CaseKind, p: StoppedPayment) -> tuple[StoppedPayment, Case]:
        existing = self.store.find_case(kind, payment_id=p.payment_id)
        if existing is not None:
            return p, existing
        case = case_ops.payment_case(self.store.next_case_id(), kind, p, self.now())
        self.store.put_case(case)
        p = p.model_copy(update={"case_ids": [*p.case_ids, case.case_id]})
        log.info("кейс %s (%s) по платежу %s", case.case_id, kind.value, p.payment_id)
        return p, case

    # --- банк ------------------------------------------------------------------
    def create_payment(self, req: PaymentRequest) -> PaymentView | dict[str, Any]:
        with self.store.transaction():
            if self.store.get_payment(req.payment_id) is not None:
                p = self._load(req.payment_id)
                return _view(p, self.now())
            core = self.core.decide(req)
            d = core.decision
            if d.payment_id != req.payment_id:
                raise CoreUnavailable("ядро вернуло решение по другому платежу")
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
            if p.action == PaymentAction.HOLD:
                p, _ = self._payment_case(CaseKind.PAYMENT_HOLD, p)
            self.store.put_payment(p)
            log.info("платёж %s: %s", p.payment_id, p.action.value)
            return _view(p, now)

    def get_payment(self, payment_id: str) -> PaymentView:
        with self.store.transaction():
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
                p, _ = self._payment_case(CaseKind.ALARMING_ANSWER, p)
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
            p = self._report(p)
            return _view(p, self.now())

    def review_request(self, payment_id: str) -> dict[str, Any]:
        with self.store.transaction():
            p = self._load(payment_id)
            now = self.now()
            existing = self.store.find_case(CaseKind.REVIEW_REQUEST, payment_id=payment_id)
            in_pause = lifecycle.can_request_review(p, now)
            new_id = self.store.next_case_id() if existing is None and in_pause else ""
            case, created = support.review_case(p, in_cooling_off=in_pause, existing=existing,
                                                new_case_id=new_id, now=now)
            if created:
                self.store.put_case(case)
                p = p.model_copy(update={"review_case_id": case.case_id, "case_ids": [*p.case_ids, case.case_id],
                                         "updated_at": now})
                self.store.put_payment(p)
                log.info("кейс %s: клиент просит ускорить паузу %s", case.case_id, payment_id)
            return {"case_id": case.case_id, "created": created, "payment": _view(p, now)}

    # --- оператор ----------------------------------------------------------------
    def _case(self, case_id: str) -> Case:
        c = self.store.get_case(case_id)
        if c is None:
            raise NotFound(f"кейса {case_id} нет")
        return c

    def _log(self, operator: str, case_id: str, action: Literal["create", "assign", "resolve"],
             decision: OperatorDecision | None = None, comment: str = "") -> None:
        self.store.append_log(OperatorLogEntry(entry_id=f"log_{uuid.uuid4().hex[:16]}", at=self.now(),
                                               operator=operator, case_id=case_id, action=action,
                                               decision=decision, comment=comment))

    def get_case(self, case_id: str) -> dict[str, Any]:
        with self.store.transaction():
            c = self._case(case_id)
            payment = card = None
            if c.payment_id is not None and self.store.get_payment(c.payment_id) is not None:
                p = self._load(c.payment_id)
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

    def _send(self, case: Case, fx: ResolutionEffects, decision: OperatorDecision, now: datetime) -> Case:
        """Метка и запись watchlist в ядро, каждая не больше одного раза на кейс: после каждой
        доставки кейс сохраняется с отметкой (``case.sent``), повтор после сбоя шлёт только недошедшее."""
        sent = case.sent
        if sent.decision is not None and sent.decision != decision:
            raise Conflict(f"по кейсу {case.case_id} в ядро уже ушло решение {sent.decision.value}; "
                           "повторите его же")
        if fx.label is not None and sent.label_at is None:
            self.core.send_label(fx.label)
            sent = sent.model_copy(update={"decision": decision, "label": fx.label.label, "label_at": now})
            case = case.model_copy(update={"sent": sent})
            self.store.put_case(case)
        if fx.watchlist is not None and sent.watchlist_at is None:
            self.core.add_watchlist(fx.watchlist)
            sent = sent.model_copy(update={"decision": decision, "watchlist_at": now})
            case = case.model_copy(update={"sent": sent})
            self.store.put_case(case)
        return case

    def resolve(self, case_id: str, body: ResolveBody, operator: str) -> dict[str, Any]:
        failed: GuardError | None = None
        with self.store.transaction():
            case = self._case(case_id)
            now = self.now()
            fx = case_ops.effects(case, body.decision, now, body.scam_type)
            payment: StoppedPayment | None = None
            if case.payment_id is not None:
                payment = self._load(case.payment_id) if self.store.get_payment(case.payment_id) else None
            new_payment = payment
            if payment is not None and fx.payment_op not in (None, PaymentOp.KEEP):
                if payment.final is not None:
                    if fx.label is None:
                        raise Conflict(f"платёж уже завершён: {payment.final.value}")
                else:
                    new_payment = lifecycle.apply_operator(payment, fx.payment_op, self.policy, now, operator)
            # Сначала ядро: если оно недоступно, кейс и платёж не меняются и оператор повторит.
            # Ошибка не выходит из transaction(): отметки о доставленном должны сохраниться.
            try:
                case = self._send(case, fx, body.decision, now)
            except (CoreUnavailable, CoreRejected) as e:
                failed = e
            else:
                resolved = case_ops.resolve(case, body.decision, operator, body.comment, now)
                self.store.put_case(resolved)
                self._log(operator, case_id, "resolve", body.decision, body.comment)
                view = None
                if new_payment is not None:
                    if new_payment is not payment:
                        self.store.put_payment(new_payment)
                        if new_payment.action == PaymentAction.HOLD and payment is not None \
                                and payment.action != PaymentAction.HOLD:
                            new_payment, _ = self._payment_case(CaseKind.PAYMENT_HOLD, new_payment)
                            self.store.put_payment(new_payment)
                        new_payment = self._report(new_payment)
                    view = _view(new_payment, now)
                log.info("кейс %s решён: %s", case_id, body.decision.value)
                return {"case": resolved, "payment": view,
                        "sent": {"label": fx.label.label if fx.label else None,
                                 "watchlist": fx.watchlist is not None}}
        assert failed is not None
        log.warning("кейс %s: ядро не приняло итог (%s), кейс не решён", case_id, failed.code)
        raise failed


# ---------------------------------------------------------------------------
# Приложение
# ---------------------------------------------------------------------------


def _err(status: int, error: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": error, "message": message})


def _check_id(value: str, what: str) -> str:
    if not _ID.match(value):
        raise GuardError(f"некорректный {what}")
    return value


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
        if not x_operator or not _OPERATOR.match(x_operator.strip()):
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
        return {"status": "ok" if svc is not None and svc.store.ping() else "starting",
                "core_mode": svc.last_mode if svc is not None else None,
                "core_mode_at": svc.last_mode_at.isoformat() if svc is not None and svc.last_mode_at else None}

    # --- банк ----------------------------------------------------------------
    @app.post("/payments")
    def create_payment(req: PaymentRequest, svc: Bank) -> Any:
        _check_id(req.payment_id, "payment_id")
        return svc.create_payment(req)

    @app.get("/payments/{payment_id}", response_model=PaymentView)
    def get_payment(payment_id: str, svc: Bank) -> PaymentView:
        return svc.get_payment(_check_id(payment_id, "payment_id"))

    @app.post("/payments/{payment_id}/answers", response_model=PaymentView)
    def post_answers(payment_id: str, body: AnswersBody, svc: Bank) -> PaymentView:
        return svc.answers(_check_id(payment_id, "payment_id"), body.answers)

    @app.post("/payments/{payment_id}/confirm", response_model=PaymentView)
    def confirm(payment_id: str, svc: Bank) -> PaymentView:
        return svc.confirm(_check_id(payment_id, "payment_id"))

    @app.post("/payments/{payment_id}/cancel", response_model=PaymentView)
    def cancel(payment_id: str, svc: Bank) -> PaymentView:
        return svc.cancel(_check_id(payment_id, "payment_id"))

    @app.post("/payments/{payment_id}/review-request")
    def review_request(payment_id: str, svc: Bank) -> dict[str, Any]:
        return svc.review_request(_check_id(payment_id, "payment_id"))

    # --- оператор --------------------------------------------------------------
    @app.get("/cases", response_model=Page[Case])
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

    @app.get("/cases/{case_id}")
    def get_case(case_id: str, svc: Op) -> dict[str, Any]:
        return svc.get_case(_check_id(case_id, "case_id"))

    @app.post("/cases")
    def create_case(body: NewCaseBody, svc: Op, who: OpName) -> JSONResponse:
        case, created = svc.create_case(body, who)
        return JSONResponse(status_code=201 if created else 200,
                            content={"case": case.model_dump(mode="json"), "created": created})

    @app.post("/cases/{case_id}/assign", response_model=Case)
    def assign(case_id: str, svc: Op, who: OpName, body: AssignBody | None = None) -> Case:
        assignee = (body.assignee if body and body.assignee else None) or who
        return svc.assign(_check_id(case_id, "case_id"), assignee, who)

    @app.post("/cases/{case_id}/resolve")
    def resolve(case_id: str, body: ResolveBody, svc: Op, who: OpName) -> dict[str, Any]:
        return svc.resolve(_check_id(case_id, "case_id"), body, who)

    @app.get("/operator-log", response_model=Page[OperatorLogEntry])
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
