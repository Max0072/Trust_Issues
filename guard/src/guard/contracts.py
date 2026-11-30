"""guard.contracts — общие типы guard и протоколы хранилища и клиента ядра.

Пакеты lifecycle, cases, support, storage, core_client импортируют только этот модуль
(и ti.contracts — типы запросов и ответов ядра). Связывает их только guard.api.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime
from enum import StrEnum
from typing import Literal, Protocol, Sequence

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from ti.contracts import (
    AccountLabel,
    Action,
    ChallengeAnswer,
    Decision,
    DecisionMode,
    FlowId,
    LabelRow,
    MuleAlert,
    PaymentAction,
    PaymentLabel,
    PaymentRequest,
    Reason,
    ScamTypeGuess,
)

__all__ = [
    "AccountLabel", "Action", "ChallengeAnswer", "Decision", "DecisionMode", "FlowId", "LabelRow", "MuleAlert",
    "PaymentAction", "PaymentLabel", "PaymentRequest", "Reason", "ScamTypeGuess",
]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Ответ ядра
# ---------------------------------------------------------------------------


class ClientQuestion(_M):
    """Вопрос клиенту без пометки «тревожный ответ»: её видит только ядро."""

    question_id: str
    text: str
    options: list[str]


class ChallengeInfo(_M):
    """Что guard знает о сценарии вопросов из конфигурации решений ядра."""

    flow_id: FlowId
    questions: list[ClientQuestion] = Field(default_factory=list)
    expires_after_minutes: int | None = None


class CoreDecision(_M):
    """Ответ POST /v1/serving/decisions (и /answers) в разборе guard.

    ``applied_action`` — что применить (BUILD-2); если ядро поля ещё не шлёт: SHADOW → ALLOW,
    иначе ``decision.decision``. Поля ниже — сверх контракта ``Decision``; ядро может их вернуть
    в корне ответа или в ``action``. Нет поля — None, и guard берёт запасной путь
    (``GET /v1/settings/decision-config`` для вопросов и срока, настройки guard для паузы).
    """

    decision: Decision
    applied_action: PaymentAction
    applied_action_from_core: bool = False
    expires_after_minutes: int | None = None
    """Срок ответа на вопросы в минутах (``expires_after`` / ``expires_after_minutes``)."""
    questions: list[ClientQuestion] | None = None
    """Вопросы сценария из ответа ядра (без пометки «тревожный»)."""
    expires_at: AwareDatetime | None = None
    """Крайний срок: ответа на вопросы (CHALLENGE) или подтверждения после паузы (COOLING_OFF)."""
    can_confirm_from: AwareDatetime | None = None
    """Пауза: подтвердить можно с этого момента."""
    creditor_country: str | None = None
    """Страна банка получателя (две буквы), если ядро её вернуло."""
    creditor_iban_last4: str | None = None
    """Последние 4 символа IBAN получателя, если ядро их вернуло. Открытого IBAN guard не хранит."""


OutcomeKind = Literal["EXECUTED", "CANCELLED", "REJECTED"]


class WatchlistEntry(_M):
    """Тело POST /v1/serving/watchlist.

    Получатель платежа — по ``payment_id`` (+ ``decision_id``): IBAN знает только ядро (хеш в
    журнале решений), guard его не хранит. Счёт BoC — по ``account_id``. Ровно одно из двух.
    """

    payment_id: str | None = None
    decision_id: str | None = None
    account_id: str | None = None
    source: str = "GUARD_OPERATOR"
    reason: str
    case_id: str
    added_at: AwareDatetime

    @model_validator(mode="after")
    def _one_subject(self) -> "WatchlistEntry":
        has_payment = self.payment_id is not None or self.decision_id is not None
        if has_payment == (self.account_id is not None):
            raise ValueError("watchlist: requires a payment (payment_id / decision_id) or account_id, exactly one")
        return self


# ---------------------------------------------------------------------------
# Остановленный платёж
# ---------------------------------------------------------------------------


class PaymentStatus(StrEnum):
    """Вычисляемое состояние платежа (lifecycle.status)."""

    ALLOWED = "ALLOWED"
    """applied_action = ALLOW: состояние не хранится, платёж проходит."""
    WARNED = "WARNED"
    """Предупреждение показано, подтвердить можно сразу."""
    AWAITING_ANSWERS = "AWAITING_ANSWERS"
    """CHALLENGE: ждёт ответов до expires_at."""
    COOLING_OFF = "COOLING_OFF"
    """Пауза: подтвердить можно с confirm_from."""
    READY_TO_CONFIRM = "READY_TO_CONFIRM"
    """Подтвердить можно сейчас (ответы даны, пауза прошла или снята оператором)."""
    HOLD = "HOLD"
    """Ждёт решения оператора, срока нет."""
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"
    PASSED_UNSCREENED = "PASSED_UNSCREENED"
    """Решения ядра получить не удалось (недоступно, таймаут, 5xx, 503 not_ready), режим
    GUARD_FAIL_MODE=open: платёж пропущен без проверки (fail-open), запись — UnscreenedPayment."""


class FinalState(StrEnum):
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"


FINAL_TO_OUTCOME: dict[FinalState, OutcomeKind] = {
    FinalState.CONFIRMED: "EXECUTED",
    FinalState.CANCELLED: "CANCELLED",
    FinalState.EXPIRED: "CANCELLED",
    FinalState.REJECTED: "REJECTED",
}


class PaymentEvent(_M):
    """Запись истории платежа: что произошло и в каком состоянии платёж после этого."""

    at: AwareDatetime
    event: Literal["opened", "answered", "raised_by_answers", "operator_release", "operator_hold",
                   "operator_reject", "confirmed", "cancelled", "expired"]
    actor: Literal["core", "client", "operator", "guard"]
    status: PaymentStatus
    action: PaymentAction
    """Применяемое действие после события."""
    operator: str | None = None
    case_id: str | None = None
    """Кейс, решение по которому дало событие (operator_*): повтор resolve после сбоя видит, что
    решение уже применено к платежу."""


class OutcomeRejection(_M):
    """Ядро отклонило исход (4xx): исход не доставлен, повтора нет, оператор видит причину."""

    core_status: int
    message: str
    at: AwareDatetime


class StoppedPayment(_M):
    """Запись остановленного платежа. Открытого IBAN нет: имя получателя из запроса банка
    (для карточки оператора), страна и последние 4 символа IBAN — только если их вернуло ядро."""

    payment_id: str
    decision_id: str
    customer_id: str
    debtor_account_id: str
    amount: float
    currency: str
    requested_at: AwareDatetime
    created_at: AwareDatetime
    updated_at: AwareDatetime
    creditor_name: str | None = None
    creditor_country: str | None = None
    creditor_iban_last4: str | None = None

    core_decision: PaymentAction
    """Что решило ядро (последний ответ)."""
    action: PaymentAction
    """Что сейчас применяется (applied_action, затем решения оператора)."""
    mode: DecisionMode
    risk_score: float
    reasons: list[Reason] = Field(default_factory=list)
    scam_type_guess: ScamTypeGuess = ScamTypeGuess.UNKNOWN
    flow_id: FlowId | None = None
    cooling_off_hours: int | None = None
    notify_trusted_contact: bool = False
    """Ядро рекомендует уведомить доверенное лицо. guard уведомлений не шлёт: это подсказка оператору."""
    questions: list[ClientQuestion] = Field(default_factory=list)
    answers: list[ChallengeAnswer] = Field(default_factory=list)

    confirm_from: AwareDatetime | None = None
    """С какого момента клиент может подтвердить; None — пока нельзя."""
    expires_at: AwareDatetime | None = None
    """Крайний срок; без подтверждения платёж отменяется (EXPIRED). None — срока нет."""
    released_by_operator: bool = False

    final: FinalState | None = None
    final_at: AwareDatetime | None = None
    outcome_reported: bool = False
    """Исход сообщён ядру (POST /v1/serving/payments/{id}/outcome). False при final — повтор при обращении
    или ``POST /v1/payments/expire-due``, если ядро было недоступно."""
    outcome_rejected: OutcomeRejection | None = None
    """Ядро ответило 4xx на исход: не доставлен и не повторяется (отдельно от «ещё не дошёл»)."""
    request_fingerprint: str | None = None
    """HMAC-SHA256 тела POST /v1/payments: повтор с тем же payment_id и другим телом — 409."""

    case_ids: list[str] = Field(default_factory=list)
    review_case_id: str | None = None
    history: list[PaymentEvent] = Field(default_factory=list)


UnscreenedReason = Literal["core_unavailable", "core_not_ready", "core_timeout"]
"""Почему решения ядра нет: сеть или 5xx; 503 ``not_ready`` (ядро без моделей); таймаут."""


class UnscreenedPayment(_M):
    """Платёж, пропущенный без проверки ядром (fail-open). Обезличен так же, как StoppedPayment:
    открытого IBAN нет, только имя получателя из запроса банка. Кейсов не создаёт; исход EXECUTED
    уходит в ядро, когда оно снова отвечает (``outcome_reported``)."""

    payment_id: str
    customer_id: str
    debtor_account_id: str
    amount: float
    currency: str
    requested_at: AwareDatetime
    passed_at: AwareDatetime
    creditor_name: str | None = None
    unscreened_reason: UnscreenedReason
    core_error: str = ""
    """Что ответило ядро (для оператора): без тел запросов."""
    request_fingerprint: str | None = None
    outcome_reported: bool = False
    outcome_rejected: OutcomeRejection | None = None
    outcome_attempt_at: AwareDatetime | None = None
    """Последняя попытка доставить исход в ядро."""
    outcome_not_sent: str | None = None
    """Исход в ядро не шлётся: ядро этого платежа не видело (core_unavailable, core_not_ready) или
    после таймаута ответило 404 — решения по нему у ядра нет. Не ошибка и не повторяется."""

    @property
    def outcome_pending(self) -> bool:
        """Исход ещё не доставлен, ядро его не отклоняло и слать его есть кому (отметка ``undelivered``)."""
        return not self.outcome_reported and self.outcome_rejected is None and self.outcome_not_sent is None


class FailMode(StrEnum):
    """Что делать с новым платежом, если решения ядра нет (GUARD_FAIL_MODE)."""

    OPEN = "open"
    """Пропустить без проверки (PASSED_UNSCREENED), по умолчанию."""
    CLOSED = "closed"
    """Ответить банку 503 ``core_unavailable``: платёж не проходит."""


class LifecyclePolicy(_M):
    challenge_ttl_min: int = 30
    """Срок ответа на вопросы, если его нет ни в ответе ядра, ни в конфигурации решений."""
    default_cooling_off_hours: int = 24
    """Длина паузы, если ядро не прислало cooling_off_hours."""
    confirm_window_hours: int = 48
    """Сколько после «можно подтвердить с» ждать подтверждения клиента (крайний срок паузы и WARN)."""


class PaymentOp(StrEnum):
    """Что решение оператора делает с платежом (применяет lifecycle)."""

    RELEASE = "release"
    KEEP = "keep"
    HOLD = "hold"
    REJECT = "reject"


# ---------------------------------------------------------------------------
# Кейсы
# ---------------------------------------------------------------------------


class CaseKind(StrEnum):
    PAYMENT_HOLD = "PAYMENT_HOLD"
    ALARMING_ANSWER = "ALARMING_ANSWER"
    MULE_ALERT = "MULE_ALERT"
    REVIEW_REQUEST = "REVIEW_REQUEST"


class CaseSubject(StrEnum):
    PAYMENT = "PAYMENT"
    ACCOUNT = "ACCOUNT"


CASE_SUBJECT: dict[CaseKind, CaseSubject] = {
    CaseKind.PAYMENT_HOLD: CaseSubject.PAYMENT,
    CaseKind.ALARMING_ANSWER: CaseSubject.PAYMENT,
    CaseKind.REVIEW_REQUEST: CaseSubject.PAYMENT,
    CaseKind.MULE_ALERT: CaseSubject.ACCOUNT,
}


class CaseStatus(StrEnum):
    OPEN = "OPEN"
    IN_PROGRESS = "IN_PROGRESS"
    RESOLVED = "RESOLVED"


class OperatorDecision(StrEnum):
    RELEASE = "release"
    KEEP = "keep"
    HOLD = "hold"
    FRAUD_CONFIRMED = "fraud_confirmed"
    HONEST_CONFIRMED = "honest_confirmed"
    MULE_CONFIRMED = "mule_confirmed"
    NOT_MULE = "not_mule"


_PAYMENT_DECISIONS = frozenset({
    OperatorDecision.RELEASE, OperatorDecision.KEEP, OperatorDecision.HOLD,
    OperatorDecision.FRAUD_CONFIRMED, OperatorDecision.HONEST_CONFIRMED,
})
ALLOWED_DECISIONS: dict[CaseKind, frozenset[OperatorDecision]] = {
    CaseKind.PAYMENT_HOLD: _PAYMENT_DECISIONS,
    CaseKind.ALARMING_ANSWER: _PAYMENT_DECISIONS,
    # Ускорение паузы: только снять, оставить или задержать (BUILD-2, guard.support)
    CaseKind.REVIEW_REQUEST: frozenset({OperatorDecision.RELEASE, OperatorDecision.KEEP, OperatorDecision.HOLD}),
    CaseKind.MULE_ALERT: frozenset({OperatorDecision.MULE_CONFIRMED, OperatorDecision.NOT_MULE}),
}


class Resolution(_M):
    decision: OperatorDecision | None = None
    """None — кейс закрыт guard сам (``auto``): платёж отменён клиентом или истёк."""
    operator: str
    comment: str = ""
    at: AwareDatetime
    auto: bool = False
    takeover_from: str | None = None
    """Решил не исполнитель кейса (``takeover=true``): на кого кейс был назначен."""


class SentToCore(_M):
    decision: OperatorDecision | None = None
    """Решение, по которому шли вызовы ядра (повтор с другим решением после частичной отправки — 409)."""
    label: str | None = None
    label_at: AwareDatetime | None = None
    watchlist_at: AwareDatetime | None = None
    watchlist_rejected: str | None = None
    """Ядро отклонило запись watchlist (4xx) после того, как метка ушла: кейс решён, запись не внесена."""
    watchlist_rejected_at: AwareDatetime | None = None


class Case(_M):
    case_id: str
    kind: CaseKind
    subject: CaseSubject
    payment_id: str | None = None
    account_id: str | None = None
    decision_id: str | None = None
    alert_id: str | None = None
    priority: int
    """Больше — срочнее."""
    status: CaseStatus = CaseStatus.OPEN
    assignee: str | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    event_time: AwareDatetime
    """Время платежа или алерта: event_time метки по итогу кейса."""
    summary: str = ""
    """Короткая строка для людей; интерфейс берёт структурированные поля ниже."""
    amount: float | None = None
    currency: str | None = None
    core_decision: PaymentAction | None = None
    risk_score: float | None = None
    reasons: list[Reason] = Field(default_factory=list)
    scam_type_guess: ScamTypeGuess | None = None
    mule_score: float | None = None
    recommended_action: str | None = None
    linked_victims: list[str] = Field(default_factory=list)
    resolution: Resolution | None = None
    sent: SentToCore = Field(default_factory=lambda: SentToCore())
    """Что по решению уже доставлено в ядро: повтор после сбоя не шлёт это снова."""
    payment_action: PaymentAction | None = None
    """Применяемое действие платежа на момент открытия кейса. Решение по кейсу, если платёж с тех
    пор перешёл в другое действие (например, кейс другого вида поставил HOLD), — 409."""



def queue_order(case: Case) -> tuple[int, int, datetime]:
    """Порядок очереди: нерешённые первыми, затем приоритет (выше — раньше), затем старшие."""
    return (1 if case.status == CaseStatus.RESOLVED else 0, -case.priority, case.created_at)


class ResolutionEffects(_M):
    """Что следует из решения оператора: действие с платежом, метка и запись watchlist для ядра."""

    payment_op: PaymentOp | None = None
    label: LabelRow | None = None
    watchlist: WatchlistEntry | None = None


class CaseFilter(_M):
    status: CaseStatus | None = None
    kind: CaseKind | None = None
    assignee: str | None = None


class OperatorLogEntry(_M):
    """Журнал действий оператора: только добавление."""

    entry_id: str
    at: AwareDatetime
    operator: str
    """Имя из X-Operator; ``guard`` — действие самого guard (закрытие кейса, отказ ядра)."""
    case_id: str | None = None
    payment_id: str | None = None
    action: Literal["create", "assign", "resolve", "takeover", "close", "expire_due", "core_rejected",
                    "unscreened"]
    """``unscreened`` — от имени ``guard``: платёж пропущен без проверки, ядро не ответило."""
    decision: OperatorDecision | None = None
    comment: str = ""


class Page[T](BaseModel):
    items: list[T]
    total: int
    offset: int
    limit: int


# ---------------------------------------------------------------------------
# Ошибки
# ---------------------------------------------------------------------------


class GuardError(Exception):
    """Базовая ошибка guard с HTTP-статусом и кодом для ответа API."""

    status = 400
    code = "bad_request"


class Conflict(GuardError):
    """Действие недопустимо в текущем состоянии (HTTP 409)."""

    status = 409
    code = "conflict"


class Forbidden(GuardError):
    """Действие не этому оператору (HTTP 403): кейс назначен на другого."""

    status = 403
    code = "not_assignee"


class NotFound(GuardError):
    status = 404
    code = "not_found"


class CoreUnavailable(GuardError):
    """Ядро не ответило (сеть, таймаут, 5xx, 503 not_ready). HTTP 503 там, где guard не может
    продолжить без ядра; новый платёж в режиме GUARD_FAIL_MODE=open — пропуск без проверки.
    ``reason`` — причина для ``unscreened_reason``."""

    status = 503
    code = "core_unavailable"

    def __init__(self, message: str, reason: UnscreenedReason = "core_unavailable") -> None:
        super().__init__(message)
        self.reason: UnscreenedReason = reason


class CoreRejected(GuardError):
    """Ядро отклонило запрос (4xx); сообщение ядра — в тексте. HTTP 422."""

    status = 422
    code = "core_rejected"

    def __init__(self, message: str, core_status: int) -> None:
        super().__init__(message)
        self.core_status = core_status


# ---------------------------------------------------------------------------
# Протоколы
# ---------------------------------------------------------------------------


class GuardStore(Protocol):
    """Хранилище guard. Сейчас — файлы (guard.storage.FileStore); позже Postgres за тем же протоколом.

    Все изменения одного запроса делаются внутри ``transaction()``. Реализация на файлах рассчитана
    на один процесс: ``transaction()`` — блокировка внутри процесса, без отката. Порядок записей в
    guard.api выбран так, чтобы сбой посередине оставлял состояние, которое чинит повтор запроса.
    """

    def transaction(self) -> AbstractContextManager[None]: ...

    def get_payment(self, payment_id: str) -> StoppedPayment | None: ...
    def put_payment(self, payment: StoppedPayment) -> None: ...
    def unsettled_payments(self) -> list[StoppedPayment]:
        """Платежи без итога или с итогом, ещё не доставленным в ядро (для POST /v1/payments/expire-due)."""
        ...

    def get_unscreened(self, payment_id: str) -> UnscreenedPayment | None: ...
    def put_unscreened(self, payment: UnscreenedPayment) -> None: ...
    def list_unscreened(self, offset: int, limit: int) -> Page[UnscreenedPayment]:
        """Пропущенные без проверки, новые первыми."""
        ...
    def undelivered_unscreened(self) -> list[UnscreenedPayment]:
        """Пропущенные без проверки, исход которых ещё не доставлен в ядро."""
        ...

    def next_case_id(self) -> str: ...
    def get_case(self, case_id: str) -> Case | None: ...
    def put_case(self, case: Case) -> None: ...
    def find_case(self, kind: CaseKind, *, payment_id: str | None = None, alert_id: str | None = None,
                  open_only: bool = True) -> Case | None: ...
    def payment_cases(self, payment_id: str, open_only: bool = True) -> list[Case]: ...
    def list_cases(self, flt: CaseFilter, offset: int, limit: int) -> Page[Case]: ...

    def append_log(self, entry: OperatorLogEntry) -> None: ...
    def read_log(self, offset: int, limit: int, case_id: str | None = None) -> Page[OperatorLogEntry]: ...

    def ping(self) -> bool: ...


class CoreClient(Protocol):
    """HTTP API ядра. Ошибки: CoreUnavailable (нет ответа), CoreRejected (4xx)."""

    def decide(self, request: PaymentRequest) -> CoreDecision: ...
    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> CoreDecision: ...
    def report_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> None: ...
    def send_label(self, label: LabelRow) -> None: ...
    def add_watchlist(self, entry: WatchlistEntry) -> None: ...
    def challenge_info(self, flow_id: FlowId) -> ChallengeInfo | None:
        """Вопросы и срок сценария из конфигурации решений; None — конфигурация недоступна."""
        ...
