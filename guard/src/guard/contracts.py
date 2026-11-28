"""guard.contracts — общие типы guard и протоколы хранилища и клиента ядра.

Пакеты lifecycle, cases, support, storage, core_client импортируют только этот модуль
(и ti.contracts — типы запросов и ответов ядра). Связывает их только guard.api.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime
from enum import StrEnum
from typing import Literal, Protocol, Sequence

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti.contracts import (
    AccountLabel,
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
    "AccountLabel", "ChallengeAnswer", "Decision", "DecisionMode", "FlowId", "LabelRow", "MuleAlert",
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
    """Ответ POST /v1/decision (и /answers) в разборе guard.

    ``applied_action`` — что применить (BUILD-2); если ядро поля ещё не шлёт: SHADOW → ALLOW,
    иначе ``decision.decision``. ``expires_after_minutes`` — срок ответа на вопросы, если ядро
    его вернуло (``expires_after`` / ``expires_after_minutes``); иначе None.
    """

    decision: Decision
    applied_action: PaymentAction
    applied_action_from_core: bool = False
    expires_after_minutes: int | None = None


OutcomeKind = Literal["EXECUTED", "CANCELLED", "REJECTED"]


class WatchlistEntry(_M):
    """Тело POST /v1/watchlist (по BUILD-2: счёт BoC или хеш IBAN, источник, время)."""

    account_id: str | None = None
    iban_hash: str | None = None
    reference: str | None = None
    source: str = "GUARD_OPERATOR"
    reason: str
    case_id: str
    added_at: AwareDatetime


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


class StoppedPayment(_M):
    """Запись остановленного платежа. Открытого IBAN и имени получателя нет: только то, что
    вернуло ядро, и идентификаторы."""

    payment_id: str
    decision_id: str
    customer_id: str
    debtor_account_id: str
    amount: float
    currency: str
    requested_at: AwareDatetime
    created_at: AwareDatetime
    updated_at: AwareDatetime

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
    """Исход сообщён ядру (POST /v1/payments/{id}/outcome). False при final — повтор при обращении."""

    case_ids: list[str] = Field(default_factory=list)
    review_case_id: str | None = None


class LifecyclePolicy(_M):
    challenge_ttl_min: int = 30
    """Срок ответа на вопросы, если его нет ни в ответе ядра, ни в конфигурации решений."""
    default_cooling_off_hours: int = 24
    """Длина паузы, если ядро не прислало cooling_off_hours."""
    confirm_window_hours: int = 48
    """Сколько после «можно подтвердить с» ждать подтверждения клиента (крайний срок паузы)."""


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
    decision: OperatorDecision
    operator: str
    comment: str = ""
    at: AwareDatetime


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
    risk_score: float | None = None
    reasons: list[Reason] = Field(default_factory=list)
    scam_type_guess: ScamTypeGuess | None = None
    mule_score: float | None = None
    recommended_action: str | None = None
    linked_victims: list[str] = Field(default_factory=list)
    resolution: Resolution | None = None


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
    case_id: str
    action: Literal["create", "assign", "resolve"]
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


class NotFound(GuardError):
    status = 404
    code = "not_found"


class CoreUnavailable(GuardError):
    """Ядро не ответило (сеть, таймаут, 5xx). Платёж не пропускается молча (HTTP 503)."""

    status = 503
    code = "core_unavailable"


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

    Все изменения одного запроса делаются внутри ``transaction()``.
    """

    def transaction(self) -> AbstractContextManager[None]: ...

    def get_payment(self, payment_id: str) -> StoppedPayment | None: ...
    def put_payment(self, payment: StoppedPayment) -> None: ...

    def next_case_id(self) -> str: ...
    def get_case(self, case_id: str) -> Case | None: ...
    def put_case(self, case: Case) -> None: ...
    def find_case(self, kind: CaseKind, *, payment_id: str | None = None, alert_id: str | None = None,
                  open_only: bool = True) -> Case | None: ...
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
