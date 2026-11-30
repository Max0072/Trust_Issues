"""guard.contracts — shared guard types and the store and core-client protocols.

The lifecycle, cases, support, storage and core_client packages import only this module
(and ti.contracts — the core's request and response types). Only guard.api ties them together.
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
# Core response
# ---------------------------------------------------------------------------


class ClientQuestion(_M):
    """A question for the customer without the "alarming answer" flag: only the core sees it."""

    question_id: str
    text: str
    options: list[str]


class ChallengeInfo(_M):
    """What guard knows about the question scenario from the core's decision config."""

    flow_id: FlowId
    questions: list[ClientQuestion] = Field(default_factory=list)
    expires_after_minutes: int | None = None


class CoreDecision(_M):
    """Response of POST /v1/serving/decisions (and /answers) as parsed by guard.

    ``applied_action`` — what to apply (BUILD-2); if the core does not send the field yet: SHADOW → ALLOW,
    otherwise ``decision.decision``. The fields below go beyond the ``Decision`` contract; the core may return
    them at the response root or in ``action``. Missing field → None, and guard uses the fallback
    (``GET /v1/settings/decision-config`` for questions and deadline, guard settings for the pause).
    """

    decision: Decision
    applied_action: PaymentAction
    applied_action_from_core: bool = False
    expires_after_minutes: int | None = None
    """Deadline for answering the questions, in minutes (``expires_after`` / ``expires_after_minutes``)."""
    questions: list[ClientQuestion] | None = None
    """Scenario questions from the core response (without the "alarming" flag)."""
    expires_at: AwareDatetime | None = None
    """Deadline: for answering the questions (CHALLENGE) or for confirming after the pause (COOLING_OFF)."""
    can_confirm_from: AwareDatetime | None = None
    """Cooling-off pause: confirmation is allowed from this moment."""
    creditor_country: str | None = None
    """Country of the payee's bank (two letters), if the core returned it."""
    creditor_iban_last4: str | None = None
    """Last 4 characters of the payee's IBAN, if the core returned them. guard never stores the plain IBAN."""


OutcomeKind = Literal["EXECUTED", "CANCELLED", "REJECTED"]


class WatchlistEntry(_M):
    """Body of POST /v1/serving/watchlist.

    The payee of a payment — by ``payment_id`` (+ ``decision_id``): only the core knows the IBAN (hashed in
    the decision journal), guard does not store it. A BoC account — by ``account_id``. Exactly one of the two.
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
# Stopped payment
# ---------------------------------------------------------------------------


class PaymentStatus(StrEnum):
    """Computed payment state (lifecycle.status)."""

    ALLOWED = "ALLOWED"
    """applied_action = ALLOW: no state is stored, the payment passes."""
    WARNED = "WARNED"
    """A warning was shown; the payment can be confirmed right away."""
    AWAITING_ANSWERS = "AWAITING_ANSWERS"
    """CHALLENGE: waiting for answers until expires_at."""
    COOLING_OFF = "COOLING_OFF"
    """Cooling-off pause: can be confirmed from confirm_from."""
    READY_TO_CONFIRM = "READY_TO_CONFIRM"
    """Can be confirmed now (answers given, pause over or lifted by an operator)."""
    HOLD = "HOLD"
    """Waiting for an operator decision; no deadline."""
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"
    PASSED_UNSCREENED = "PASSED_UNSCREENED"
    """No core decision could be obtained (unavailable, timeout, 5xx, 503 not_ready) and the mode is
    GUARD_FAIL_MODE=open: the payment passed unscreened (fail-open), recorded as UnscreenedPayment."""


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
    """A payment history entry: what happened and what state the payment is in afterwards."""

    at: AwareDatetime
    event: Literal["opened", "answered", "raised_by_answers", "operator_release", "operator_hold",
                   "operator_reject", "confirmed", "cancelled", "expired"]
    actor: Literal["core", "client", "operator", "guard"]
    status: PaymentStatus
    action: PaymentAction
    """Applied action after the event."""
    operator: str | None = None
    case_id: str | None = None
    """The case whose decision produced the event (operator_*): a resolve retry after a failure sees that
    the decision is already applied to the payment."""


class OutcomeRejection(_M):
    """The core rejected the outcome (4xx): not delivered, no retry, the operator sees the reason."""

    core_status: int
    message: str
    at: AwareDatetime


class StoppedPayment(_M):
    """A stopped payment record. No plain IBAN: the payee name from the bank's request
    (for the operator's case card); country and last 4 IBAN characters only if the core returned them."""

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
    """What the core decided (latest response)."""
    action: PaymentAction
    """What is applied now (applied_action, then operator decisions)."""
    mode: DecisionMode
    risk_score: float
    reasons: list[Reason] = Field(default_factory=list)
    scam_type_guess: ScamTypeGuess = ScamTypeGuess.UNKNOWN
    flow_id: FlowId | None = None
    cooling_off_hours: int | None = None
    notify_trusted_contact: bool = False
    """The core recommends notifying a trusted person. guard sends no notifications: this is a hint for the operator."""
    questions: list[ClientQuestion] = Field(default_factory=list)
    answers: list[ChallengeAnswer] = Field(default_factory=list)

    confirm_from: AwareDatetime | None = None
    """From when the customer can confirm; None means not yet."""
    expires_at: AwareDatetime | None = None
    """Deadline; without confirmation the payment is cancelled (EXPIRED). None means no deadline."""
    released_by_operator: bool = False

    final: FinalState | None = None
    final_at: AwareDatetime | None = None
    outcome_reported: bool = False
    """Outcome reported to the core (POST /v1/serving/payments/{id}/outcome). False when final → retried on access
    or by ``POST /v1/payments/expire-due`` if the core was unavailable."""
    outcome_rejected: OutcomeRejection | None = None
    """The core answered 4xx to the outcome: not delivered and not retried (distinct from "not delivered yet")."""
    request_fingerprint: str | None = None
    """HMAC-SHA256 of the POST /v1/payments body: a retry with the same payment_id and a different body → 409."""

    case_ids: list[str] = Field(default_factory=list)
    review_case_id: str | None = None
    history: list[PaymentEvent] = Field(default_factory=list)


UnscreenedReason = Literal["core_unavailable", "core_not_ready", "core_timeout"]
"""Why there is no core decision: network or 5xx; 503 ``not_ready`` (core without models); timeout."""


class UnscreenedPayment(_M):
    """A payment that passed unscreened by the core (fail-open). Anonymised the same way as StoppedPayment:
    no plain IBAN, only the payee name from the bank's request. Creates no cases; the EXECUTED outcome
    goes to the core once it answers again (``outcome_reported``)."""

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
    """What the core answered (for the operator): no request bodies."""
    request_fingerprint: str | None = None
    outcome_reported: bool = False
    outcome_rejected: OutcomeRejection | None = None
    outcome_attempt_at: AwareDatetime | None = None
    """The latest attempt to deliver the outcome to the core."""
    outcome_not_sent: str | None = None
    """No outcome is sent to the core: the core never saw this payment (core_unavailable, core_not_ready) or
    answered 404 after a timeout — it has no decision on it. Not an error and not retried."""

    @property
    def outcome_pending(self) -> bool:
        """The outcome is not delivered yet, the core has not rejected it, and there is someone to send it to
        (``undelivered`` mark)."""
        return not self.outcome_reported and self.outcome_rejected is None and self.outcome_not_sent is None


class FailMode(StrEnum):
    """What to do with a new payment when there is no core decision (GUARD_FAIL_MODE)."""

    OPEN = "open"
    """Let it through unscreened (PASSED_UNSCREENED); the default."""
    CLOSED = "closed"
    """Answer the bank with 503 ``core_unavailable``: the payment does not go through."""


class LifecyclePolicy(_M):
    challenge_ttl_min: int = 30
    """Deadline for answering the questions if neither the core response nor the decision config has one."""
    default_cooling_off_hours: int = 24
    """Pause length if the core did not send cooling_off_hours."""
    confirm_window_hours: int = 48
    """How long after "can confirm from" to wait for the customer's confirmation (pause and WARN deadline)."""


class PaymentOp(StrEnum):
    """What an operator decision does to the payment (applied by lifecycle)."""

    RELEASE = "release"
    KEEP = "keep"
    HOLD = "hold"
    REJECT = "reject"


# ---------------------------------------------------------------------------
# Cases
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
    # Pause speed-up request: only release, keep or hold (BUILD-2, guard.support)
    CaseKind.REVIEW_REQUEST: frozenset({OperatorDecision.RELEASE, OperatorDecision.KEEP, OperatorDecision.HOLD}),
    CaseKind.MULE_ALERT: frozenset({OperatorDecision.MULE_CONFIRMED, OperatorDecision.NOT_MULE}),
}


class Resolution(_M):
    decision: OperatorDecision | None = None
    """None means guard closed the case itself (``auto``): the payment was cancelled by the customer or expired."""
    operator: str
    comment: str = ""
    at: AwareDatetime
    auto: bool = False
    takeover_from: str | None = None
    """Resolved by someone other than the assignee (``takeover=true``): who the case was assigned to."""


class SentToCore(_M):
    decision: OperatorDecision | None = None
    """The decision the core calls were made for (a retry with another decision after a partial send → 409)."""
    label: str | None = None
    label_at: AwareDatetime | None = None
    watchlist_at: AwareDatetime | None = None
    watchlist_rejected: str | None = None
    """The core rejected the watchlist entry (4xx) after the label was sent: case resolved, entry not added."""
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
    """Higher means more urgent."""
    status: CaseStatus = CaseStatus.OPEN
    assignee: str | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    event_time: AwareDatetime
    """Time of the payment or alert: the event_time of the label from the case outcome."""
    summary: str = ""
    """Short human-readable line; the UI uses the structured fields below."""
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
    """What of the decision has already been delivered to the core: a retry after a failure does not resend it."""
    payment_action: PaymentAction | None = None
    """The payment's applied action when the case was opened. A decision on the case after the payment has
    moved to another action (e.g. a case of another kind set HOLD) → 409."""



def queue_order(case: Case) -> tuple[int, int, datetime]:
    """Queue order: unresolved first, then priority (higher first), then oldest."""
    return (1 if case.status == CaseStatus.RESOLVED else 0, -case.priority, case.created_at)


class ResolutionEffects(_M):
    """What follows from an operator decision: the payment action, and the label and watchlist entry for the core."""

    payment_op: PaymentOp | None = None
    label: LabelRow | None = None
    watchlist: WatchlistEntry | None = None


class CaseFilter(_M):
    status: CaseStatus | None = None
    kind: CaseKind | None = None
    assignee: str | None = None


class OperatorLogEntry(_M):
    """Operator action log: append-only."""

    entry_id: str
    at: AwareDatetime
    operator: str
    """Name from X-Operator; ``guard`` — an action by guard itself (closing a case, a core rejection)."""
    case_id: str | None = None
    payment_id: str | None = None
    action: Literal["create", "assign", "resolve", "takeover", "close", "expire_due", "core_rejected",
                    "unscreened"]
    """``unscreened`` — on behalf of ``guard``: the payment passed unscreened, the core did not answer."""
    decision: OperatorDecision | None = None
    comment: str = ""


class Page[T](BaseModel):
    items: list[T]
    total: int
    offset: int
    limit: int


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class GuardError(Exception):
    """Base guard error with an HTTP status and a code for the API response."""

    status = 400
    code = "bad_request"


class Conflict(GuardError):
    """The action is not allowed in the current state (HTTP 409)."""

    status = 409
    code = "conflict"


class Forbidden(GuardError):
    """The action is not for this operator (HTTP 403): the case is assigned to someone else."""

    status = 403
    code = "not_assignee"


class NotFound(GuardError):
    status = 404
    code = "not_found"


class CoreUnavailable(GuardError):
    """The core did not answer (network, timeout, 5xx, 503 not_ready). HTTP 503 where guard cannot
    continue without the core; a new payment with GUARD_FAIL_MODE=open passes unscreened.
    ``reason`` — the reason used for ``unscreened_reason``."""

    status = 503
    code = "core_unavailable"

    def __init__(self, message: str, reason: UnscreenedReason = "core_unavailable") -> None:
        super().__init__(message)
        self.reason: UnscreenedReason = reason


class CoreRejected(GuardError):
    """The core rejected the request (4xx); the core's message is in the text. HTTP 422."""

    status = 422
    code = "core_rejected"

    def __init__(self, message: str, core_status: int) -> None:
        super().__init__(message)
        self.core_status = core_status


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


class GuardStore(Protocol):
    """guard store. Currently files (guard.storage.FileStore); later Postgres behind the same protocol.

    All changes of one request are made inside ``transaction()``. The file implementation is meant
    for a single process: ``transaction()`` is an in-process lock, without rollback. The write order in
    guard.api is chosen so that a failure midway leaves a state that a retried request repairs.
    """

    def transaction(self) -> AbstractContextManager[None]: ...

    def get_payment(self, payment_id: str) -> StoppedPayment | None: ...
    def put_payment(self, payment: StoppedPayment) -> None: ...
    def unsettled_payments(self) -> list[StoppedPayment]:
        """Payments without a final outcome, or with one not yet delivered to the core
        (for POST /v1/payments/expire-due)."""
        ...

    def get_unscreened(self, payment_id: str) -> UnscreenedPayment | None: ...
    def put_unscreened(self, payment: UnscreenedPayment) -> None: ...
    def list_unscreened(self, offset: int, limit: int) -> Page[UnscreenedPayment]:
        """Unscreened payments, newest first."""
        ...
    def undelivered_unscreened(self) -> list[UnscreenedPayment]:
        """Unscreened payments whose outcome has not yet been delivered to the core."""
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
    """The core's HTTP API. Errors: CoreUnavailable (no answer), CoreRejected (4xx)."""

    def decide(self, request: PaymentRequest) -> CoreDecision: ...
    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> CoreDecision: ...
    def report_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> None: ...
    def send_label(self, label: LabelRow) -> None: ...
    def add_watchlist(self, entry: WatchlistEntry) -> None: ...
    def challenge_info(self, flow_id: FlowId) -> ChallengeInfo | None:
        """Scenario questions and deadline from the decision config; None means the config is unavailable."""
        ...
