"""guard test helpers: fake clock, fake core (in-memory CoreClient implementation), requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from guard.contracts import (
    ChallengeAnswer,
    ChallengeInfo,
    ClientQuestion,
    CoreDecision,
    CoreRejected,
    CoreUnavailable,
    Decision,
    FlowId,
    LabelRow,
    OutcomeKind,
    PaymentAction,
    PaymentRequest,
    WatchlistEntry,
)

T0 = datetime(2026, 11, 27, 14, 5, tzinfo=timezone.utc)
BANK_KEY, OP_KEY = "bank-key", "op-key"
BANK = {"X-API-Key": BANK_KEY}
OP = {"X-API-Key": OP_KEY, "X-Operator": "olga"}
IBAN = "CY14002001280000000000000004"


class FakeClock:
    def __init__(self, t: datetime = T0) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t

    def advance(self, **kw: float) -> None:
        self.t = self.t + timedelta(**kw)


def request_body(payment_id: str = "pay_1", amount: float = 48000.0) -> dict[str, Any]:
    return {
        "payment_id": payment_id, "customer_id": "cust_maria", "debtor_account_id": "acc_maria_cur",
        "amount": amount, "currency": "EUR", "creditor_iban": IBAN, "creditor_name": "Student Mule",
        "payment_type": "SEPA_INSTANT", "vop_result": "MATCH", "vop_overridden": False, "channel": "MOBILE",
        "device_id": "dev_1",
        "session": {"session_id": "ses_1", "login_at": "2026-11-27T14:02:00Z", "payee_added_in_session": True,
                    "on_active_call": True},
        "requested_at": "2026-11-27T14:05:00Z",
    }


def make_decision(payment_id: str, action: PaymentAction, *, decision_id: str | None = None,
                  cooling_off_hours: int | None = None, mode: str = "LIVE", override: str | None = None,
                  flow: FlowId | None = None) -> Decision:
    if flow is None and action.at_least(PaymentAction.CHALLENGE):
        flow = FlowId.SAFE_ACCOUNT_SCAM
    if cooling_off_hours is None and action.at_least(PaymentAction.COOLING_OFF):
        cooling_off_hours = 24
    return Decision.model_validate({
        "decision_id": decision_id or f"dec_{payment_id}", "payment_id": payment_id, "decision": action,
        "risk_score": 0.9, "reasons": [{"code": "NEW_PAYEE", "weight": 0.4, "text": "First payment to this recipient"}],
        "scam_type_guess": "SAFE_ACCOUNT",
        "action": {"type": action, "flow_id": flow, "cooling_off_hours": cooling_off_hours},
        "override": override, "model_version": "fraud-0001+scam_type-0001+mule-0001@dc-0001", "mode": mode,
    })


@dataclass
class FakeCore:
    """In-memory CoreClient: the decision per payment_id is set in advance, calls are recorded."""

    actions: dict[str, PaymentAction] = field(default_factory=dict)
    applied: dict[str, PaymentAction] = field(default_factory=dict)
    alarming_codes: set[str] = field(default_factory=lambda: {"bank_police_support"})
    available: bool = True
    down_reason: str = "core_unavailable"
    """Reason in CoreUnavailable when ``available`` = False: core_unavailable / core_not_ready / core_timeout."""
    decided: dict[str, Decision] = field(default_factory=dict)
    calls: list[tuple[str, Any]] = field(default_factory=list)
    labels: list[LabelRow] = field(default_factory=list)
    outcomes: list[tuple[str, OutcomeKind, datetime]] = field(default_factory=list)
    watchlist: list[WatchlistEntry] = field(default_factory=list)
    watchlist_down: bool = False
    """The core answers, but POST /v1/serving/watchlist is unavailable (the label goes through, the entry does not)."""
    watchlist_rejects: bool = False
    """POST /v1/serving/watchlist answers 4xx (CoreRejected)."""
    outcome_rejects: bool = False
    """POST /v1/serving/payments/{id}/outcome answers 4xx (CoreRejected)."""
    extra: dict[str, dict[str, Any]] = field(default_factory=dict)
    """payment_id → CoreDecision fields beyond Decision (questions, expires_at, can_confirm_from, …)."""

    def _up(self, what: str) -> None:
        if not self.available:
            raise CoreUnavailable(f"core unavailable ({what})", self.down_reason)  # type: ignore[arg-type]

    def decide(self, request: PaymentRequest) -> CoreDecision:
        self._up("decide")
        self.calls.append(("decide", request.payment_id))
        d = self.decided.get(request.payment_id)
        if d is None:
            d = make_decision(request.payment_id, self.actions.get(request.payment_id, PaymentAction.ALLOW))
            self.decided[request.payment_id] = d
        applied = self.applied.get(request.payment_id, d.decision)
        return CoreDecision(decision=d, applied_action=applied, applied_action_from_core=True,
                            **self.extra.get(request.payment_id, {}))

    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> CoreDecision:
        self._up("answer")
        self.calls.append(("answer", decision_id))
        d = next(x for x in self.decided.values() if x.decision_id == decision_id)
        if any(a.value in self.alarming_codes for a in answers):
            d = make_decision(d.payment_id, PaymentAction.max(d.decision, PaymentAction.HOLD),
                              decision_id=decision_id, override="CUSTOMER_ANSWER", flow=d.action.flow_id)
            self.decided[d.payment_id] = d
        return CoreDecision(decision=d, applied_action=d.decision, applied_action_from_core=True)

    def report_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> None:
        self._up("outcome")
        self.calls.append(("outcome", payment_id))
        if payment_id not in self.decided:  # like the real core: an outcome without a decision → 404
            raise CoreRejected(f"core rejected POST /v1/serving/payments/{payment_id}/outcome: no decision for this payment", 404)
        if self.outcome_rejects:
            raise CoreRejected("core rejected POST /v1/serving/payments/x/outcome: a different outcome is already recorded", 409)
        self.outcomes.append((payment_id, outcome, occurred_at))

    def probe_ready(self) -> tuple[str, str]:
        """/readyz probe: like HttpCoreClient.probe_ready."""
        self.calls.append(("probe", None))
        if not self.available:
            return self.down_reason, f"core unavailable (probe, {self.down_reason})"
        return "ok", ""

    def send_label(self, label: LabelRow) -> None:
        self._up("label")
        self.labels.append(label)

    def add_watchlist(self, entry: WatchlistEntry) -> None:
        self._up("watchlist")
        if self.watchlist_down:
            raise CoreUnavailable("core unavailable (watchlist)")
        if self.watchlist_rejects:
            raise CoreRejected("core rejected POST /v1/serving/watchlist: no decision for this payment", 404)
        self.watchlist.append(entry)

    def challenge_info(self, flow_id: FlowId) -> ChallengeInfo | None:
        self.calls.append(("challenge_info", flow_id.value))
        if not self.available:
            return None
        return ChallengeInfo(flow_id=flow_id, expires_after_minutes=30, questions=[
            ClientQuestion(question_id="called_by", text="Did someone call you and ask you to transfer money?",
                           options=["nobody", "bank_police_support", "other"])])




def stopped_payment(action: PaymentAction = PaymentAction.HOLD, **upd: Any) -> "StoppedPayment":
    """A payment record built straight from the contract — without guard.lifecycle (package tests are independent)."""
    from guard.contracts import StoppedPayment

    d = make_decision("pay_1", action)
    base = StoppedPayment(
        payment_id="pay_1", decision_id=d.decision_id, customer_id="cust_maria", debtor_account_id="acc_maria_cur",
        amount=48000.0, currency="EUR", requested_at=T0, created_at=T0, updated_at=T0, core_decision=action,
        action=action, mode=d.mode, risk_score=d.risk_score, reasons=d.reasons, scam_type_guess=d.scam_type_guess,
        flow_id=d.action.flow_id, cooling_off_hours=d.action.cooling_off_hours,
        confirm_from=T0 + timedelta(hours=24) if action == PaymentAction.COOLING_OFF else None,
        expires_at=T0 + timedelta(hours=72) if action == PaymentAction.COOLING_OFF else None,
    )
    return base.model_copy(update=upd)


def make_case(case_id: str, kind: str = "PAYMENT_HOLD", *, at: datetime = T0, status: str = "OPEN",
              assignee: str | None = None, payment_id: str = "pay_1", priority: int = 60) -> "Case":
    from guard.contracts import CASE_SUBJECT, Case, CaseKind

    k = CaseKind(kind)
    return Case(case_id=case_id, kind=k, subject=CASE_SUBJECT[k], payment_id=payment_id, priority=priority,
                status=status, assignee=assignee, created_at=at, updated_at=at, event_time=T0)
