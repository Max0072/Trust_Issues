"""DEMO_FAKE=1: an in-memory stand-in for guard, so the UI can be shown without guard and core.

Same routes and JSON shapes as guard (guard/src/guard/api/app.py, guard/README.md). The decision
comes from simple rules over what the bank knows about the payment (``by_rules``: the session signals and
whether this customer has paid this payee before, from the bank's database), by amount for a customer the bank
does not know (``pick``), or from the ``X-Demo-Scenario`` header (ALLOW, WARN, CHALLENGE,
COOLING_OFF, HOLD, or CORE_DOWN: the core does not answer and guard, fail-open, lets the payment pass
unscreened — ``PASSED_UNSCREENED``, listed by ``GET /v1/payments/unscreened``, counted in ``/healthz``). Client reasons are ``{code, text}``, case reasons ``{code, weight, text}``,
questions carry ``question_id`` and option codes; the UI translates by code. ``GET /v1/cases/{id}``
returns ``{case, payment, card}`` with structured fields and the payment history.

``mode="SHADOW"`` acts like the core in shadow mode: the decision is computed and returned, but the
applied action is ALLOW, so nothing is stopped. The fake plays the core too, so the card gets the
payee's country and last 4 IBAN characters, as guard shows them when the core returns them.
The pause is short (``cooling_off_s``) so the countdown finishes during a demo. Not thread-safe
beyond a single lock; state is lost on restart.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

ACTIONS = ("ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD")
CORE_DOWN = "CORE_DOWN"
"""Scenario: the core does not answer; guard (GUARD_FAIL_MODE=open) passes the payment unscreened."""
FINAL = ("CONFIRMED", "CANCELLED", "EXPIRED", "REJECTED")

# Texts as the core renders them (ti.contracts.reasons): guard passes them to the client as is.
REASON_TEXT = {
    "NEW_PAYEE": "Новый получатель",
    "INSTANT_PAYMENT": "Мгновенный перевод: деньги уйдут за секунды",
    "ON_ACTIVE_CALL": "Перевод во время телефонного звонка",
    "AMOUNT_X_P95": "Сумма в 12 раз больше обычной",
    "SAVINGS_DRAINED": "За 7 дней со сбережений переведено 30,000 EUR",
    "SUSPICIOUS_REFERENCE": "Назначение платежа типично для мошеннических схем",
    "CRYPTO_OR_EMI_PAYEE": "Получатель — криптобиржа или платёжное учреждение",
    "PAYEE_MULE_SCORE": "Счёт получателя похож на счёт-дроп",
    "REMOTE_ACCESS": "Активен удалённый доступ или демонстрация экрана",
    "CUSTOMER_ANSWER": "Тревожный ответ клиента на вопросы",
    "PASSTHROUGH_FLOW": "Деньги быстро уходят со счёта дальше",
    "MANY_NEW_SENDERS_48H": "9 новых отправителей за 48 часов",
    "VICTIM_INFLOWS": "Входящие похожи на переводы жертв",
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "ALLOW": {"risk": 0.04, "reasons": [], "scam": "UNKNOWN", "flow": None},
    "WARN": {"risk": 0.31, "reasons": [("NEW_PAYEE", 0.21), ("INSTANT_PAYMENT", 0.1)], "scam": "PURCHASE",
             "flow": None},
    "CHALLENGE": {"risk": 0.58, "reasons": [("NEW_PAYEE", 0.3), ("AMOUNT_X_P95", 0.25), ("ON_ACTIVE_CALL", 0.2)],
                  "scam": "SAFE_ACCOUNT", "flow": "safe_account_scam"},
    "COOLING_OFF": {"risk": 0.77, "reasons": [("SAVINGS_DRAINED", 0.34), ("CRYPTO_OR_EMI_PAYEE", 0.28),
                                              ("NEW_PAYEE", 0.12)], "scam": "INVESTMENT", "flow": "investment_scam"},
    "HOLD": {"risk": 0.94, "reasons": [("PAYEE_MULE_SCORE", 0.41), ("ON_ACTIVE_CALL", 0.3),
                                       ("REMOTE_ACCESS", 0.2)], "scam": "SAFE_ACCOUNT", "flow": "safe_account_scam"},
}

# Core challenge flows (ti.decision._defaults): question texts in Russian, answer codes; "!" = alarming.
_CALLED_BY = ("called_by", "Вам звонили и просили перевести деньги?", ["no", "!bank_police_support", "other_person"])
_HELPER = ("helper", "Вам кто-то помогает с этим переводом?", ["no", "relative", "!remote_access"])
FLOWS: dict[str, list[tuple[str, str, list[str]]]] = {
    "safe_account_scam": [_CALLED_BY, ("purpose", "Зачем этот перевод?",
                                       ["purchase", "family", "!safe_or_new_account", "other"]), _HELPER],
    "investment_scam": [("purpose", "Зачем этот перевод?",
                         ["own_account", "purchase", "!promised_income_or_recovery", "other"]), _HELPER],
}

PRIORITY = {"PAYMENT_HOLD": 50, "ALARMING_ANSWER": 70, "REVIEW_REQUEST": 60, "MULE_ALERT": 40}
DECISIONS = {
    "PAYMENT_HOLD": {"release", "keep", "hold", "fraud_confirmed", "honest_confirmed"},
    "ALARMING_ANSWER": {"release", "keep", "hold", "fraud_confirmed", "honest_confirmed"},
    "REVIEW_REQUEST": {"release", "keep", "hold"},
    "MULE_ALERT": {"mule_confirmed", "not_mule"},
}
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def _iso(t: datetime | None) -> str | None:
    return t.isoformat().replace("+00:00", "Z") if t is not None else None


def pick(amount: float) -> str:
    """Default scenario by amount (EUR): <500 ALLOW, <2000 WARN, <10000 CHALLENGE, <30000 COOLING_OFF, else HOLD."""
    if amount < 500:
        return "ALLOW"
    if amount < 2000:
        return "WARN"
    if amount < 10000:
        return "CHALLENGE"
    if amount < 30000:
        return "COOLING_OFF"
    return "HOLD"


INVESTMENT_WORDS = ("invest", "trading", "crypto", "deposit to")


def by_rules(data: dict[str, Any], ctx: dict[str, Any] | None) -> str | None:
    """What the fake expects the core to say, from the request and the bank's ``ctx`` (``BankDB.payee_context``):
    a call or remote access → HOLD; a crypto platform or an investment reference → COOLING_OFF; a name the
    customer has paid, new bank details → CHALLENGE; a payee they never paid → WARN; a payee they have paid → ALLOW.
    ``ctx`` None (not the bank's customer) → None: decided by amount."""
    if ctx is None:
        return None
    s = data.get("session") or {}
    if s.get("on_active_call") or s.get("remote_access_active") or s.get("screen_sharing_active"):
        return "HOLD"
    ref = str(data.get("remittance_info") or "").lower()
    if ctx.get("crypto") or any(w in ref for w in INVESTMENT_WORDS):
        return "COOLING_OFF"
    if not ctx.get("payee_payments"):
        return "CHALLENGE" if ctx.get("name_known") else "WARN"
    return "ALLOW"


class _Err(Exception):
    def __init__(self, status: int, error: str, message: str) -> None:
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


class FakeGuard:
    def __init__(self, cooling_off_s: int = 90, challenge_ttl_s: int = 600, confirm_window_s: int = 48 * 3600,
                 clock: Callable[[], datetime] | None = None, seed: bool = True, mode: str = "LIVE",
                 mule_account: str | None = None) -> None:
        if mode not in ("LIVE", "SHADOW"):
            raise ValueError("mode must be LIVE or SHADOW")
        self.mode = mode
        self.last_mode: str | None = None
        self.last_mode_at: datetime | None = None
        self.cooling_off_s = cooling_off_s
        self.challenge_ttl_s = challenge_ttl_s
        self.confirm_window_s = confirm_window_s
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.payments: dict[str, dict[str, Any]] = {}
        self.cases: dict[str, dict[str, Any]] = {}
        self.log: list[dict[str, Any]] = []
        self.unscreened: dict[str, dict[str, Any]] = {}
        self.unscreened_since_start = 0
        self.core_link: dict[str, Any] = {"state": "unknown", "at": None, "since": None}
        self._n = 0
        self._lock = threading.Lock()
        self.mule_account = mule_account
        self._seeded = bool(seed and mule_account)
        """Account of the seeded mule alert: from the bank's database (its newest account); None — no alert."""
        if seed and mule_account:
            self._seed()

    # ------------------------------------------------------------------ entry

    def reset(self) -> dict[str, int]:
        """Demo reset: drop payments, cases, the log and unscreened payments; the seeded mule alert comes back."""
        with self._lock:
            counts = {"payments": len(self.payments), "cases": len(self.cases), "operator_log": len(self.log),
                      "unscreened": len(self.unscreened)}
            self.payments.clear()
            self.cases.clear()
            self.log.clear()
            self.unscreened.clear()
            self.unscreened_since_start = 0
            self.last_mode = self.last_mode_at = None
            self._n = 0
        if self._seeded:
            self._seed()
        return counts
    def handle(self, method: str, path: str, query: dict[str, str], body: bytes, *, operator: str | None = None,
               scenario: str | None = None, context: dict[str, Any] | None = None) -> tuple[int, Any]:
        """``context`` — what the bank knows about a new payment (see ``by_rules``)."""
        with self._lock:
            try:
                data = json.loads(body) if body else None
                if not scenario and context is not None and isinstance(data, dict):
                    scenario = by_rules(data, context)
                return self._route(method, path.strip("/").split("/"), query, data, operator, scenario)
            except _Err as e:
                return e.status, {"error": e.error, "message": e.message}
            except (ValueError, TypeError, KeyError) as e:
                return 422, {"error": "validation", "message": f"bad body: {type(e).__name__}"}

    def _route(self, method: str, parts: list[str], q: dict[str, str], data: Any, operator: str | None,
               scenario: str | None) -> tuple[int, Any]:
        if parts == ["healthz"]:
            return 200, {"status": "ok", "fake": True, "core_mode": self.last_mode,
                         "core_mode_at": _iso(self.last_mode_at), "fail_mode": "open",
                         "core_link": dict(self.core_link), "unscreened_since_start": self.unscreened_since_start}
        # все маршруты guard, кроме /healthz, живут под /v1
        if len(parts) < 2 or parts[0] != "v1":
            raise _Err(404, "http", "Not Found")
        parts = parts[1:]
        head = parts[0]
        if head == "payments":
            if len(parts) == 1 and method == "POST":
                return 200, self.create_payment(data, scenario)
            if parts[1:] == ["unscreened"] and method == "GET":
                return 200, self.list_unscreened(q)
            pid = self._id(parts[1])
            if len(parts) == 2 and method == "GET" and pid in self.unscreened:
                return 200, self.unscreened_view(self.unscreened[pid])
            if pid in self.unscreened:
                raise _Err(409, "conflict", f"payment {pid} passed unscreened: nothing to do with it")
            if len(parts) == 2 and method == "GET":
                return 200, self.view(self._load(pid))
            if len(parts) == 3 and method == "POST":
                op = parts[2]
                if op == "answers":
                    return 200, self.answers(pid, data)
                if op == "confirm":
                    return 200, self.confirm(pid)
                if op == "cancel":
                    return 200, self.cancel(pid)
                if op == "review-request":
                    return 200, self.review_request(pid)
        if head == "operator-log" and method == "GET":
            items = [e for e in self.log if not q.get("case_id") or e["case_id"] == q["case_id"]]
            return 200, self._page(list(reversed(items)), q, 100)
        if head == "cases":
            if len(parts) == 1 and method == "GET":
                return 200, self.list_cases(q)
            cid = self._id(parts[1])
            if len(parts) == 2 and method == "GET":
                c = self._case(cid)
                if c.get("payment_id") in self.payments:
                    p = self._load(c["payment_id"])
                    return 200, {"case": c, "payment": self.view(p), "card": self.card(p)}
                return 200, {"case": c, "payment": None, "card": None}
            who = self._who(operator)
            if len(parts) == 3 and method == "POST" and parts[2] == "assign":
                return 200, self.assign(cid, (data or {}).get("assignee") or who, who)
            if len(parts) == 3 and method == "POST" and parts[2] == "resolve":
                return 200, self.resolve(cid, data or {}, who)
        raise _Err(404, "http", "Not Found")

    # -------------------------------------------------------------- helpers
    def now(self) -> datetime:
        return self.clock()

    @staticmethod
    def _id(v: str) -> str:
        if not _ID.match(v):
            raise _Err(400, "bad_request", "bad id")
        return v

    @staticmethod
    def _who(operator: str | None) -> str:
        if not operator or not operator.strip():
            raise _Err(400, "bad_request", "X-Operator header required")
        return operator.strip()[:100]

    @staticmethod
    def _page(items: list[Any], q: dict[str, str], default_limit: int) -> dict[str, Any]:
        offset, limit = int(q.get("offset", 0)), int(q.get("limit", default_limit))
        return {"items": items[offset:offset + limit], "total": len(items), "offset": offset, "limit": limit}

    def _next_case_id(self) -> str:
        self._n += 1
        return f"case_{self._n:05d}"

    def _case(self, cid: str) -> dict[str, Any]:
        if cid not in self.cases:
            raise _Err(404, "not_found", f"no case {cid}")
        return self.cases[cid]

    def _load(self, pid: str) -> dict[str, Any]:
        p = self.payments.get(pid)
        if p is None:
            raise _Err(404, "not_found", f"no stopped payment {pid}")
        now = self.now()
        if p["final"] is None and p["expires_at"] is not None and now >= p["expires_at"] and p["action"] != "HOLD":
            self._finish(p, "EXPIRED", p["expires_at"])
            self._event(p, "expired", "guard", at=p["expires_at"])
        return p

    def _finish(self, p: dict[str, Any], final: str, at: datetime | None = None) -> None:
        p["final"], p["final_at"] = final, at or self.now()

    def _event(self, p: dict[str, Any], event: str, actor: str, operator: str | None = None,
               at: datetime | None = None) -> None:
        """Same shape as guard.contracts.PaymentEvent: state after the event."""
        at = at or self.now()
        p["history"].append({"at": _iso(at), "event": event, "actor": actor, "status": self.status(p, at),
                             "action": p["action"], "operator": operator})

    def status(self, p: dict[str, Any], at: datetime | None = None) -> str:
        """Same order as guard.lifecycle.status."""
        if p["final"] is not None:
            return p["final"]
        now = at or self.now()
        if p["expires_at"] is not None and now >= p["expires_at"]:
            return "EXPIRED"
        if p["action"] == "HOLD":
            return "HOLD"
        if p["confirm_from"] is None:
            return "AWAITING_ANSWERS"
        if now < p["confirm_from"]:
            return "COOLING_OFF"
        if p["action"] == "WARN":
            return "WARNED"
        return "READY_TO_CONFIRM"

    def view(self, p: dict[str, Any]) -> dict[str, Any]:
        st = self.status(p)
        can_answer = (p["flow_id"] is not None and not p["answers"]
                      and st in ("AWAITING_ANSWERS", "COOLING_OFF", "READY_TO_CONFIRM"))
        return {
            "payment_id": p["payment_id"], "decision_id": p["decision_id"], "status": st,
            "decision": p["core_decision"], "applied_action": p["action"], "mode": "LIVE",
            "passes": st == "CONFIRMED",
            "can_confirm": st in ("WARNED", "READY_TO_CONFIRM"),
            "can_answer": can_answer,
            "can_request_review": st == "COOLING_OFF",
            "show": {
                "warning": True, "reasons": [{"code": r["code"], "text": r["text"]} for r in p["reasons"]],
                "flow_id": p["flow_id"], "questions": p["questions"] if can_answer else [],
                "confirm_from": _iso(p["confirm_from"]), "expires_at": _iso(p["expires_at"]),
            },
            "case_ids": list(p["case_ids"]), "review_case_id": p["review_case_id"],
            "final_at": _iso(p["final_at"]), "outcome_reported": True if p["final"] else None,
        }

    def card(self, p: dict[str, Any]) -> dict[str, Any]:
        """guard's PaymentCard: what the operator card shows. No full IBAN."""
        return {
            "payment_id": p["payment_id"], "decision_id": p["decision_id"], "customer_id": p["customer_id"],
            "debtor_account_id": p["debtor_account_id"], "amount": p["amount"], "currency": p["currency"],
            "requested_at": _iso(p["requested_at"]), "creditor_name": p["creditor_name"],
            "creditor_country": p["creditor_country"],
            "creditor_iban_masked": f"•••• {p['creditor_iban_last4']}" if p["creditor_iban_last4"] else None,
            "status": self.status(p), "core_decision": p["core_decision"], "applied_action": p["action"],
            "mode": "LIVE", "risk_score": p["risk_score"], "scam_type_guess": p["scam_type_guess"],
            "reasons": list(p["reasons"]), "flow_id": p["flow_id"], "questions": list(p["questions"]),
            "answers": list(p["answers"]), "confirm_from": _iso(p["confirm_from"]), "expires_at": _iso(p["expires_at"]),
            "released_by_operator": p["released_by_operator"], "notify_trusted_contact": p["action"] == "HOLD",
            "history": list(p["history"]), "final_at": _iso(p["final_at"]),
            "outcome_reported": True if p["final"] else None,
        }

    def _new_case(self, kind: str, p: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
        now = self.now()
        c = {
            "case_id": self._next_case_id(), "kind": kind,
            "subject": "ACCOUNT" if kind == "MULE_ALERT" else "PAYMENT",
            "payment_id": p["payment_id"] if p else None, "account_id": None,
            "decision_id": p["decision_id"] if p else None, "alert_id": None,
            "priority": PRIORITY[kind], "status": "OPEN", "assignee": None,
            "created_at": _iso(now), "updated_at": _iso(now),
            "event_time": _iso(p["requested_at"]) if p else _iso(now),
            "summary": f"{p['amount']:.2f} {p['currency']}, решение ядра {p['core_decision']}" if p else "",
            "amount": p["amount"] if p else None, "currency": p["currency"] if p else None,
            "core_decision": p["core_decision"] if p else None,
            "risk_score": p["risk_score"] if p else None, "reasons": list(p["reasons"]) if p else [],
            "scam_type_guess": p["scam_type_guess"] if p else None, "mule_score": None,
            "recommended_action": None, "linked_victims": [], "resolution": None,
            "sent": {"decision": None, "label": None, "label_at": None, "watchlist_at": None},
        }
        c.update(extra)
        self.cases[c["case_id"]] = c
        if p is not None:
            p["case_ids"].append(c["case_id"])
        return c

    def _find_case(self, kind: str, pid: str) -> dict[str, Any] | None:
        return next((c for c in self.cases.values()
                     if c["kind"] == kind and c["payment_id"] == pid and c["status"] != "RESOLVED"), None)

    def _open_cases(self, pid: str) -> list[dict[str, Any]]:
        return [c for c in self.cases.values() if c["payment_id"] == pid and c["status"] != "RESOLVED"]

    def _seed(self) -> None:
        now = self.now()
        reasons = [{"code": c, "weight": w, "text": REASON_TEXT[c]}
                   for c, w in (("MANY_NEW_SENDERS_48H", 0.38), ("PASSTHROUGH_FLOW", 0.33), ("VICTIM_INFLOWS", 0.2))]
        self._new_case("MULE_ALERT", account_id=self.mule_account, alert_id="alert_demo_0001",
                       mule_score=0.91, recommended_action="FREEZE_AND_REVIEW", reasons=reasons,
                       linked_victims=["pay_victim_0007", "pay_victim_0011"],
                       event_time=_iso(now - timedelta(hours=3)),
                       summary="mule_score 0.91, рекомендация FREEZE_AND_REVIEW")
        self.log.append({"entry_id": f"log_{uuid.uuid4().hex[:16]}", "at": _iso(now), "operator": "core-alerts",
                         "case_id": "case_00001", "action": "create", "decision": None,
                         "comment": "алерт alert_demo_0001"})

    def _log(self, operator: str, case_id: str | None, action: str, decision: str | None = None, comment: str = "",
             payment_id: str | None = None) -> None:
        self.log.append({"entry_id": f"log_{uuid.uuid4().hex[:16]}", "at": _iso(self.now()), "operator": operator,
                         "case_id": case_id, "payment_id": payment_id, "action": action, "decision": decision,
                         "comment": comment})

    def _link(self, state: str) -> None:
        now = _iso(self.now())
        if state != self.core_link["state"]:
            self.core_link["since"] = now
        self.core_link.update(state=state, at=now)

    # ---------------------------------------------------------- unscreened
    def pass_unscreened(self, pid: str, data: dict[str, Any], amount: float) -> dict[str, Any]:
        """Guard's fail-open: no decision from the core, the payment passes unscreened. No case; a log entry."""
        self._link("core_unavailable")
        now = self.now()
        u = {"payment_id": pid, "customer_id": data.get("customer_id"), "debtor_account_id": data.get("debtor_account_id"),
             "amount": amount, "currency": str(data.get("currency", "EUR")),
             "creditor_name": str(data.get("creditor_name") or "") or None, "requested_at": _iso(now),
             "passed_at": _iso(now), "unscreened_reason": "core_unavailable",
             "core_error": "core did not answer (fake: CORE_DOWN)", "outcome_reported": False, "outcome_error": None,
             "undelivered": True}
        self.unscreened[pid] = u
        self.unscreened_since_start += 1
        self._log("guard", None, "unscreened", payment_id=pid,
                  comment=f"платёж пропущен без проверки (core_unavailable): {amount:.2f} {u['currency']}")
        return self.unscreened_view(u)

    @staticmethod
    def unscreened_view(u: dict[str, Any]) -> dict[str, Any]:
        return {"payment_id": u["payment_id"], "decision_id": None, "status": "PASSED_UNSCREENED", "decision": None,
                "applied_action": None, "mode": None, "passes": True, "unscreened_reason": u["unscreened_reason"],
                "can_confirm": False, "can_answer": False, "can_request_review": False,
                "show": {"warning": False, "reasons": [], "flow_id": None, "questions": [], "confirm_from": None,
                         "expires_at": None},
                "case_ids": [], "review_case_id": None, "final_at": u["passed_at"],
                "outcome_reported": u["outcome_reported"], "outcome_error": None,
                "undelivered": [{"what": "outcome", "message": "outcome not delivered to the core yet"}]
                if u["undelivered"] else []}

    def list_unscreened(self, q: dict[str, str]) -> dict[str, Any]:
        items = sorted(self.unscreened.values(), key=lambda u: u["passed_at"], reverse=True)
        page = self._page(items, q, 50)
        page.update(since_start=self.unscreened_since_start, undelivered=sum(1 for u in items if u["undelivered"]))
        return page

    # ----------------------------------------------------------------- bank
    def create_payment(self, data: Any, scenario: str | None) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise _Err(422, "validation", "body must be a payment request")
        pid = str(data.get("payment_id", ""))
        self._id(pid)
        amount = float(data["amount"])
        if amount <= 0:
            raise _Err(422, "validation", "amount must be > 0")
        if pid in self.payments:
            return self.view(self._load(pid))
        if pid in self.unscreened:
            return self.unscreened_view(self.unscreened[pid])
        sc = (scenario or "").upper()
        if sc == CORE_DOWN:
            return self.pass_unscreened(pid, data, amount)
        self._link("ok")
        action = sc if sc in ACTIONS else pick(amount)
        spec = SCENARIOS[action]
        decision_id = f"dec_{uuid.uuid4().hex[:12]}"
        self.last_mode, self.last_mode_at = self.mode, self.now()
        if action == "ALLOW" or self.mode == "SHADOW":
            # SHADOW: the decision is only logged by the core; guard keeps no state and the payment passes
            return {"payment_id": pid, "decision_id": decision_id, "status": "ALLOWED", "decision": action,
                    "applied_action": "ALLOW", "mode": self.mode, "passes": True,
                    "show": {"warning": False, "reasons": [], "questions": []}}
        now = self.now()
        flow = spec["flow"] if action == "CHALLENGE" else None
        questions = [{"question_id": qid, "text": text, "options": [o.lstrip("!") for o in opts]}
                     for qid, text, opts in FLOWS.get(flow or "", [])]
        confirm_from = expires_at = None
        if action == "WARN":
            confirm_from = now
        elif action == "CHALLENGE":
            expires_at = now + timedelta(seconds=self.challenge_ttl_s)
        elif action == "COOLING_OFF":
            confirm_from = now + timedelta(seconds=self.cooling_off_s)
            expires_at = confirm_from + timedelta(seconds=self.confirm_window_s)
        iban = re.sub(r"\s+", "", str(data.get("creditor_iban") or "")).upper()
        p = {
            "payment_id": pid, "decision_id": decision_id, "customer_id": data.get("customer_id"),
            "debtor_account_id": data.get("debtor_account_id"),
            "amount": amount, "currency": str(data.get("currency", "EUR")), "requested_at": now,
            "creditor_name": str(data.get("creditor_name") or "") or None,
            # As if the core returned creditor_country / creditor_iban_last4 (the full IBAN is not kept)
            "creditor_country": iban[:2] if len(iban) > 8 else None,
            "creditor_iban_last4": iban[-4:] if len(iban) > 8 else None,
            "released_by_operator": False, "history": [],
            "core_decision": action, "action": action, "risk_score": spec["risk"],
            "reasons": [{"code": c, "weight": w, "text": REASON_TEXT[c]} for c, w in spec["reasons"]],
            "scam_type_guess": spec["scam"], "flow_id": flow, "questions": questions, "answers": [],
            "confirm_from": confirm_from, "expires_at": expires_at, "final": None, "final_at": None,
            "case_ids": [], "review_case_id": None,
        }
        self.payments[pid] = p
        self._event(p, "opened", "core")
        if action == "HOLD":
            self._new_case("PAYMENT_HOLD", p)
        return self.view(p)

    def answers(self, pid: str, data: Any) -> dict[str, Any]:
        p = self._load(pid)
        if not self.view(p)["can_answer"]:
            raise _Err(409, "conflict", f"answers not accepted: {self.status(p)}")
        answers = (data or {}).get("answers")
        if not isinstance(answers, list) or not answers:
            raise _Err(422, "validation", "answers required")
        self.last_mode, self.last_mode_at = self.mode, self.now()
        alarming = {qid: {o.lstrip("!") for o in opts if o.startswith("!")}
                    for qid, _, opts in FLOWS.get(p["flow_id"] or "", [])}
        p["answers"] = [{"question_id": str(a["question_id"]), "value": str(a["value"]),
                         "answered_at": a.get("answered_at") or _iso(self.now())} for a in answers]
        if any(a["value"] in alarming.get(a["question_id"], set()) for a in p["answers"]):
            p["core_decision"] = p["action"] = "HOLD"
            p["confirm_from"] = p["expires_at"] = None
            p["reasons"] = [{"code": "CUSTOMER_ANSWER", "weight": 1.0, "text": REASON_TEXT["CUSTOMER_ANSWER"]},
                            *p["reasons"]][:3]
            self._event(p, "raised_by_answers", "client")
            self._new_case("ALARMING_ANSWER", p)
        else:
            if p["confirm_from"] is None:
                p["confirm_from"] = self.now()
            self._event(p, "answered", "client")
        return self.view(p)

    def confirm(self, pid: str) -> dict[str, Any]:
        p = self._load(pid)
        st = self.status(p)
        if st not in ("WARNED", "READY_TO_CONFIRM"):
            raise _Err(409, "conflict", f"cannot confirm: {st}")
        self._finish(p, "CONFIRMED")
        self._event(p, "confirmed", "client")
        return self.view(p)

    def cancel(self, pid: str) -> dict[str, Any]:
        p = self._load(pid)
        if p["final"] == "CANCELLED":
            return self.view(p)
        if p["final"] is not None:
            raise _Err(409, "conflict", f"already final: {p['final']}")
        self._finish(p, "CANCELLED")
        self._event(p, "cancelled", "client")
        return self.view(p)

    def review_request(self, pid: str) -> dict[str, Any]:
        p = self._load(pid)
        existing = self._find_case("REVIEW_REQUEST", pid)
        if existing is not None:
            return {"case_id": existing["case_id"], "created": False, "payment": self.view(p)}
        if self.status(p) != "COOLING_OFF":
            raise _Err(409, "conflict", "review is only for a payment on pause")
        c = self._new_case("REVIEW_REQUEST", p, summary=(
            f"клиент просит ускорить паузу: {p['amount']:.2f} {p['currency']}, пауза до {_iso(p['confirm_from'])}"))
        p["review_case_id"] = c["case_id"]
        return {"case_id": c["case_id"], "created": True, "payment": self.view(p)}

    # ------------------------------------------------------------- operator
    def list_cases(self, q: dict[str, str]) -> dict[str, Any]:
        items = [c for c in self.cases.values()
                 if (not q.get("status") or c["status"] == q["status"])
                 and (not q.get("kind") or c["kind"] == q["kind"])
                 and (not q.get("assignee") or c["assignee"] == q["assignee"])]
        items.sort(key=lambda c: (1 if c["status"] == "RESOLVED" else 0, -c["priority"], c["created_at"]))
        return self._page(items, q, 50)

    def assign(self, cid: str, assignee: str, who: str) -> dict[str, Any]:
        c = self._case(cid)
        if c["status"] == "RESOLVED":
            raise _Err(409, "conflict", "case already resolved")
        c.update(assignee=str(assignee)[:100], status="IN_PROGRESS", updated_at=_iso(self.now()))
        self._log(who, cid, "assign", comment=f"исполнитель {c['assignee']}")
        return c

    def resolve(self, cid: str, data: dict[str, Any], who: str) -> dict[str, Any]:
        c = self._case(cid)
        decision = data.get("decision")
        comment = str(data.get("comment", ""))[:2000]
        if c["status"] == "RESOLVED":
            raise _Err(409, "conflict", "case already resolved")
        if decision not in DECISIONS[c["kind"]]:
            raise _Err(400, "bad_request", f"decision {decision!r} not allowed for {c['kind']}")
        p = self.payments.get(c["payment_id"]) if c.get("payment_id") else None
        now = self.now()
        if p is not None:
            self._load(p["payment_id"])
            if p["final"] is not None and decision in ("release", "hold"):
                raise _Err(409, "conflict", f"payment already final: {p['final']}")
            if p["final"] is None:
                if decision in ("release", "honest_confirmed"):
                    if p["action"] == "HOLD" or p["expires_at"] is None:
                        p["expires_at"] = now + timedelta(seconds=self.confirm_window_s)
                    if p["action"] == "HOLD":
                        p["action"] = "COOLING_OFF"
                    p["confirm_from"], p["released_by_operator"] = now, True
                    self._event(p, "operator_release", "operator", who)
                elif decision == "hold":
                    p["action"], p["confirm_from"], p["expires_at"] = "HOLD", None, None
                    self._event(p, "operator_hold", "operator", who)
                elif decision == "fraud_confirmed":
                    self._finish(p, "REJECTED")
                    self._event(p, "operator_reject", "operator", who)
        label = {"fraud_confirmed": "FRAUD", "honest_confirmed": "HONEST", "mule_confirmed": "MULE",
                 "not_mule": "NOT_MULE"}.get(decision)
        watchlist = decision in ("mule_confirmed", "fraud_confirmed")
        c.update(status="RESOLVED", updated_at=_iso(now),
                 resolution={"decision": decision, "operator": who, "comment": comment, "at": _iso(now)},
                 sent={"decision": decision if label or watchlist else None, "label": label,
                       "label_at": _iso(now) if label else None, "watchlist_at": _iso(now) if watchlist else None})
        self._log(who, cid, "resolve", decision, comment)
        if p is not None and p["final"] is None and p["action"] == "HOLD" and not self._open_cases(p["payment_id"]):
            # HOLD has no deadline: after hold/keep the payment must stay in the queue with a new case
            self._new_case("PAYMENT_HOLD", p)
        return {"case": c, "payment": self.view(p) if p else None,
                "sent": {"label": label, "watchlist": watchlist}}
