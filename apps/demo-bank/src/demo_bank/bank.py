"""Bank side of the demo: executes a payment in the Bank of Cyprus sandbox after guard let it pass.

The core only decides; guard only applies the decision. Moving the money is the bank app's job:

1. The browser asks guard for a decision through the proxy (``POST /api/bank/v1/payments``). The
   server keeps the payment order from that request body (it is the bank's own data) in memory.
2. As soon as a guard answer for this payment says ``passes: true`` (ALLOW at once, or CONFIRMED
   after the client confirmed), the server starts execution once per payment:
   * BoC configured: ``initiate`` in the sandbox, a consent link with a one-time ``state``
     (short TTL) goes to the browser (``execution.consent_url``);
   * BoC not configured: nothing is sent anywhere, execution is ``SIMULATED``.
3. The bank returns the client to ``GET /bank/boc/callback?state=…&code=…`` → ``execute`` →
   ``EXECUTED`` / ``FAILED`` / ``NOT_AUTHORISED``. The client screen polls
   ``GET /bank/payments/{id}/execution``.

Uses the ``ti.sources.boc`` adapter from the core repository (path dependency), not the core service.
No secrets, tokens or IBANs in answers or logs: execution state holds ids, status and the bank reference.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Mapping

from ti.sources import boc
from ti.sources.boc.payment import BOC_BIC

log = logging.getLogger("demo_bank.bank")

REQUIRED_ENV = ("BOC_CLIENT_ID", "BOC_CLIENT_SECRET", "BOC_SUBSCRIPTION_ID", "BOC_REDIRECT_URI",
                "BOC_DEBTOR_ACCOUNT_ID")
"""All of them → real execution in the sandbox; any missing → execution is simulated."""
ENV_NAMES = (*REQUIRED_ENV, "BOC_BASE_URL", "BOC_TIMEOUT_S", "BOC_CREDITOR_BANK_ID", "BOC_CREDITOR_ACCOUNT_ID")
CALLBACK_PATH = "/bank/boc/callback"
DEFAULT_TIMEOUT_S = "8"
"""Per call to BoC. Initiation is three calls (token, sign, initiate) inside the client's request, so the adapter's
20 s would keep the phone spinning for a minute when the sandbox hangs; 8 s bounds it to ~25 s, then FAILED."""

STATE_TTL_S = 10 * 60
"""How long the one-time consent ``state`` lives: enough to approve the payment in the bank."""
MAX_ORDERS = 10_000
STATE_RE = re.compile(r"^[A-Za-z0-9_-]{20,100}$")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

# execution statuses
SIMULATED = "SIMULATED"
AWAITING_CONSENT = "AWAITING_CONSENT"
EXECUTED = "EXECUTED"
FAILED = "FAILED"
NOT_AUTHORISED = "NOT_AUTHORISED"
EXPIRED = "EXPIRED"
UNCONFIRMED = "UNCONFIRMED"
"""execute did not answer and the status check did not say COMPLETED: the money may or may not have left."""
FINAL = frozenset({SIMULATED, EXECUTED, FAILED, NOT_AUTHORISED, EXPIRED, UNCONFIRMED})

TEXT = {
    SIMULATED: "Executed (simulated — bank sandbox not configured)",
    AWAITING_CONSENT: "Approve the payment in your bank to send it",
    EXECUTED: "Executed in the bank sandbox",
    FAILED: "The bank did not execute the payment",
    NOT_AUTHORISED: "The payment was not authorised in the bank",
    EXPIRED: "The bank approval link expired; the payment was not executed",
    UNCONFIRMED: "The bank did not confirm the payment in time",
}


def boc_env_from(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    e = os.environ if environ is None else environ
    return {k: e[k] for k in ENV_NAMES if (e.get(k) or "").strip()}


def missing_env(env: Mapping[str, str]) -> list[str]:
    return [n for n in REQUIRED_ENV if not (env.get(n) or "").strip()]


@dataclass(frozen=True)
class Order:
    """What the bank needs to execute the payment: from the request it sent to guard."""

    payment_id: str
    creditor_iban: str = field(repr=False)
    amount: Decimal
    currency: str
    creditor_name: str | None
    details: str
    device_id: str
    session_id: str
    login_ts: int | None
    customer_ip: str

    @classmethod
    def from_request(cls, data: Mapping[str, Any], customer_ip: str) -> "Order | None":
        """None if the body is not a usable payment request (guard will refuse it anyway)."""
        try:
            pid = str(data["payment_id"])
            if not _ID.match(pid):
                return None
            amount = Decimal(str(data["amount"]))
            session = data.get("session") or {}
            login = session.get("login_at")
            login_ts = int(datetime.fromisoformat(str(login).replace("Z", "+00:00")).timestamp()) if login else None
            return cls(
                payment_id=pid,
                creditor_iban=re.sub(r"\s+", "", str(data["creditor_iban"])).upper(),
                amount=amount,
                currency=str(data.get("currency") or "EUR").upper(),
                creditor_name=(str(data.get("creditor_name") or "").strip() or None),
                details=str(data.get("remittance_info") or ""),
                device_id=str(data.get("device_id") or "unknown-device"),
                session_id=str(session.get("session_id") or pid),
                login_ts=login_ts,
                customer_ip=customer_ip or "0.0.0.0",
            )
        except (KeyError, TypeError, ValueError, InvalidOperation):
            return None


@dataclass
class _Pending:
    payment_id: str
    boc_payment_id: str
    expires_at: float


class BankExecutor:
    """In-memory orders, executions and one-time consent states. Thread-safe with one lock."""

    def __init__(self, env: Mapping[str, str] | None = None, transport: boc.Transport | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.env = dict(env or {})
        self.transport = transport
        self.clock = clock
        self.orders: dict[str, Order] = {}
        self.executions: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, _Pending] = {}
        self._lock = threading.Lock()
        self._client: boc.BocClient | None = None

    def reset(self) -> dict[str, int]:
        """Forget every order, execution and pending consent (demo reset); counts of what was dropped."""
        with self._lock:
            counts = {"orders": len(self.orders), "executions": len(self.executions), "pending": len(self._pending)}
            self.orders.clear()
            self.executions.clear()
            self._pending.clear()
        return counts

    # ------------------------------------------------------------- config
    @property
    def configured(self) -> bool:
        return not missing_env(self.env)

    def _boc(self) -> tuple[boc.BocClient, str]:
        if self._client is None:
            env = {"BOC_TIMEOUT_S": DEFAULT_TIMEOUT_S, **self.env}
            self._client = boc.BocClient(boc.BocSettings.from_env(env), self.transport)
        return self._client, self.env["BOC_SUBSCRIPTION_ID"].strip()

    # ------------------------------------------------------------- orders
    def remember(self, data: Any, customer_ip: str) -> None:
        """Keep the payment order from the request the browser sent to guard (first one wins)."""
        if not isinstance(data, Mapping):
            return
        order = Order.from_request(data, customer_ip)
        if order is None:
            return
        with self._lock:
            if order.payment_id in self.orders:
                return
            while len(self.orders) >= MAX_ORDERS:
                old = next(iter(self.orders))
                self.orders.pop(old, None)
                self.executions.pop(old, None)
            self.orders[order.payment_id] = order

    # ---------------------------------------------------------- execution
    def get(self, payment_id: str) -> dict[str, Any] | None:
        with self._lock:
            ex = self.executions.get(payment_id)
            if ex is not None and ex["status"] == AWAITING_CONSENT and self.clock() >= ex["_expires_at"]:
                self._set(ex, EXPIRED)
            return _public(ex) if ex is not None else None

    def on_passes(self, payment_id: str) -> dict[str, Any] | None:
        """Guard says the payment passes: start execution once. Returns the execution (public form)."""
        with self._lock:
            ex = self.executions.get(payment_id)
            if ex is not None:
                return _public(ex)
            order = self.orders.get(payment_id)
            if order is None:
                return None  # not a payment this server sent: nothing to execute
            ex = {"payment_id": payment_id, "status": None, "text": "", "bank_payment_id": None,
                  "bank_reference": None, "consent_url": None, "_expires_at": 0.0}
            self.executions[payment_id] = ex
            if not self.configured:
                self._set(ex, SIMULATED)
                log.info("payment %s: simulated execution (BoC not configured)", payment_id)
                return _public(ex)
        # network call outside the lock
        try:
            client, sub = self._boc()
            initiated = boc.initiate(client, sub, self._boc_order(order), boc.CustomerContext(
                device=order.device_id, ip=order.customer_ip, session_id=order.session_id,
                login_timestamp=order.login_ts))
        except Exception as exc:  # noqa: BLE001 — any failure must end in FAILED, never in a stuck "Sending…"
            log.warning("payment %s: BoC initiate failed (%s)", payment_id, type(exc).__name__)
            with self._lock:
                self._set(ex, FAILED)
                return _public(ex)
        token = secrets.token_urlsafe(32)
        with self._lock:
            now = self.clock()
            for k in [k for k, v in self._pending.items() if v.expires_at <= now]:
                del self._pending[k]
            self._pending[token] = _Pending(payment_id, initiated.payment_id, now + STATE_TTL_S)
            ex.update(bank_payment_id=initiated.payment_id, consent_url=f"{initiated.consent_url}&state={token}",
                      _expires_at=now + STATE_TTL_S)
            self._set(ex, AWAITING_CONSENT)
            log.info("payment %s: BoC payment initiated, waiting for client consent", payment_id)
            return _public(ex)

    def callback(self, state: str | None, code: str | None, error: str | None) -> tuple[int, dict[str, Any] | None, str]:
        """Return from the bank's consent page → (http status, execution or None, text for the page)."""
        if state is None and (code or error):
            state = self._only_pending()
        if not state or not STATE_RE.match(state):
            return 400, None, "The link is invalid. Start the payment again."
        with self._lock:
            pending = self._pending.pop(state, None)
            ex = self.executions.get(pending.payment_id) if pending is not None else None
            if pending is None or ex is None or pending.expires_at <= self.clock():
                if ex is not None and ex["status"] == AWAITING_CONSENT:
                    self._set(ex, EXPIRED)
                return 400, None, "The link has expired or was already used. Start the payment again."
            if error or not code:
                self._set(ex, NOT_AUTHORISED)
                log.info("payment %s: consent not given in the bank", pending.payment_id)
                return 200, _public(ex), TEXT[NOT_AUTHORISED] + "."
        try:
            client, sub = self._boc()
            user_token = client.exchange_code(code)
        except Exception as exc:  # noqa: BLE001 — no client token: nothing was sent
            log.warning("payment %s: BoC code exchange failed (%s)", pending.payment_id, type(exc).__name__)
            with self._lock:
                self._set(ex, FAILED)
                return 502, _public(ex), TEXT[FAILED] + "."
        try:
            data = client.execute_payment(user_token, sub, pending.boc_payment_id)
            executed = boc.ExecutedPayment(pending.boc_payment_id, _opt(data.get("code")), _opt(data.get("refNumber")))
        except Exception as exc:  # noqa: BLE001
            log.warning("payment %s: BoC execute failed (%s)", pending.payment_id, type(exc).__name__)
            if isinstance(exc, boc.BocHTTPError):
                with self._lock:  # the bank answered with a refusal: not executed
                    self._set(ex, FAILED)
                    return 502, _public(ex), TEXT[FAILED] + "."
            # no clear answer from execute: the money may have left — ask the bank once
            done = self._completed(pending.boc_payment_id)
            with self._lock:
                if done:
                    self._set(ex, EXECUTED)
                    return 200, _public(ex), "Your payment has been sent."
                self._set(ex, UNCONFIRMED)
                return 504, _public(ex), TEXT[UNCONFIRMED] + ". Check the account statement before sending it again."
        with self._lock:
            ex["bank_reference"] = executed.ref_number
            self._set(ex, EXECUTED)
        log.info("payment %s: executed in BoC (code %s)", pending.payment_id, executed.code)
        ref = f" Bank reference: {executed.ref_number}." if executed.ref_number else ""
        return 200, _public(ex), "Your payment has been sent." + ref

    # ------------------------------------------------------------ helpers
    def _only_pending(self) -> str | None:
        """BoC returned without ``state`` (not verified that the sandbox echoes it): if exactly one consent is
        waiting, it is that one. With two or more it is ambiguous and the return is refused."""
        with self._lock:
            now = self.clock()
            live = [k for k, v in self._pending.items() if v.expires_at > now]
        if len(live) == 1:
            log.info("BoC callback without state: matched the only pending consent")
            return live[0]
        return None

    def _completed(self, boc_payment_id: str) -> bool:
        try:
            client, sub = self._boc()
            return (boc.status(client, sub, boc_payment_id).status or "").upper() in ("COMPLETED", "CPLT")
        except Exception as exc:  # noqa: BLE001
            log.warning("BoC status check failed (%s)", type(exc).__name__)
            return False

    def _boc_order(self, order: Order) -> boc.PaymentOrder:
        bank_id = (self.env.get("BOC_CREDITOR_BANK_ID") or "").strip() or BOC_BIC
        return boc.PaymentOrder(
            debtor_account_id=self.env["BOC_DEBTOR_ACCOUNT_ID"].strip(),
            # BOC_CREDITOR_ACCOUNT_ID: send every demo payment to one sandbox account (the form's IBANs are
            # made up and the sandbox was only verified with its own account numbers)
            creditor_account_id=(self.env.get("BOC_CREDITOR_ACCOUNT_ID") or "").strip() or order.creditor_iban,
            amount=order.amount,
            currency=order.currency,
            creditor_bank_id=bank_id,
            creditor_name=order.creditor_name,
            details=order.details,
        )

    @staticmethod
    def _set(ex: dict[str, Any], status: str) -> None:
        ex["status"], ex["text"] = status, TEXT[status]
        if status in FINAL:
            ex["consent_url"] = None


def _opt(v: Any) -> str | None:
    return (str(v).strip() or None) if v is not None else None


def _public(ex: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in ex.items() if not k.startswith("_")}
