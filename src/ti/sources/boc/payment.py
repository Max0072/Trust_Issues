"""Живой платёж в песочнице BoC: ``initiate`` → (решение ядра и согласие клиента) → ``execute``.

Адаптер о решениях не знает: вызывающий код сам решает, давать ли клиенту ссылку
согласия и вызывать ли ``execute``. Отменить неисполненный платёж песочница не даёт.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Mapping

from ti.sources.boc.client import BocClient, CustomerContext
from ti.sources.boc.errors import BocResponseError

BOC_BIC = "BCYPCY2N"


@dataclass(frozen=True)
class PaymentOrder:
    debtor_account_id: str
    creditor_account_id: str  # номер счёта BoC или IBAN
    amount: Decimal
    currency: str = "EUR"
    creditor_bank_id: str = BOC_BIC  # BIC банка получателя
    creditor_name: str | None = None
    details: str = ""
    execution_date: date | None = None

    def body(self) -> dict[str, Any]:
        amount = Decimal(self.amount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if amount <= 0:
            raise ValueError("сумма платежа должна быть больше нуля")
        creditor: dict[str, Any] = {"bankId": self.creditor_bank_id, "accountId": self.creditor_account_id}
        if self.creditor_name:
            creditor["name"] = self.creditor_name
        body: dict[str, Any] = {
            "debtor": {"bankId": "", "accountId": self.debtor_account_id},
            "creditor": creditor,
            "transactionAmount": {"amount": float(amount), "currency": self.currency.upper()},
            "paymentDetails": self.details,
        }
        if self.execution_date:
            body["executionDate"] = self.execution_date.strftime("%d/%m/%Y")
        return body


@dataclass(frozen=True)
class InitiatedPayment:
    payment_id: str
    consent_url: str
    status: str | None
    auth_code_needed: bool | None
    charges: Any = field(default=None, repr=False)


@dataclass(frozen=True)
class ExecutedPayment:
    payment_id: str
    code: str | None  # CPLT — исполнен
    ref_number: str | None


@dataclass(frozen=True)
class PaymentStatus:
    payment_id: str
    status: str | None  # PENDING / COMPLETED
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


def check_funds(client: BocClient, subscription_id: str, order: PaymentOrder) -> bool:
    """Хватает ли доступного остатка на сумму поручения (``fundAvailability``)."""
    b = order.body()
    return client.check_funds(subscription_id, {"debtor": b["debtor"], "transactionAmount": b["transactionAmount"]})


def initiate(
    client: BocClient, subscription_id: str, order: PaymentOrder, customer: CustomerContext
) -> InitiatedPayment:
    """Подписать тело, создать платёж (``PENDING``) и вернуть id и ссылку согласия."""
    signed = client.sign(order.body())
    data = client.initiate_payment(subscription_id, signed, customer)
    payment = data.get("payment") if isinstance(data.get("payment"), dict) else data
    payment_id = payment.get("paymentId")
    if not payment_id:
        raise BocResponseError("BoC payments.initiate: в ответе нет paymentId")
    payment_id = str(payment_id)
    auth = data.get("authCodeNeeded")
    return InitiatedPayment(
        payment_id=payment_id,
        consent_url=client.consent_url(payment_id=payment_id),
        status=_opt_str(payment.get("status")),
        auth_code_needed=auth if isinstance(auth, bool) else None,
        charges=payment.get("charges"),
    )


def execute(client: BocClient, subscription_id: str, payment_id: str, code: str) -> ExecutedPayment:
    """После согласия: код из ``redirect_uri`` → токен клиента → исполнение."""
    user_token = client.exchange_code(code)
    data = client.execute_payment(user_token, subscription_id, payment_id)
    return ExecutedPayment(
        payment_id=payment_id,
        code=_opt_str(data.get("code")),
        ref_number=_opt_str(data.get("refNumber")),
    )


def status(client: BocClient, subscription_id: str, payment_id: str) -> PaymentStatus:
    data = client.payment_status(subscription_id, payment_id)
    inner = data.get("payment") if isinstance(data.get("payment"), dict) else data
    raw_status = inner.get("status")
    if isinstance(raw_status, dict):
        raw_status = raw_status.get("code") or raw_status.get("status")
    return PaymentStatus(payment_id=payment_id, status=_opt_str(raw_status or inner.get("code")), raw=data)


def _opt_str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None
