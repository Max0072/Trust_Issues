"""Проверка файла ремиттанса до отправки в Jinius.

Каждая строка → запрос решения ядра (:class:`JiniusPaymentRequest`, подкласс
``ti.contracts.PaymentRequest`` с признаками SME). Функцию решения передаёт вызывающий
(адаптер ядро не импортирует). Поверх решения ядра — проверки адаптера по истории
«поставщик ↔ IBAN» и по самому файлу. Итог по файлу: отправить всё / без остановленных / стоп.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import StrEnum
from typing import Callable, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from ti.contracts import (
    Channel,
    Decision,
    DecisionMode,
    PaymentAction,
    PaymentRequest,
    PaymentType,
    Reason,
    SessionInfo,
    VopResult,
)
from ti.sources.jinius._history import SupplierHistory, payment_id_for_reference
from ti.sources.jinius._redact import mask_iban
from ti.sources.jinius._remittance import (
    GroupHeader,
    RemittanceFile,
    RemittanceLine,
    iban_is_valid,
    keep_lines,
    names_match,
    normalize_id,
)

log = logging.getLogger("ti.sources.jinius")

DecideFn = Callable[[PaymentRequest], Decision]

SENDABLE_ACTIONS = frozenset({PaymentAction.ALLOW, PaymentAction.WARN})
"""applied_action, при котором строку можно отправить (WARN — с предупреждением)."""

AMOUNT_JUMP_FACTOR = Decimal("3")
"""Сумма больше максимума, уже исполненного этому поставщику, во столько раз — предупреждение."""


class InvoiceInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_invoice_number: str | None = None
    buyer_reference_number: str | None = None
    amount: float | None = None
    currency: str | None = None
    discount: float | None = None
    issue_date: date | None = None


class JiniusPaymentRequest(PaymentRequest):
    """Запрос решения для строки ремиттанса: PaymentRequest + признаки SME.

    Ядро сейчас читает только поля PaymentRequest; поля ниже — для будущих признаков SME и журнала.
    """

    source: str = "jinius"
    remittance_advice_id: str | None = None
    line_no: int = 0
    payment_reference: str
    supplier_name: str | None = None
    supplier_tin: str | None = None
    supplier_vat: str | None = None
    supplier_registration_number: str | None = None
    invoices: list[InvoiceInfo] = Field(default_factory=list)
    invoices_total: float | None = None
    supplier_known: bool | None = None
    """None — истории нет; False — поставщику ещё не платили."""
    iban_known_for_supplier: bool | None = None
    supplier_known_ibans: int | None = None
    supplier_paid_count: int | None = None
    supplier_max_paid: float | None = None
    creditor_name_matches_supplier: bool | None = None


@dataclass(frozen=True)
class ScreenContext:
    """Чего нет в файле, но нужно запросу решения: клиент банка, счёт, канал, сессия.

    ``debtor_account_ids`` — ``debtorDetails.accountNumber`` → ``account_id`` банка;
    иначе ``debtor_account_id``; если и его нет — номер счёта из файла как есть.
    """

    customer_id: str
    device_id: str
    session: SessionInfo
    debtor_account_id: str | None = None
    debtor_account_ids: dict[str, str] = field(default_factory=dict)
    channel: Channel = Channel.WEB
    payment_type: PaymentType = PaymentType.SEPA_CT
    requested_at: datetime | None = None
    mode: DecisionMode | None = None
    today: date | None = None


class CheckCode(StrEnum):
    INVALID_IBAN = "INVALID_IBAN"
    SUPPLIER_IDS_INSUFFICIENT = "SUPPLIER_IDS_INSUFFICIENT"
    DUPLICATE_REFERENCE = "DUPLICATE_REFERENCE"
    REFERENCE_ALREADY_SENT = "REFERENCE_ALREADY_SENT"
    SUPPLIER_IBAN_CHANGED = "SUPPLIER_IBAN_CHANGED"
    IBAN_OF_OTHER_SUPPLIER = "IBAN_OF_OTHER_SUPPLIER"
    SUPPLIER_IDS_CONFLICT = "SUPPLIER_IDS_CONFLICT"
    CREDITOR_NAME_MISMATCH = "CREDITOR_NAME_MISMATCH"
    INVOICE_TOTAL_MISMATCH = "INVOICE_TOTAL_MISMATCH"
    NO_INVOICES = "NO_INVOICES"
    AMOUNT_ABOVE_SUPPLIER_MAX = "AMOUNT_ABOVE_SUPPLIER_MAX"
    DECISION_UNAVAILABLE = "DECISION_UNAVAILABLE"
    # уровень файла
    HEADER_COUNT_MISMATCH = "HEADER_COUNT_MISMATCH"
    HEADER_TOTAL_MISMATCH = "HEADER_TOTAL_MISMATCH"
    EXECUTION_DATE_PAST = "EXECUTION_DATE_PAST"
    TOO_MANY_PAYMENTS = "TOO_MANY_PAYMENTS"
    HOLD_IN_FILE = "HOLD_IN_FILE"


class Check(BaseModel):
    """Проверка адаптера. ``blocking`` — строку (или файл) отправлять нельзя."""

    model_config = ConfigDict(extra="forbid")

    code: CheckCode
    blocking: bool
    text: str


class LineVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_no: int
    """Номер строки в файле, с 0."""
    payment_id: str
    payment_reference: str
    supplier_name: str | None
    creditor_iban_masked: str
    amount: float
    currency: str
    decision: PaymentAction | None
    """Решение ядра; None — ядро не ответило."""
    applied_action: PaymentAction | None
    decision_id: str | None
    risk_score: float | None
    reasons: list[Reason] = Field(default_factory=list)
    """Причины ядра (до трёх)."""
    checks: list[Check] = Field(default_factory=list)
    """Проверки адаптера (история поставщика, реквизиты, счета-фактуры)."""
    sendable: bool

    @property
    def stop_reasons(self) -> list[str]:
        out = [c.text for c in self.checks if c.blocking]
        if self.applied_action is not None and self.applied_action not in SENDABLE_ACTIONS:
            why = "; ".join(r.text for r in self.reasons)
            out.append(f"Решение ядра {self.applied_action.value}" + (f": {why}" if why else ""))
        return out


class FileVerdict(StrEnum):
    SEND_ALL = "SEND_ALL"
    SEND_WITHOUT_STOPPED = "SEND_WITHOUT_STOPPED"
    STOP_FILE = "STOP_FILE"


class ScreeningResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: FileVerdict
    lines: list[LineVerdict]
    file_checks: list[Check] = Field(default_factory=list)
    sendable_lines: list[int]
    stopped_lines: list[int]

    @property
    def summary(self) -> str:
        return (f"{self.verdict.value}: {len(self.sendable_lines)} из {len(self.lines)} строк можно отправить"
                + (f"; остановлено {len(self.stopped_lines)}" if self.stopped_lines else "")
                + ("; " + "; ".join(c.text for c in self.file_checks if c.blocking)
                   if any(c.blocking for c in self.file_checks) else ""))


def without_stopped(file: RemittanceFile, result: ScreeningResult) -> RemittanceFile:
    """Файл только с разрешёнными строками и пересчитанной шапкой (для SEND_WITHOUT_STOPPED)."""
    if result.verdict == FileVerdict.STOP_FILE:
        raise ValueError("файл остановлен целиком: отправлять нельзя")
    return keep_lines(file, result.sendable_lines)


# ---------------------------------------------------------------------------


def _money(v: Decimal) -> str:
    return f"{v:,.2f}".replace(",", " ")


def _line_checks(
    i: int, line: RemittanceLine, history: SupplierHistory | None, ref_counts: Counter[str],
) -> tuple[list[Check], dict[str, object]]:
    """Проверки строки и признаки SME для запроса."""
    pd, sup = line.payment_details, line.supplier
    checks: list[Check] = []
    feats: dict[str, object] = {}
    iban = line.iban

    if not iban_is_valid(iban):
        checks.append(Check(code=CheckCode.INVALID_IBAN, blocking=True,
                            text=f"IBAN {mask_iban(iban)} с неверной контрольной суммой"))
    n_ids = sum(1 for v in (sup.tax_identification_number, sup.vat_number, sup.company_registration_number)
                if normalize_id(v))
    if n_ids < 2:
        checks.append(Check(code=CheckCode.SUPPLIER_IDS_INSUFFICIENT, blocking=True,
                            text="У поставщика меньше двух реквизитов из TIN, VAT, рег. номера (Jinius не примет)"))
    if ref_counts[line.reference] > 1:
        checks.append(Check(code=CheckCode.DUPLICATE_REFERENCE, blocking=True,
                            text=f"Reference {line.reference} повторяется в файле"))
    if history is not None and line.reference in history.references:
        checks.append(Check(code=CheckCode.REFERENCE_ALREADY_SENT, blocking=True,
                            text=f"Reference {line.reference} уже отправлялся в Jinius (повторная оплата?)"))

    name_ok = names_match(pd.creditor_details.creditor_name, sup.company_name)
    feats["creditor_name_matches_supplier"] = name_ok
    if name_ok is False:
        checks.append(Check(code=CheckCode.CREDITOR_NAME_MISMATCH, blocking=False,
                            text=f"Имя получателя «{pd.creditor_details.creditor_name}» не совпадает "
                                 f"с поставщиком «{sup.company_name}»"))

    if line.invoices:
        inv_total = sum(((x.amount or Decimal("0")) - (x.discount or Decimal("0")) for x in line.invoices),
                        Decimal("0"))
        feats["invoices_total"] = float(inv_total)
        if abs(inv_total - pd.amount) > Decimal("0.01"):
            checks.append(Check(code=CheckCode.INVOICE_TOTAL_MISMATCH, blocking=False,
                                text=f"Сумма счетов-фактур {_money(inv_total)} ≠ сумме платежа {_money(pd.amount)}"))
    else:
        checks.append(Check(code=CheckCode.NO_INVOICES, blocking=False, text="В строке нет счетов-фактур"))

    if history is not None:
        m = history.match(sup.tax_identification_number, sup.vat_number, sup.company_registration_number,
                          sup.company_name or pd.creditor_details.creditor_name)
        feats["supplier_known"] = m is not None
        if m is not None:
            rec = m.supplier
            known_iban = iban in rec.ibans
            feats.update(iban_known_for_supplier=known_iban, supplier_known_ibans=len(rec.ibans),
                         supplier_paid_count=sum(s.paid_count for s in rec.ibans.values()),
                         supplier_max_paid=float(rec.max_paid))
            if not known_iban:
                last = max(rec.ibans, key=lambda k: rec.ibans[k].last_paid_at or datetime.min.replace(
                    tzinfo=timezone.utc))
                checks.append(Check(
                    code=CheckCode.SUPPLIER_IBAN_CHANGED, blocking=True,
                    text=(f"Новый IBAN {mask_iban(iban)} у известного поставщика «{rec.display_name}»: "
                          f"раньше платили на {mask_iban(last)}"
                          + (" (поставщик опознан только по имени)" if m.by == "name" else "")
                          + ". Подтвердите реквизиты звонком по известному номеру")))
            if m.conflicting_ids:
                checks.append(Check(code=CheckCode.SUPPLIER_IDS_CONFLICT, blocking=False,
                                    text="Реквизиты поставщика не совпадают с прошлыми платежами: "
                                         + ", ".join(m.conflicting_ids)))
            if rec.max_paid > 0 and pd.amount > rec.max_paid * AMOUNT_JUMP_FACTOR:
                checks.append(Check(code=CheckCode.AMOUNT_ABOVE_SUPPLIER_MAX, blocking=False,
                                    text=f"Сумма {_money(pd.amount)} больше прежнего максимума поставщику "
                                         f"({_money(rec.max_paid)}) в {pd.amount / rec.max_paid:.1f} раза"))
        else:
            feats.update(iban_known_for_supplier=False, supplier_known_ibans=0, supplier_paid_count=0)
        others = [o for o in history.owners_of(iban) if m is None or o is not m.supplier]
        if others:
            checks.append(Check(code=CheckCode.IBAN_OF_OTHER_SUPPLIER, blocking=False,
                                text=f"На IBAN {mask_iban(iban)} раньше платили другому поставщику "
                                     f"«{others[0].display_name}»"))
    return checks, feats


def _request(
    i: int, line: RemittanceLine, header: GroupHeader | None, ctx: ScreenContext, feats: dict[str, object],
) -> JiniusPaymentRequest:
    pd, sup = line.payment_details, line.supplier
    acct_no = pd.debtor_details.account_number
    debtor = ctx.debtor_account_ids.get(acct_no or "") or ctx.debtor_account_id or acct_no or ""
    inv_numbers = [x.supplier_invoice_number for x in line.invoices if x.supplier_invoice_number]
    remittance_info = pd.payment_reference + (f"; invoices {', '.join(inv_numbers)}" if inv_numbers else "")
    return JiniusPaymentRequest(
        payment_id=payment_id_for_reference(pd.payment_reference),
        customer_id=ctx.customer_id,
        debtor_account_id=debtor,
        amount=float(pd.amount),
        currency=pd.currency,
        creditor_iban=line.iban,
        creditor_name=pd.creditor_details.creditor_name,
        remittance_info=remittance_info,
        payment_type=ctx.payment_type,
        vop_result=VopResult.NOT_AVAILABLE,
        vop_overridden=False,
        channel=ctx.channel,
        device_id=ctx.device_id,
        session=ctx.session,
        requested_at=ctx.requested_at or datetime.now(timezone.utc),
        mode=ctx.mode,
        remittance_advice_id=header.remittance_advice_id if header else None,
        line_no=i,
        payment_reference=pd.payment_reference,
        supplier_name=sup.company_name,
        supplier_tin=sup.tax_identification_number,
        supplier_vat=sup.vat_number,
        supplier_registration_number=sup.company_registration_number,
        invoices=[InvoiceInfo.model_validate(x.model_dump(include=set(InvoiceInfo.model_fields)))
                  for x in line.invoices],
        **feats,  # type: ignore[arg-type]
    )


def _file_checks(header: GroupHeader | None, lines: Sequence[RemittanceLine], today: date) -> list[Check]:
    out: list[Check] = []
    if len(lines) > 2000:
        out.append(Check(code=CheckCode.TOO_MANY_PAYMENTS, blocking=True,
                         text=f"{len(lines)} платежей: Jinius принимает до 2000"))
    if header is None:
        return out
    if header.number_of_payments is not None and header.number_of_payments != len(lines):
        out.append(Check(code=CheckCode.HEADER_COUNT_MISMATCH, blocking=True,
                         text=f"В шапке {header.number_of_payments} платежей, в файле {len(lines)}"))
    total = sum((x.payment_details.amount for x in lines), Decimal("0"))
    if header.total_amount is not None and abs(header.total_amount - total) > Decimal("0.01"):
        # Jinius это расхождение не проверяет (docs/jinius.md, «Проверено»): признак правки файла.
        out.append(Check(code=CheckCode.HEADER_TOTAL_MISMATCH, blocking=True,
                         text=f"Итог в шапке {_money(header.total_amount)} ≠ сумме строк {_money(total)}"))
    if header.execution_date is not None and header.execution_date < today:
        out.append(Check(code=CheckCode.EXECUTION_DATE_PAST, blocking=True,
                         text=f"Дата исполнения {header.execution_date} в прошлом"))
    return out


def screen(
    lines: RemittanceFile | Iterable[RemittanceLine | dict],
    decide: DecideFn,
    *,
    context: ScreenContext,
    history: SupplierHistory | None = None,
    header: GroupHeader | None = None,
) -> ScreeningResult:
    """Проверить строки ремиттанса до отправки.

    ``decide`` — функция решения ядра (например, обёртка над ``POST /v1/serving/decisions``).
    Строку можно отправлять, если ядро ответило ALLOW/WARN (по ``applied_action``) и нет
    блокирующих проверок адаптера. Итог по файлу:

    * STOP_FILE — блокирующая проверка файла (шапка, дата, лимит), хоть одна строка HOLD,
      или остановлены все строки;
    * SEND_WITHOUT_STOPPED — остановлена часть строк (файл без них — :func:`without_stopped`);
    * SEND_ALL — всё можно отправить.

    Ошибка ``decide`` по строке не роняет проверку: строка остановлена (DECISION_UNAVAILABLE).
    """
    if isinstance(lines, RemittanceFile):
        header = header or lines.header
        items = list(lines.lines)
    else:
        items = [x if isinstance(x, RemittanceLine) else RemittanceLine.model_validate(x) for x in lines]
    today = context.today or (context.requested_at or datetime.now(timezone.utc)).date()
    ref_counts = Counter(x.reference for x in items)

    verdicts: list[LineVerdict] = []
    for i, line in enumerate(items):
        checks, feats = _line_checks(i, line, history, ref_counts)
        req = _request(i, line, header, context, feats)
        decision: Decision | None = None
        try:
            decision = decide(req)
        except Exception as e:  # noqa: BLE001 — ядро недоступно: строку не отправляем
            log.warning("jinius screen: решение по строке %s недоступно: %s", i, type(e).__name__)
            checks.append(Check(code=CheckCode.DECISION_UNAVAILABLE, blocking=True,
                                text="Решение ядра недоступно: строку не отправлять до повторной проверки"))
        applied = decision.applied_action if decision else None
        sendable = (applied in SENDABLE_ACTIONS) and not any(c.blocking for c in checks)
        verdicts.append(LineVerdict(
            line_no=i, payment_id=req.payment_id, payment_reference=line.reference,
            supplier_name=line.supplier.company_name, creditor_iban_masked=mask_iban(line.iban),
            amount=float(line.payment_details.amount), currency=line.payment_details.currency,
            decision=decision.decision if decision else None, applied_action=applied,
            decision_id=decision.decision_id if decision else None,
            risk_score=decision.risk_score if decision else None,
            reasons=list(decision.reasons) if decision else [], checks=checks, sendable=sendable,
        ))

    file_checks = _file_checks(header, items, today)
    if any(v.applied_action == PaymentAction.HOLD for v in verdicts):
        file_checks.append(Check(code=CheckCode.HOLD_IN_FILE, blocking=True,
                                 text="В файле платёж с решением HOLD: файл остановлен целиком до разбора"))
    ok = [v.line_no for v in verdicts if v.sendable]
    stopped = [v.line_no for v in verdicts if not v.sendable]
    if any(c.blocking for c in file_checks) or not ok:
        verdict = FileVerdict.STOP_FILE
    elif stopped:
        verdict = FileVerdict.SEND_WITHOUT_STOPPED
    else:
        verdict = FileVerdict.SEND_ALL
    result = ScreeningResult(verdict=verdict, lines=verdicts, file_checks=file_checks,
                             sendable_lines=ok, stopped_lines=stopped)
    log.info("jinius screen: %s", result.summary)
    return result
