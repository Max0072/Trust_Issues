"""История отправленных платежей Jinius: разбор, «поставщик ↔ IBAN», файлы загрузки (payees, payments).

Ответ ``GET /v3/remittances/sent/payments`` описан в docs/jinius.md только перечнем полей
(``toAccountIban``, ``toBeneficiaryName``, реквизиты поставщика, ``fromAccountId``, сумма, статус,
``paidOn``, ``bankTransactionNumber``), поэтому разбор ищет каждое поле по нескольким именам,
без учёта регистра, в самой записи и во вложенном объекте поставщика.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Mapping

from ti.contracts import (
    Channel,
    InstitutionType,
    PayeeNameType,
    PaymentOutcome,
    PaymentType,
    VopResult,
    arrow_schema,
    iban_country,
    write_entity,
)
from ti.sources.jinius._remittance import name_tokens, names_match, normalize_id, normalize_iban


class JiniusPaymentStatus(StrEnum):
    PENDING_APPROVAL = "PendingApproval"
    PAID = "Paid"
    FAILED = "Failed"
    REJECTED_BY_USER = "RejectedByUser"
    DOCUMENT_VALIDATION_FAILED = "DocumentValidationFailed"
    EXPIRED = "Expired"
    UNKNOWN = "Unknown"


# Итог платежа Jinius → payments.outcome. PendingApproval — не итог: такие строки не выгружаются.
# Failed / RejectedByUser — не метки фрода (data-spec.md, «Что даёт каждый источник»).
OUTCOME_BY_STATUS: dict[JiniusPaymentStatus, PaymentOutcome] = {
    JiniusPaymentStatus.PAID: PaymentOutcome.EXECUTED,
    JiniusPaymentStatus.FAILED: PaymentOutcome.REJECTED,
    JiniusPaymentStatus.DOCUMENT_VALIDATION_FAILED: PaymentOutcome.REJECTED,
    JiniusPaymentStatus.REJECTED_BY_USER: PaymentOutcome.CANCELLED_BY_CUSTOMER,
    JiniusPaymentStatus.EXPIRED: PaymentOutcome.CANCELLED_BY_CUSTOMER,
}

# Код банка CY (3 цифры после контрольных) → BIC. Только то, в чём уверены; остальное — None.
CY_BIC_BY_BANK_CODE: dict[str, str] = {
    "002": "BCYPCY2N",  # Bank of Cyprus
    "005": "HEBACY2N",  # Hellenic Bank
    "018": "ERBKCY2N",  # Eurobank Cyprus
}


def bic_for_iban(iban: str) -> str | None:
    s = normalize_iban(iban)
    if s.startswith("CY"):
        return CY_BIC_BY_BANK_CODE.get(s[4:7])
    return None


def payment_id_for_reference(reference: str) -> str:
    """payment_id в нашем контракте: ``paymentReference`` уникален во всех файлах Jinius."""
    return f"jinius:{reference}"


# ---------------------------------------------------------------------------
# Разбор
# ---------------------------------------------------------------------------

_SUPPLIER_KEYS = ("supplier", "supplierDetails", "creditor", "beneficiary")


def _lower(d: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k).lower(): v for k, v in d.items()}


def _pick(d: Mapping[str, Any], *names: str) -> Any:
    ld = _lower(d)
    for n in names:
        v = ld.get(n.lower())
        if v not in (None, ""):
            return v
    return None


def _dt(v: Any) -> datetime | None:
    if v in (None, ""):
        return None
    if isinstance(v, datetime):
        dt = v
    else:
        s = str(v).strip().replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _dec(v: Any) -> Decimal | None:
    if v in (None, ""):
        return None
    try:
        return Decimal(str(v))
    except InvalidOperation:
        return None


@dataclass(frozen=True)
class SentPayment:
    """Один отправленный платёж из истории Jinius."""

    payment_reference: str
    iban: str
    beneficiary_name: str | None
    supplier_name: str | None
    supplier_tin: str | None
    supplier_vat: str | None
    supplier_reg_no: str | None
    from_account_id: str | None
    amount: Decimal
    currency: str
    status: JiniusPaymentStatus
    created_at: datetime | None
    paid_on: datetime | None
    batch_no: str | None = None

    @property
    def is_paid(self) -> bool:
        return self.status == JiniusPaymentStatus.PAID

    @property
    def seen_at(self) -> datetime | None:
        return self.created_at or self.paid_on


def parse_sent_payment(item: Mapping[str, Any]) -> SentPayment | None:
    """Одна запись ответа → SentPayment. Без IBAN, суммы или reference — None."""
    sup: Mapping[str, Any] = {}
    for k in _SUPPLIER_KEYS:
        v = _pick(item, k)
        if isinstance(v, Mapping):
            sup = v
            break

    def both(*names: str) -> Any:
        return _pick(item, *names) or (_pick(sup, *names) if sup else None)

    iban = _pick(item, "toAccountIban", "creditorIban", "iban", "toIban")
    amount = _dec(_pick(item, "amount", "paymentAmount", "totalAmount"))
    ref = _pick(item, "paymentReference", "paymentReferenceId", "reference", "id")
    if not iban or amount is None or ref is None:
        return None
    raw_status = str(_pick(item, "status", "paymentStatus", "statusName") or "")
    try:
        status = JiniusPaymentStatus(raw_status)
    except ValueError:
        status = next((s for s in JiniusPaymentStatus if s.value.lower() == raw_status.lower()),
                      JiniusPaymentStatus.UNKNOWN)
    return SentPayment(
        payment_reference=str(ref),
        iban=normalize_iban(str(iban)),
        beneficiary_name=_pick(item, "toBeneficiaryName", "beneficiaryName", "creditorName"),
        supplier_name=both("supplierName", "companyName", "supplierCompanyName", "name"),
        supplier_tin=both("supplierTaxIdentificationNumber", "taxIdentificationNumber", "tin",
                          "supplierTin"),
        supplier_vat=both("supplierVatNumber", "vatNumber", "vat", "supplierVat"),
        supplier_reg_no=both("supplierCompanyRegistrationNumber", "companyRegistrationNumber",
                             "registrationNumber", "regNumber"),
        from_account_id=_pick(item, "fromAccountId", "debtorAccountNumber", "fromAccount"),
        amount=amount,
        currency=str(_pick(item, "currency", "currencyCode") or "EUR").upper(),
        status=status,
        created_at=_dt(_pick(item, "createdOn", "createdAt", "creationDateTime", "createdDate",
                             "requestedExecutionDate", "executionDate", "actualExecutionDate")),
        paid_on=_dt(_pick(item, "paidOn", "paidAt", "completedOn")),
        batch_no=_pick(item, "batchNo", "processingId", "remittanceAdviceId"),
    )


def parse_sent_payments(items: Iterable[Mapping[str, Any]]) -> list[SentPayment]:
    out = [p for p in (parse_sent_payment(x) for x in items) if p is not None]
    seen: dict[str, SentPayment] = {}
    for p in out:  # одна запись на reference; при повторе — последняя
        seen[p.payment_reference] = p
    return list(seen.values())


# ---------------------------------------------------------------------------
# Поставщик ↔ IBAN
# ---------------------------------------------------------------------------


@dataclass
class IbanStats:
    paid_count: int = 0
    paid_total: Decimal = Decimal("0")
    max_amount: Decimal = Decimal("0")
    first_paid_at: datetime | None = None
    last_paid_at: datetime | None = None


@dataclass
class SupplierRecord:
    ids: dict[str, set[str]] = field(default_factory=lambda: {"tin": set(), "vat": set(), "reg": set()})
    names: set[str] = field(default_factory=set)
    ibans: dict[str, IbanStats] = field(default_factory=dict)
    """Только IBAN, на которые платёж этому поставщику исполнен (Paid)."""

    @property
    def max_paid(self) -> Decimal:
        return max((s.max_amount for s in self.ibans.values()), default=Decimal("0"))

    @property
    def display_name(self) -> str | None:
        return sorted(self.names)[0] if self.names else None


@dataclass(frozen=True)
class SupplierMatch:
    supplier: SupplierRecord
    by: str
    """``ids`` — совпал хотя бы один реквизит; ``name`` — только имя."""
    conflicting_ids: tuple[str, ...] = ()
    """Реквизиты, которые у известного поставщика другие (``tin``/``vat``/``reg``)."""


class SupplierHistory:
    """Кому и на какие IBAN платили. Известный поставщик = есть исполненный платёж (Paid)."""

    def __init__(self, payments: Iterable[SentPayment] = ()) -> None:
        self._suppliers: list[SupplierRecord] = []
        self._by_id: dict[tuple[str, str], int] = {}
        self._iban_owners: dict[str, set[int]] = {}
        self.references: set[str] = set()
        for p in payments:
            self.add(p)

    def __len__(self) -> int:
        return len(self._suppliers)

    def add(self, p: SentPayment) -> None:
        self.references.add(p.payment_reference)
        if not p.is_paid:
            return
        ids = {"tin": normalize_id(p.supplier_tin), "vat": normalize_id(p.supplier_vat),
               "reg": normalize_id(p.supplier_reg_no)}
        name = p.supplier_name or p.beneficiary_name
        idx = self._find_index(ids, name)
        if idx is None:
            idx = len(self._suppliers)
            self._suppliers.append(SupplierRecord())
        rec = self._suppliers[idx]
        for k, v in ids.items():
            if v:
                rec.ids[k].add(v)
                self._by_id.setdefault((k, v), idx)
        if name:
            rec.names.add(name)
        st = rec.ibans.setdefault(p.iban, IbanStats())
        st.paid_count += 1
        st.paid_total += p.amount
        st.max_amount = max(st.max_amount, p.amount)
        t = p.paid_on or p.created_at
        if t:
            st.first_paid_at = min(filter(None, (st.first_paid_at, t)))
            st.last_paid_at = max(filter(None, (st.last_paid_at, t)))
        self._iban_owners.setdefault(p.iban, set()).add(idx)

    def _find_index(self, ids: Mapping[str, str | None], name: str | None) -> int | None:
        for k, v in ids.items():
            if v and (k, v) in self._by_id:
                return self._by_id[(k, v)]
        if not any(ids.values()) and name_tokens(name):
            for i, rec in enumerate(self._suppliers):
                if any(names_match(name, n) for n in rec.names):
                    return i
        return None

    def match(self, tin: str | None, vat: str | None, reg_no: str | None, name: str | None) -> SupplierMatch | None:
        ids = {"tin": normalize_id(tin), "vat": normalize_id(vat), "reg": normalize_id(reg_no)}
        for k, v in ids.items():
            if v and (k, v) in self._by_id:
                rec = self._suppliers[self._by_id[(k, v)]]
                conflicts = tuple(kk for kk, vv in ids.items() if vv and rec.ids[kk] and vv not in rec.ids[kk])
                return SupplierMatch(rec, "ids", conflicts)
        if name_tokens(name):
            for rec in self._suppliers:
                if any(names_match(name, n) for n in rec.names):
                    return SupplierMatch(rec, "name")
        return None

    def owners_of(self, iban: str) -> list[SupplierRecord]:
        return [self._suppliers[i] for i in sorted(self._iban_owners.get(normalize_iban(iban), ()))]


# ---------------------------------------------------------------------------
# Файлы загрузки
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportContext:
    """Чего нет в Jinius, но требует контракт загрузки: клиент банка, его счёт, устройство, сессия.

    ``account_ids`` — ``fromAccountId`` Jinius → ``account_id`` банка; иначе ``debtor_account_id``.
    """

    customer_id: str
    debtor_account_id: str
    device_id: str
    session_id: str
    account_ids: Mapping[str, str] = field(default_factory=dict)
    own_ibans: frozenset[str] = frozenset()
    channel: Channel = Channel.WEB
    payment_type: PaymentType = PaymentType.SEPA_CT


@dataclass
class UploadExport:
    payees: list[dict[str, Any]]
    payments: list[dict[str, Any]]
    skipped_pending: int = 0
    skipped_non_eur: int = 0
    skipped_no_time: int = 0
    missing_bic: int = 0

    def write(self, out_dir: Path, fmt: str = "parquet") -> dict[str, Path]:
        """Записать ``payees`` и ``payments`` в upload-схеме контракта (IBAN хеширует datasets при commit)."""
        import pyarrow as pa

        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        for entity, rows in (("payees", self.payees), ("payments", self.payments)):
            cols = list(rows[0]) if rows else None
            table = pa.Table.from_pylist(rows, schema=arrow_schema(entity, stored=False, columns=cols)) \
                if rows else arrow_schema(entity, stored=False).empty_table()
            path = out_dir / f"{entity}.{fmt}"
            if fmt == "parquet":
                write_entity(path, table, entity, stored=False)
            elif fmt == "csv":
                import pyarrow.csv as pcsv

                pcsv.write_csv(table, path)
            else:
                raise ValueError(f"формат {fmt}: только parquet или csv")
            paths[entity] = path
        return paths


def history_to_upload(
    payments: Iterable[SentPayment], ctx: ExportContext, *, as_of: datetime | None = None,
) -> UploadExport:
    """История Jinius → строки ``payees`` и ``payments`` нашего контракта загрузки.

    * payments: только платежи с итогом (Paid → EXECUTED, Failed → REJECTED, RejectedByUser/Expired →
      CANCELLED_BY_CUSTOMER); PendingApproval пропускается до следующей выгрузки.
      ``event_time = requested_at`` — создание платежа, ``known_at`` — ``paidOn`` или ``as_of``.
    * payees: пара клиент–IBAN, снимок на ``as_of`` (``first_paid_at``/``payments_count`` — только Paid).
      ``payee_id`` — порядковый номер по первому появлению IBAN, без IBAN в ключе.
    * Только EUR: курса в Jinius нет, ``amount_eur`` не выдумываем.
    """
    as_of = as_of or datetime.now(timezone.utc)
    ps = sorted(payments, key=lambda p: (p.seen_at or as_of, p.payment_reference))
    out = UploadExport(payees=[], payments=[])
    own = {normalize_iban(x) for x in ctx.own_ibans}

    for p in ps:
        if p.status == JiniusPaymentStatus.PENDING_APPROVAL or p.status not in OUTCOME_BY_STATUS:
            out.skipped_pending += 1
            continue
        if p.currency != "EUR":
            out.skipped_non_eur += 1
            continue
        t = p.created_at or p.paid_on
        if t is None:
            out.skipped_no_time += 1
            continue
        known = p.paid_on if p.paid_on and p.paid_on >= t else max(t, as_of)
        bic = bic_for_iban(p.iban)
        out.payments.append({
            "payment_id": payment_id_for_reference(p.payment_reference),
            "customer_id": ctx.customer_id,
            "debtor_account_id": ctx.account_ids.get(p.from_account_id or "", ctx.debtor_account_id),
            "amount": float(p.amount),
            "currency": p.currency,
            "amount_eur": float(p.amount),
            "creditor_iban": p.iban,
            "creditor_name": p.beneficiary_name or p.supplier_name or "",
            "creditor_bic": bic,
            "remittance_info": p.payment_reference,
            "payment_type": ctx.payment_type.value,
            "vop_result": VopResult.NOT_AVAILABLE.value,
            "vop_overridden": False,
            "channel": ctx.channel.value,
            "device_id": ctx.device_id,
            "session_id": ctx.session_id,
            "requested_at": t,
            "outcome": OUTCOME_BY_STATUS[p.status].value,
            "event_time": t,
            "known_at": known,
        })

    # payees: все IBAN из выгруженных платежей
    by_iban: dict[str, dict[str, Any]] = {}
    for p in ps:
        if p.currency != "EUR" or p.seen_at is None or p.status not in OUTCOME_BY_STATUS:
            continue
        r = by_iban.get(p.iban)
        if r is None:
            r = by_iban[p.iban] = {"first_seen": p.seen_at, "name": None, "first_paid": None,
                                   "count": 0, "total": Decimal("0")}
        r["name"] = p.beneficiary_name or p.supplier_name or r["name"]
        if p.is_paid:
            r["count"] += 1
            r["total"] += p.amount
            t = p.paid_on or p.created_at
            r["first_paid"] = min(filter(None, (r["first_paid"], t)))
    for n, (iban, r) in enumerate(by_iban.items(), start=1):
        bic = bic_for_iban(iban)
        if bic is None:
            out.missing_bic += 1
        country = iban_country(iban)
        out.payees.append({
            "payee_id": f"jinius:{ctx.customer_id}:{n:05d}",
            "customer_id": ctx.customer_id,
            "iban": iban,
            "name": r["name"] or "",
            "bank_bic": bic,
            "bank_country": country,
            "institution_type": (InstitutionType.BANK if bic else InstitutionType.UNKNOWN).value,
            "first_paid_at": r["first_paid"],
            "payments_count": r["count"],
            "total_paid_eur": float(r["total"]),
            "is_own_account": iban in own,
            "created_at": r["first_seen"],
            "name_type": PayeeNameType.COMPANY.value,
            "event_time": r["first_seen"],
            "known_at": max(as_of, r["first_seen"]),
        })
    return out
