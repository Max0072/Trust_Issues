"""Файл ремиттанса Jinius (JSON): шапка ``groupHeader`` и строки платежей поставщикам.

Формат строки — docs/jinius.md, «Ремиттанс». Модели терпимы к лишним полям: всё, чего мы
не знаем, сохраняется и уходит в Jinius как было (``extra="allow"``).
"""

from __future__ import annotations

import copy
import json
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

# Ключ списка строк в файле. Пример Jinius называет только шапку и формат строки, поэтому
# при чтении принимаем несколько вариантов и при записи сохраняем исходный ключ.
LINE_KEYS: tuple[str, ...] = ("payments", "remittances", "paymentInformation", "lines", "items")
DEFAULT_LINE_KEY = "payments"


class _Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="allow")


class DebtorDetails(_Camel):
    account_number: str | None = None


class CreditorDetails(_Camel):
    iban: str
    creditor_name: str


class PaymentDetails(_Camel):
    debtor_details: DebtorDetails = Field(default_factory=DebtorDetails)
    creditor_details: CreditorDetails
    amount: Decimal
    currency: str = "EUR"
    payment_reference: str


class Supplier(_Camel):
    tax_identification_number: str | None = None
    vat_number: str | None = None
    company_registration_number: str | None = None
    company_name: str | None = None
    email: str | None = None


class Invoice(_Camel):
    buyer_reference_number: str | None = None
    supplier_invoice_number: str | None = None
    amount: Decimal | None = None
    currency: str | None = None
    discount: Decimal | None = None
    issue_date: date | None = None


class RemittanceLine(_Camel):
    payment_details: PaymentDetails
    supplier: Supplier = Field(default_factory=Supplier)
    invoices: list[Invoice] = Field(default_factory=list)

    @property
    def iban(self) -> str:
        return normalize_iban(self.payment_details.creditor_details.iban)

    @property
    def reference(self) -> str:
        return self.payment_details.payment_reference


class GroupHeader(_Camel):
    remittance_advice_id: str
    creation_date_time: datetime | None = None
    execution_date: date | None = None
    number_of_payments: int | None = None
    total_amount: Decimal | None = None


class RemittanceFile(BaseModel):
    """Файл целиком. ``raw`` — исходный JSON: из него собирается файл без остановленных строк."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    header: GroupHeader
    lines: list[RemittanceLine]
    line_key: str = DEFAULT_LINE_KEY
    raw: dict[str, Any]

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.raw, ensure_ascii=False, default=str).encode("utf-8")


def parse_remittance(data: dict[str, Any] | str | bytes) -> RemittanceFile:
    """Разобрать JSON-файл ремиттанса. XML (pain.001) не поддерживается."""
    if isinstance(data, (bytes, str)):
        data = json.loads(data)
    if not isinstance(data, dict):
        raise ValueError("файл ремиттанса: ожидался JSON-объект")
    key = next((k for k in LINE_KEYS if isinstance(data.get(k), list)), None)
    if key is None:
        raise ValueError(f"файл ремиттанса: нет списка строк (ожидался один из ключей {list(LINE_KEYS)})")
    header = GroupHeader.model_validate(data.get("groupHeader") or {})
    lines = [RemittanceLine.model_validate(x) for x in data[key]]
    return RemittanceFile(header=header, lines=lines, line_key=key, raw=copy.deepcopy(data))


def build_remittance(
    header: GroupHeader | dict[str, Any], lines: Iterable[RemittanceLine | dict[str, Any]],
    *, line_key: str = DEFAULT_LINE_KEY,
) -> RemittanceFile:
    """Собрать файл из строк; ``numberOfPayments`` и ``totalAmount`` пересчитываются."""
    ls = [x if isinstance(x, RemittanceLine) else RemittanceLine.model_validate(x) for x in lines]
    h = header if isinstance(header, GroupHeader) else GroupHeader.model_validate(header)
    h = h.model_copy(update={
        "number_of_payments": len(ls),
        "total_amount": sum((x.payment_details.amount for x in ls), Decimal("0")),
    })
    raw = {
        "groupHeader": h.model_dump(mode="json", by_alias=True, exclude_none=True),
        line_key: [x.model_dump(mode="json", by_alias=True, exclude_none=True) for x in ls],
    }
    return RemittanceFile(header=h, lines=ls, line_key=line_key, raw=raw)


def keep_lines(file: RemittanceFile, keep: Iterable[int]) -> RemittanceFile:
    """Тот же файл только со строками ``keep`` (индексы с 0); шапка пересчитана, прочие поля как были."""
    idx = sorted(set(keep))
    raw = copy.deepcopy(file.raw)
    raw[file.line_key] = [raw[file.line_key][i] for i in idx]
    lines = [file.lines[i] for i in idx]
    total = sum((x.payment_details.amount for x in lines), Decimal("0"))
    gh = dict(raw.get("groupHeader") or {})
    gh["numberOfPayments"] = len(lines)
    gh["totalAmount"] = float(total)
    raw["groupHeader"] = gh
    header = file.header.model_copy(update={"number_of_payments": len(lines), "total_amount": total})
    return RemittanceFile(header=header, lines=lines, line_key=file.line_key, raw=raw)


# ---------------------------------------------------------------------------
# IBAN и имена
# ---------------------------------------------------------------------------


def normalize_iban(iban: str) -> str:
    return "".join(iban.split()).upper()


def iban_is_valid(iban: str) -> bool:
    """Контрольная сумма ISO 13616 (mod 97)."""
    s = normalize_iban(iban)
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    digits = "".join(str(int(c, 36)) for c in s[4:] + s[:4])
    return int(digits) % 97 == 1


_LEGAL_SUFFIXES = {
    "ltd", "limited", "llc", "plc", "inc", "co", "company", "corp", "sa", "ag", "gmbh", "bv", "srl",
    "λτδ", "εταιρεια",
}


def name_tokens(name: str | None) -> frozenset[str]:
    """Имя компании без регистра, пунктуации и правовой формы: множество слов."""
    if not name:
        return frozenset()
    words = re.findall(r"\w+", name.lower())
    return frozenset(w for w in words if w not in _LEGAL_SUFFIXES)


def names_match(a: str | None, b: str | None) -> bool | None:
    """Совпадают ли имена (одно множество слов содержит другое). None — одного имени нет."""
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return None
    return ta <= tb or tb <= ta


def normalize_id(value: str | None) -> str | None:
    if value is None:
        return None
    s = re.sub(r"[^A-Za-z0-9]", "", value).upper()
    return s or None
