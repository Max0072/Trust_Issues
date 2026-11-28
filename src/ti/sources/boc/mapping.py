"""Счета и выписки песочницы BoC → файлы загрузки (upload-форма) ``accounts`` и ``transactions``.

Чего в песочнице нет, остаётся пустым (null): ``customer_id`` (если не передан
сопоставлением), ``opened_at``, контрагент и его IBAN, тип платежа, ``balance_after``.
Обязательные по контракту колонки при этом пустые — ``datasets commit`` это покажет в
отчёте проверки; значения не выдумываются.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

from ti.contracts import enums as E
from ti.contracts.entities import ENTITY_SPECS, arrow_type, normalize_iban
from ti.sources.boc.client import BocClient

# Тип счёта песочницы → AccountType. CARD в перечислении нет → null.
_ACCOUNT_TYPES: dict[str, E.AccountType] = {
    "CURRENT": E.AccountType.CURRENT,
    "SAVINGS": E.AccountType.SAVINGS,
    "LOAN": E.AccountType.LOAN,
    "FIXED DEPOSIT": E.AccountType.DEPOSIT,
    "FIXED_DEPOSIT": E.AccountType.DEPOSIT,
    "DEPOSIT": E.AccountType.DEPOSIT,
    "NOTICE": E.AccountType.DEPOSIT,
    "30D NOTICE": E.AccountType.DEPOSIT,
    "BUSINESS": E.AccountType.BUSINESS,
}


def account_type(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    key = " ".join(raw.upper().replace("-", " ").split())
    hit = _ACCOUNT_TYPES.get(key)
    if hit is None and "NOTICE" in key:
        hit = E.AccountType.DEPOSIT
    return hit.value if hit else None


def parse_boc_date(raw: Any) -> date | None:
    """``DD/MM/YYYY`` (так песочница отдаёт даты); также ISO ``YYYY-MM-DD``."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    return None


def _num(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _str(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def _balance(account: Mapping[str, Any]) -> float | None:
    """Остаток: ``CURRENT``, иначе ``AVAILABLE`` из ``balances``."""
    balances = account.get("balances")
    if not isinstance(balances, list):
        return None
    by_type: dict[str, float] = {}
    for b in balances:
        if not isinstance(b, dict):
            continue
        amount = _num(b.get("amount"))
        kind = str(b.get("balanceType") or "").upper()
        if amount is not None and kind and kind not in by_type:
            by_type[kind] = amount
    return by_type.get("CURRENT", by_type.get("AVAILABLE"))


def _iban(account: Mapping[str, Any]) -> str | None:
    raw = account.get("IBAN", account.get("iban"))
    s = _str(raw)
    return normalize_iban(s) if s else None


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def account_rows(
    accounts: Iterable[Mapping[str, Any]],
    *,
    fetched_at: datetime,
    customer_ids: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Строки ``accounts`` (upload). ``known_at`` — момент выгрузки; ``event_time`` по
    контракту = ``opened_at``, которого в песочнице нет → null."""
    known = _utc(fetched_at)
    ids = customer_ids or {}
    out: list[dict[str, Any]] = []
    for a in accounts:
        account_id = _str(a.get("accountId"))
        if not account_id:
            continue
        currency = _str(a.get("currency"))
        out.append(
            {
                "account_id": account_id,
                "customer_id": ids.get(account_id),
                "iban": _iban(a),
                "account_type": account_type(a.get("accountType")),
                "currency": currency.upper() if currency else None,
                "balance": _balance(a),
                "opened_at": None,
                "event_time": None,
                "known_at": known,
            }
        )
    return out


def _transactions_of(statement: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    for key in ("transaction", "transactions"):
        txs = statement.get(key)
        if isinstance(txs, list):
            return [t for t in txs if isinstance(t, dict)]
    return []


def transaction_rows(
    account_id: str, statement: Mapping[str, Any], *, fetched_at: datetime
) -> list[dict[str, Any]]:
    """Строки ``transactions`` (upload) из выписки одного счёта.

    ``transaction_id`` = ``boc:<account_id>:<id>``: один платёж виден в выписках обеих
    сторон, а ключ сущности — только ``transaction_id``. ``booking_datetime`` —
    ``postingDate`` (только дата) в полночь UTC. ``amount_eur`` — только для EUR.
    """
    known = _utc(fetched_at)
    out: list[dict[str, Any]] = []
    for t in _transactions_of(statement):
        raw_id = _str(t.get("id"))
        booked = parse_boc_date(t.get("postingDate"))
        if not raw_id:
            continue
        booking = datetime(booked.year, booked.month, booked.day, tzinfo=timezone.utc) if booked else None
        amt = t.get("transactionAmount") if isinstance(t.get("transactionAmount"), dict) else {}
        amount = _num(amt.get("amount"))
        currency = _str(amt.get("currency"))
        currency = currency.upper() if currency else None
        direction = _str(t.get("dcInd"))
        direction = direction.upper() if direction else None
        if direction not in {d.value for d in E.Direction}:
            direction = None
        out.append(
            {
                "transaction_id": f"boc:{account_id}:{raw_id}",
                "account_id": account_id,
                "booking_datetime": booking,
                "direction": direction,
                "amount": abs(amount) if amount is not None else None,
                "currency": currency,
                "amount_eur": abs(amount) if amount is not None and currency == "EUR" else None,
                "counterparty_iban": None,
                "counterparty_name": None,
                "payment_type": None,
                "remittance_info": _str(t.get("description")),
                "balance_after": None,
                "event_time": booking,
                "known_at": max(known, booking) if booking else known,
            }
        )
    return out


def _table(entity: str, rows: list[dict[str, Any]], columns: list[str]) -> pa.Table:
    """Таблица в типах контракта; все поля допускают null (пропуски видит проверка commit)."""
    spec = ENTITY_SPECS[entity]
    schema = pa.schema([pa.field(c, arrow_type(spec.column(c).type), nullable=True) for c in columns])
    return pa.Table.from_pylist([{c: r.get(c) for c in columns} for r in rows], schema=schema)


ACCOUNT_COLUMNS = [
    "account_id", "customer_id", "iban", "account_type", "currency", "balance", "opened_at",
    "event_time", "known_at",
]
TRANSACTION_COLUMNS = [
    "transaction_id", "account_id", "booking_datetime", "direction", "amount", "currency",
    "amount_eur", "counterparty_iban", "counterparty_name", "payment_type", "remittance_info",
    "balance_after", "event_time", "known_at",
]


@dataclass(frozen=True)
class UploadTables:
    accounts: pa.Table
    transactions: pa.Table


def to_upload(
    accounts: Iterable[Mapping[str, Any]],
    statements: Mapping[str, Mapping[str, Any]],
    *,
    fetched_at: datetime,
    customer_ids: Mapping[str, str] | None = None,
) -> UploadTables:
    """Счета (детали с ``balances``) и выписки по ``account_id`` → таблицы загрузки."""
    acc = account_rows(accounts, fetched_at=fetched_at, customer_ids=customer_ids)
    txs: list[dict[str, Any]] = []
    for account_id, st in statements.items():
        txs.extend(transaction_rows(account_id, st, fetched_at=fetched_at))
    return UploadTables(
        accounts=_table("accounts", acc, ACCOUNT_COLUMNS),
        transactions=_table("transactions", txs, TRANSACTION_COLUMNS),
    )


def write_upload(tables: UploadTables, directory: Path) -> dict[str, Path]:
    """Записать ``accounts.parquet`` и ``transactions.parquet`` в каталог загрузки."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {"accounts": directory / "accounts.parquet", "transactions": directory / "transactions.parquet"}
    pq.write_table(tables.accounts, paths["accounts"])
    pq.write_table(tables.transactions, paths["transactions"])
    return paths


def fetch_upload(
    client: BocClient,
    subscription_id: str,
    *,
    start: date | None = None,
    end: date | None = None,
    max_count: int | None = 1000,
    customer_ids: Mapping[str, str] | None = None,
    fetched_at: datetime | None = None,
) -> UploadTables:
    """Счета подписки, детали с балансом и выписки → таблицы загрузки."""
    now = fetched_at or datetime.now(timezone.utc)
    details: list[Mapping[str, Any]] = []
    statements: dict[str, Mapping[str, Any]] = {}
    for a in client.list_accounts(subscription_id):
        account_id = _str(a.get("accountId"))
        if not account_id:
            continue
        d = a if isinstance(a.get("balances"), list) else {**a, **client.get_account(subscription_id, account_id)}
        details.append(d)
        statements[account_id] = client.get_statement(
            subscription_id, account_id, start=start, end=end, max_count=max_count
        )
    return to_upload(details, statements, fetched_at=now, customer_ids=customer_ids)
