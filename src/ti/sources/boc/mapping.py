"""Счета и выписки песочницы BoC → полный набор файлов загрузки (upload-форма).

Данные — ``accounts`` и ``transactions``. Чтобы загрузка проходила commit (все сущности, кроме
decisions, обязательны), рядом пишутся: ``customers`` — по строке на клиента (по умолчанию один
клиент на подписку, профиль — :class:`CustomerProfile`, задаётся вызывающим), и пустые
``devices``, ``sessions``, ``payees``, ``payments``, ``labels``.

Выводится из источника: ``customer_id`` счёта (сопоставление или клиент подписки), ``opened_at``
(дата первой проводки счёта, без проводок — дата выгрузки), ``balance_after`` (обратным счётом от
текущего остатка). Контрагента, его IBAN и типа платежа в песочнице нет, у карточных счетов (CARD)
нет IBAN — они остаются пустыми, значения не выдумываются. Контракт (схема датасета 1.3) допускает
эти пропуски: пустой контрагент ни с кем не связывается, пустой тип платежа — неизвестный.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import pyarrow as pa
import pyarrow.parquet as pq

from ti.contracts import enums as E
from ti.contracts.entities import ENTITY_SPECS, arrow_type, normalize_iban
from ti.sources.boc.client import BocClient

# Тип счёта песочницы → AccountType. Неизвестный тип → null (commit отклонит: account_type обязателен).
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
    "CARD": E.AccountType.CARD,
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
    default_customer_id: str | None = None,
    opened: Mapping[str, date] | None = None,
) -> list[dict[str, Any]]:
    """Строки ``accounts`` (upload). ``known_at`` — момент выгрузки. ``opened_at`` в песочнице нет:
    берётся из ``opened`` (дата первой проводки), иначе дата выгрузки; ``event_time`` = ``opened_at``.
    ``customer_id`` — из ``customer_ids``, иначе ``default_customer_id``."""
    known = _utc(fetched_at)
    ids = customer_ids or {}
    first = opened or {}
    out: list[dict[str, Any]] = []
    for a in accounts:
        account_id = _str(a.get("accountId"))
        if not account_id:
            continue
        currency = _str(a.get("currency"))
        opened_at = min(first.get(account_id, known.date()), known.date())
        out.append(
            {
                "account_id": account_id,
                "customer_id": ids.get(account_id, default_customer_id),
                "iban": _iban(a),
                "account_type": account_type(a.get("accountType")),
                "currency": currency.upper() if currency else None,
                "balance": _balance(a),
                "opened_at": opened_at,
                "event_time": datetime(opened_at.year, opened_at.month, opened_at.day, tzinfo=timezone.utc),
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


def fill_balance_after(rows: list[dict[str, Any]], balance: float | None) -> None:
    """``balance_after`` обратным счётом: у последней проводки — текущий остаток счёта, у каждой
    предыдущей — остаток после следующей минус её движение. Порядок — (booking_datetime,
    transaction_id), как у признаков. Нет остатка или суммы/направления — дальше назад пусто."""
    order = sorted(rows, key=lambda r: (r["booking_datetime"] is None, r["booking_datetime"] or datetime.min,
                                        r["transaction_id"]))
    after = balance
    for r in reversed(order):
        r["balance_after"] = after
        if after is None or r["amount"] is None or r["direction"] is None:
            after = None
            continue
        after = after - r["amount"] if r["direction"] == E.Direction.CREDIT.value else after + r["amount"]


@dataclass(frozen=True)
class CustomerProfile:
    """Профиль клиента для ``customers``: в песочнице профиля нет. Значения по умолчанию —
    нейтральные (розничный клиент, обычный режим защиты); задайте свои через тело запроса."""

    customer_type: str = E.CustomerType.RETAIL.value
    age: int = 40
    residency_country: str = "CY"
    kyc_risk_rating: str = E.KycRiskRating.LOW.value
    employment_status: str = E.EmploymentStatus.EMPLOYED.value
    income_band_monthly_eur: str = E.IncomeBand.B_2500_5000.value
    primary_channel: str = E.Channel.WEB.value
    protection_mode: str = E.ProtectionMode.STANDARD.value
    display_name: str | None = None
    """Пусто — ``customer_id``."""


def subscription_customer_id(subscription_id: str) -> str:
    """Клиент подписки по умолчанию: ``boc_<12 hex>`` (хеш id подписки; сам id в данные не идёт)."""
    return "boc_" + hashlib.sha256(subscription_id.encode()).hexdigest()[:12]


def customer_rows(accounts: list[dict[str, Any]], profile: CustomerProfile, *,
                  fetched_at: datetime) -> list[dict[str, Any]]:
    """По строке на каждый ``customer_id`` счетов; ``customer_since`` — самый ранний ``opened_at``."""
    known = _utc(fetched_at)
    since: dict[str, date] = {}
    for a in accounts:
        cid = a["customer_id"]
        if cid is None:
            continue
        since[cid] = min(since.get(cid, a["opened_at"]), a["opened_at"])
    return [
        {
            "customer_id": cid,
            "customer_type": profile.customer_type,
            "age": profile.age,
            "customer_since": d,
            "residency_country": profile.residency_country,
            "kyc_risk_rating": profile.kyc_risk_rating,
            "employment_status": profile.employment_status,
            "income_band_monthly_eur": profile.income_band_monthly_eur,
            "primary_channel": profile.primary_channel,
            "protection_mode": profile.protection_mode,
            "display_name": profile.display_name or cid,
            "event_time": datetime(d.year, d.month, d.day, tzinfo=timezone.utc),
            "known_at": known,
        }
        for cid, d in sorted(since.items())
    ]


def _table(entity: str, rows: list[dict[str, Any]], columns: list[str]) -> pa.Table:
    """Таблица в типах контракта; все поля допускают null (пропуски видит проверка commit)."""
    spec = ENTITY_SPECS[entity]
    schema = pa.schema([pa.field(c, arrow_type(spec.column(c).type), nullable=True) for c in columns])
    return pa.Table.from_pylist([{c: r.get(c) for c in columns} for r in rows], schema=schema)


CUSTOMER_COLUMNS = [
    "customer_id", "customer_type", "age", "customer_since", "residency_country", "kyc_risk_rating",
    "employment_status", "income_band_monthly_eur", "primary_channel", "protection_mode", "display_name",
    "event_time", "known_at",
]
EMPTY_ENTITIES = ("devices", "sessions", "payees", "payments", "labels")
"""Сущности, которых в песочнице нет: пишутся пустыми (обязательные колонки контракта, 0 строк)."""


def empty_table(entity: str) -> pa.Table:
    spec = ENTITY_SPECS[entity]
    return _table(entity, [], [c.name for c in spec.columns if c.required])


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
    customers: pa.Table | None = None
    empty: dict[str, pa.Table] = field(default_factory=dict)

    def all(self) -> dict[str, pa.Table]:
        """Все таблицы загрузки (сущность → таблица)."""
        out = {"accounts": self.accounts, "transactions": self.transactions}
        if self.customers is not None:
            out["customers"] = self.customers
        return {**out, **self.empty}


def to_upload(
    accounts: Iterable[Mapping[str, Any]],
    statements: Mapping[str, Mapping[str, Any]],
    *,
    fetched_at: datetime,
    customer_ids: Mapping[str, str] | None = None,
    default_customer_id: str | None = None,
    profile: CustomerProfile | None = None,
) -> UploadTables:
    """Счета (детали с ``balances``) и выписки по ``account_id`` → таблицы загрузки (все сущности).
    Без ``default_customer_id`` счёт без сопоставления остаётся без клиента (commit это отклонит)."""
    accounts = list(accounts)
    txs: list[dict[str, Any]] = []
    opened: dict[str, date] = {}
    balances = {_str(a.get("accountId")): _balance(a) for a in accounts}
    for account_id, st in statements.items():
        rows = transaction_rows(account_id, st, fetched_at=fetched_at)
        fill_balance_after(rows, balances.get(account_id))
        dates = [r["booking_datetime"].date() for r in rows if r["booking_datetime"] is not None]
        if dates:
            opened[account_id] = min(dates)
        txs.extend(rows)
    acc = account_rows(accounts, fetched_at=fetched_at, customer_ids=customer_ids,
                       default_customer_id=default_customer_id, opened=opened)
    cust = customer_rows(acc, profile or CustomerProfile(), fetched_at=fetched_at)
    return UploadTables(
        accounts=_table("accounts", acc, ACCOUNT_COLUMNS),
        transactions=_table("transactions", txs, TRANSACTION_COLUMNS),
        customers=_table("customers", cust, CUSTOMER_COLUMNS),
        empty={e: empty_table(e) for e in EMPTY_ENTITIES},
    )


def write_upload(tables: UploadTables, directory: Path) -> dict[str, Path]:
    """Записать ``<entity>.parquet`` всех таблиц загрузки в каталог."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for entity, table in tables.all().items():
        paths[entity] = directory / f"{entity}.parquet"
        pq.write_table(table, paths[entity])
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
    default_customer_id: str | None = None,
    profile: CustomerProfile | None = None,
) -> UploadTables:
    """Счета подписки, детали с балансом и выписки → таблицы загрузки. Клиент по умолчанию —
    ``default_customer_id``, иначе :func:`subscription_customer_id`."""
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
    return to_upload(details, statements, fetched_at=now, customer_ids=customer_ids,
                     default_customer_id=default_customer_id or subscription_customer_id(subscription_id),
                     profile=profile)
