"""Watchlist: подтверждённые дропы и внешние IBAN, по которым слой решений ставит HOLD.

Запись — хеш IBAN (``ih_…``) или счёт BoC; для сборных счетов бирж и EMI — связка
«IBAN + reference» (правило срабатывает только на платёж с этим reference в назначении).
Открытый IBAN хешируется при приёме и нигде не хранится.

Модуль работает поверх ``WatchlistStore`` (ti.contracts.storage), который ему передаёт слой
сборки; для записей по ``payment_id`` / ``decision_id`` хеш IBAN получателя берётся из журнала
решений (``DecisionLogStore``) — guard открытый IBAN не хранит.

Импортирует только ti.contracts.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from ti.contracts import hash_iban
from ti.contracts.storage import (
    MAX_PAGE_LIMIT,
    DecisionLogStore,
    NotFound,
    StorageConflict,
    WatchlistEntry,
    WatchlistStore,
)

IBAN_HASH = re.compile(r"^ih_[0-9a-f]{32}$")
_ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")
CASE_MARK = "case_id="


class WatchlistError(ValueError):
    """Запрос не может быть выполнен (нет решения по платежу, неверный хеш …): HTTP 400/404."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class WatchlistAdd(BaseModel):
    """Тело POST /v1/serving/watchlist: ровно один из субъектов и необязательные поля."""

    model_config = ConfigDict(extra="forbid")

    account_id: str | None = Field(default=None, max_length=128)
    iban: str | None = Field(default=None, max_length=64, repr=False)
    """Открытый IBAN: хешируется при приёме, не хранится и не пишется в журнал."""
    iban_hash: str | None = None
    payment_id: str | None = Field(default=None, max_length=128)
    """Получатель решения по этому платежу (хеш IBAN — из журнала решений)."""
    decision_id: str | None = Field(default=None, max_length=128)
    reference: str | None = Field(default=None, max_length=140)
    source: str = Field(default="api", max_length=64)
    reason: str | None = Field(default=None, max_length=500)
    case_id: str | None = Field(default=None, max_length=128)
    added_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _one_subject(self) -> "WatchlistAdd":
        given = [k for k in ("account_id", "iban", "iban_hash", "payment_id", "decision_id") if getattr(self, k)]
        if len(given) != 1:
            raise ValueError("exactly one of account_id, iban, iban_hash, payment_id, decision_id is required")
        if self.iban_hash is not None and not IBAN_HASH.match(self.iban_hash):
            raise ValueError("iban_hash: expected format ih_ + 32 hex")
        for k in ("account_id", "payment_id", "decision_id", "case_id"):
            v = getattr(self, k)
            if v is not None and not _ID_RE.match(v):
                raise ValueError(f"{k}: invalid characters")
        if self.reference is not None:
            self.reference = normalize_reference(self.reference) or None
        return self


def normalize_reference(ref: str | None) -> str:
    """Reference для сравнения: без пробелов по краям и лишних внутри, в верхнем регистре."""
    return " ".join((ref or "").split()).upper()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def resolve_subject(
    body: WatchlistAdd, *, iban_hash_key: bytes, journal: DecisionLogStore | None
) -> tuple[Literal["IBAN_HASH", "ACCOUNT"], str]:
    """(subject_type, subject_id) записи. payment_id / decision_id → хеш IBAN получателя из журнала."""
    if body.account_id:
        return "ACCOUNT", body.account_id
    if body.iban_hash:
        return "IBAN_HASH", body.iban_hash
    if body.iban:
        if len("".join(body.iban.split())) < 8:
            raise WatchlistError("iban: too short")
        return "IBAN_HASH", hash_iban(body.iban, iban_hash_key)
    if journal is None:
        raise WatchlistError("decision journal unavailable", status=503)
    rec = journal.by_payment(body.payment_id) if body.payment_id else journal.get(body.decision_id or "")
    if rec is None:
        what = f"payment {body.payment_id}" if body.payment_id else f"decision_id {body.decision_id}"
        raise WatchlistError(f"no decision for {what} in the journal", status=404)
    req = rec.request
    ih = req.creditor_iban_hash or (hash_iban(req.creditor_iban, iban_hash_key) if req.creditor_iban else None)
    if not ih:
        raise WatchlistError("journal record has no recipient IBAN hash", status=404)
    return "IBAN_HASH", ih


def _entry_id(subject_type: str, subject_id: str, reference: str | None, n: int) -> str:
    raw = f"{subject_type}|{subject_id}|{reference or ''}|{n}".encode()
    return "wl_" + hashlib.sha256(raw).hexdigest()[:20]


def _note(reason: str | None, case_id: str | None) -> str | None:
    parts = [p for p in (reason, f"{CASE_MARK}{case_id}" if case_id else None) if p]
    return "; ".join(parts) or None


def case_id_of(entry: WatchlistEntry) -> str | None:
    """case_id, сохранённый в note (у WatchlistEntry нет отдельного поля)."""
    for part in (entry.note or "").split("; "):
        if part.startswith(CASE_MARK):
            return part[len(CASE_MARK):]
    return None


@dataclass(frozen=True)
class AddResult:
    entry: WatchlistEntry
    created: bool
    """False — такая действующая запись уже была (повтор идемпотентен)."""


def add(
    store: WatchlistStore,
    body: WatchlistAdd,
    *,
    iban_hash_key: bytes,
    journal: DecisionLogStore | None = None,
    actor: str = "api",
    now: datetime | None = None,
) -> AddResult:
    """Внести запись. Та же (субъект, reference), уже действующая, → прежняя запись, created=False.
    Снятую запись можно внести снова: это новая запись с новым entry_id. ``entry_id`` выводится из
    исходного значения, поэтому повтор после удаления субъекта находит его обезличенную запись
    (она действует: :class:`WatchlistIndex` ищет и по псевдониму)."""
    subject_type, subject_id = resolve_subject(body, iban_hash_key=iban_hash_key, journal=journal)
    ref = body.reference
    for n in range(1, 1000):
        eid = _entry_id(subject_type, subject_id, ref, n)
        try:
            old = store.get(eid)
        except NotFound:
            old = None
        if old is not None:
            if old.removed_at is None:
                return AddResult(old, created=False)
            continue  # снята — следующий номер
        entry = WatchlistEntry(
            entry_id=eid, subject_type=subject_type, subject_id=subject_id, reference=ref,
            source=body.source, note=_note(body.reason, body.case_id),
            created_at=body.added_at or now or _now(), created_by=actor,
        )
        try:
            store.add(entry)
        except StorageConflict:  # гонка: ту же запись внёс параллельный запрос
            got = store.get(eid)
            if got.removed_at is None:
                return AddResult(got, created=False)
            continue
        return AddResult(entry, created=True)
    raise WatchlistError("too many repeated entries for one subject", status=409)


def remove(store: WatchlistStore, entry_id: str, *, actor: str, now: datetime | None = None) -> WatchlistEntry:
    """Снять запись; нет — NotFound; уже снята — без изменений."""
    return store.remove(entry_id, at=now or _now(), by=actor)


def iter_entries(store: WatchlistStore, *, include_removed: bool = False) -> Iterable[WatchlistEntry]:
    cursor: str | None = None
    while True:
        page = store.list(include_removed=include_removed, cursor=cursor, limit=MAX_PAGE_LIMIT)
        yield from page.items
        if page.next_cursor is None:
            return
        cursor = page.next_cursor


Alias = Callable[[str], str]
"""Псевдоним идентификатора (тот же, которым удаление субъекта заменяет его в записях watchlist)."""


class WatchlistIndex:
    """Действующие записи для проверки платежа: по счёту BoC и по хешу IBAN (с reference или без).

    ``alias`` — псевдоним идентификатора: после удаления субъекта (``ti.audit``) его записи watchlist
    остаются, а ``subject_id`` в них заменён псевдонимом. Платёж проверяется и по самому значению,
    и по его псевдониму, поэтому такие записи продолжают срабатывать."""

    def __init__(self, entries: Iterable[WatchlistEntry], *, alias: Alias | None = None) -> None:
        self.alias = alias
        self.accounts: dict[str, WatchlistEntry] = {}
        self.ibans: dict[str, WatchlistEntry] = {}
        self.iban_refs: dict[str, list[WatchlistEntry]] = {}
        for e in entries:
            if e.removed_at is not None:
                continue
            if e.subject_type == "ACCOUNT":
                self.accounts.setdefault(e.subject_id, e)
            elif e.reference:
                self.iban_refs.setdefault(e.subject_id, []).append(e)
            else:
                self.ibans.setdefault(e.subject_id, e)

    def __len__(self) -> int:
        return len(self.accounts) + len(self.ibans) + sum(len(v) for v in self.iban_refs.values())

    def match(
        self, *, iban_hash: str | None, account_id: str | None, remittance_info: str | None = None
    ) -> WatchlistEntry | None:
        """Запись, под которую попадает платёж; None — нет. Запись «IBAN + reference» срабатывает,
        только если reference есть в назначении платежа (без учёта регистра и лишних пробелов).
        Каждое значение ищется как есть, затем по псевдониму (``alias``)."""
        hit = self._match(iban_hash, account_id, remittance_info)
        if hit is None and self.alias is not None and (iban_hash or account_id):
            hit = self._match(self.alias(iban_hash) if iban_hash else None,
                              self.alias(account_id) if account_id else None, remittance_info)
        return hit

    def _match(self, iban_hash: str | None, account_id: str | None, remittance_info: str | None) -> WatchlistEntry | None:
        if account_id and account_id in self.accounts:
            return self.accounts[account_id]
        if not iban_hash:
            return None
        if iban_hash in self.ibans:
            return self.ibans[iban_hash]
        text = normalize_reference(remittance_info)
        for e in self.iban_refs.get(iban_hash, ()):
            if e.reference and normalize_reference(e.reference) in text:
                return e
        return None


class WatchlistCache:
    """Индекс в памяти процесса: перечитывается после записи через этот процесс (``invalidate``)
    и не реже чем раз в ``ttl_s`` секунд (запись другим процессом в то же хранилище)."""

    def __init__(self, store: WatchlistStore, *, ttl_s: float = 15.0, alias: Alias | None = None) -> None:
        self.store = store
        self.ttl_s = ttl_s
        self.alias = alias
        self._lock = threading.Lock()
        self._index: WatchlistIndex | None = None
        self._loaded = 0.0

    def invalidate(self) -> None:
        with self._lock:
            self._index = None

    def index(self) -> WatchlistIndex:
        with self._lock:
            if self._index is None or time.monotonic() - self._loaded > self.ttl_s:
                self._index = WatchlistIndex(iter_entries(self.store), alias=self.alias)
                self._loaded = time.monotonic()
            return self._index


__all__ = [
    "AddResult",
    "Alias",
    "WatchlistAdd",
    "WatchlistCache",
    "WatchlistError",
    "WatchlistIndex",
    "add",
    "case_id_of",
    "iter_entries",
    "normalize_reference",
    "remove",
    "resolve_subject",
]
