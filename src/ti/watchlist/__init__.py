"""Watchlist: confirmed mules and external IBANs for which the decision layer sets HOLD.

An entry is an IBAN hash (``ih_…``) or a BoC account; for pooled accounts of exchanges and EMIs,
an "IBAN + reference" pair (the rule fires only on a payment with that reference in its
description). A plain IBAN is hashed on intake and never stored.

The module works on top of ``WatchlistStore`` (ti.contracts.storage), passed in by the assembly
layer; for entries by ``payment_id`` / ``decision_id`` the payee's IBAN hash is taken from the
decision journal (``DecisionLogStore``) — guard does not store plain IBANs.

Imports only ti.contracts.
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
    """The request cannot be fulfilled (no decision for the payment, invalid hash …): HTTP 400/404."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class WatchlistAdd(BaseModel):
    """Body of POST /v1/serving/watchlist: exactly one of the subjects plus optional fields."""

    model_config = ConfigDict(extra="forbid")

    account_id: str | None = Field(default=None, max_length=128)
    iban: str | None = Field(default=None, max_length=64, repr=False)
    """Plain IBAN: hashed on intake, never stored or written to the log."""
    iban_hash: str | None = None
    payment_id: str | None = Field(default=None, max_length=128)
    """The payee of the decision for this payment (IBAN hash taken from the decision journal)."""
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
    """Reference for comparison: trimmed, inner whitespace collapsed, upper case."""
    return " ".join((ref or "").split()).upper()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def resolve_subject(
    body: WatchlistAdd, *, iban_hash_key: bytes, journal: DecisionLogStore | None
) -> tuple[Literal["IBAN_HASH", "ACCOUNT"], str]:
    """(subject_type, subject_id) of the entry. payment_id / decision_id → payee IBAN hash from the journal."""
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
    """case_id stored in note (WatchlistEntry has no separate field)."""
    for part in (entry.note or "").split("; "):
        if part.startswith(CASE_MARK):
            return part[len(CASE_MARK):]
    return None


@dataclass(frozen=True)
class AddResult:
    entry: WatchlistEntry
    created: bool
    """False: such an active entry already existed (a repeat is idempotent)."""


def add(
    store: WatchlistStore,
    body: WatchlistAdd,
    *,
    iban_hash_key: bytes,
    journal: DecisionLogStore | None = None,
    actor: str = "api",
    now: datetime | None = None,
) -> AddResult:
    """Add an entry. The same (subject, reference), already active, → the existing entry,
    created=False. A removed entry can be added again: it is a new entry with a new entry_id.
    ``entry_id`` is derived from the original value, so a repeat after the subject's deletion finds
    its anonymised entry (it is active: :class:`WatchlistIndex` also searches by alias)."""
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
            continue  # removed — next number
        entry = WatchlistEntry(
            entry_id=eid, subject_type=subject_type, subject_id=subject_id, reference=ref,
            source=body.source, note=_note(body.reason, body.case_id),
            created_at=body.added_at or now or _now(), created_by=actor,
        )
        try:
            store.add(entry)
        except StorageConflict:  # race: a concurrent request added the same entry
            got = store.get(eid)
            if got.removed_at is None:
                return AddResult(got, created=False)
            continue
        return AddResult(entry, created=True)
    raise WatchlistError("too many repeated entries for one subject", status=409)


def remove(store: WatchlistStore, entry_id: str, *, actor: str, now: datetime | None = None) -> WatchlistEntry:
    """Remove an entry; missing → NotFound; already removed → no change."""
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
"""Identifier alias (the same one subject deletion substitutes for it in watchlist entries)."""


class WatchlistIndex:
    """Active entries for checking a payment: by BoC account and by IBAN hash (with or without reference).

    ``alias`` is the identifier alias: after a subject is deleted (``ti.audit``) its watchlist
    entries remain, with ``subject_id`` replaced by the alias. A payment is checked both by the value
    itself and by its alias, so such entries keep firing."""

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
        """The entry the payment matches; None if none. An "IBAN + reference" entry fires only if
        the reference is in the payment description (ignoring case and extra whitespace).
        Each value is looked up as is, then by alias (``alias``)."""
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
    """In-process index: reloaded after a write through this process (``invalidate``)
    and at least every ``ttl_s`` seconds (writes by another process to the same store)."""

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
