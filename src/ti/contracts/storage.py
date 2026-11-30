"""Storage interfaces (no implementation): service state, registry, decision configs,
decision log, training runs, watchlist, audit.

Implementations live in the ``ti.storage`` package (``files``: the same file format in TI_DATA_DIR as before;
``postgres``: psycopg 3). A module receives the store it needs as an argument from the assembly layer and
does not know which implementation is behind it. Datasets, feature tables and model packages stay
files in TI_DATA_DIR and are not covered here.

General rules:
- no record → :class:`NotFound` (a FileNotFoundError subclass: HTTP 404);
- writing a key that is already taken, or a violated condition (audit chain) → :class:`StorageConflict`;
- paging: ``limit`` records and ``next_cursor`` (None: no more pages);
  the cursor is opaque, is passed back as is and is valid only within the same implementation.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any, Generic, Literal, Protocol, Sequence, TypeVar, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti.contracts.artifacts import DecisionConfig, DecisionRecord
from ti.contracts.enums import DecisionEventType, DecisionMode, PaymentAction
from ti.contracts.service import RegistryState, TrainingRun

T = TypeVar("T")

DEFAULT_PAGE_LIMIT = 100
MAX_PAGE_LIMIT = 1000


class NotFound(FileNotFoundError):
    """The record does not exist."""


class StorageConflict(Exception):
    """The key is already taken or a write condition is violated (for example, the audit prev_hash does not match the last one)."""


class Page(BaseModel, Generic[T]):
    """A page of results: the records and the cursor of the next page (None: this is the last one)."""

    items: list[T]
    next_cursor: str | None = None


# ---------------------------------------------------------------------------
# Service state
# ---------------------------------------------------------------------------

SERVICE_MODE_KEY = "service_mode"
"""State key: the service mode (:class:`ServiceModeState`)."""


class ServiceModeState(BaseModel):
    """Value of the ``service_mode`` key: SHADOW/LIVE mode, who changed it and when."""

    model_config = ConfigDict(extra="forbid")

    mode: DecisionMode
    changed_at: AwareDatetime
    changed_by: str
    reason: str = ""


@runtime_checkable
class ServiceStateStore(Protocol):
    """Key → JSON value (dict, list, str, number, bool). Survives a restart."""

    def get(self, key: str) -> Any | None:
        """The key's value; missing → None."""
        ...

    def set(self, key: str, value: Any) -> None:
        """Write a value (replaces the previous one)."""
        ...

    def delete(self, key: str) -> bool:
        """Delete a key; False: it did not exist."""
        ...

    def items(self) -> dict[str, Any]:
        """All keys and values."""
        ...


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@runtime_checkable
class RegistryStore(Protocol):
    """The whole registry state (RegistryState). Status logic is handled by the registry module."""

    def load(self) -> RegistryState:
        """The current state; empty → RegistryState()."""
        ...

    def transaction(self) -> AbstractContextManager[RegistryState]:
        """Read → modify → write atomically: ``with store.transaction() as state: ...``.

        The modified ``state`` is saved in full on exit without an exception; on an exception the
        store does not change. Concurrent transactions (threads, processes) run one at a
        time. Re-entering in the same thread is the same transaction (a nested call does not
        save separately)."""
        ...


# ---------------------------------------------------------------------------
# Decision config versions
# ---------------------------------------------------------------------------


@runtime_checkable
class DecisionConfigStore(Protocol):
    """Immutable DecisionConfig versions (``dc-NNNN``)."""

    def next_version(self) -> str:
        """The next free ``dc-NNNN`` (greater than any saved one)."""
        ...

    def add(self, config: DecisionConfig) -> None:
        """Save a new version; version already exists → StorageConflict."""
        ...

    def get(self, version: str) -> DecisionConfig:
        """A version; missing → NotFound. Checks schema_version (ContractMismatch)."""
        ...

    def versions(self) -> list[str]:
        """All versions in ascending order of number."""
        ...


# ---------------------------------------------------------------------------
# Decision log
# ---------------------------------------------------------------------------


class DecisionLogQuery(BaseModel):
    """Decision log query filters. All conditions are combined with AND; None: no condition.

    Record order: by ``created_at`` day (UTC), within a day in order of addition
    (as the ``decisions/<YYYY-MM-DD>.jsonl`` files are laid out); ``descending``: reversed.
    """

    model_config = ConfigDict(extra="forbid")

    since: AwareDatetime | None = None
    """created_at >= since."""
    until: AwareDatetime | None = None
    """created_at < until."""
    event_type: DecisionEventType | None = None
    decision: PaymentAction | None = None
    """Decision.decision (what the service decided)."""
    applied_action: PaymentAction | None = None
    mode: DecisionMode | None = None
    customer_id: str | None = None
    payment_id: str | None = None
    segment: str | None = None
    degraded: bool | None = None
    descending: bool = False


@runtime_checkable
class DecisionLogStore(Protocol):
    """Decision log (append-only). A record is a DecisionRecord; one decision may have
    several records (DECISION, then CHALLENGE_ANSWERED)."""

    def append(self, records: Sequence[DecisionRecord]) -> int:
        """Append records; returns the number written."""
        ...

    def get(self, decision_id: str) -> DecisionRecord | None:
        """The latest record of a decision (including answers to questions); missing → None."""
        ...

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        """The latest record of the first decision for a payment; missing → None."""
        ...

    def query(
        self, query: DecisionLogQuery | None = None, *, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[DecisionRecord]:
        """A page of records matching the filters (order: see DecisionLogQuery). limit ≤ MAX_PAGE_LIMIT."""
        ...


# ---------------------------------------------------------------------------
# Training runs
# ---------------------------------------------------------------------------


@runtime_checkable
class TrainingRunStore(Protocol):
    """TrainingRun by ``run_id`` (``tr_NNNN``); a run is updated as training progresses."""

    def next_id(self) -> str:
        """The next free ``tr_NNNN``."""
        ...

    def save(self, run: TrainingRun) -> None:
        """Write (create or replace) a run."""
        ...

    def create(self, run: TrainingRun) -> None:
        """A new run; ``run_id`` already taken (another process took the same number) → StorageConflict.
        The check and the write are atomic."""
        ...

    def get(self, run_id: str) -> TrainingRun:
        """A run; missing → NotFound."""
        ...

    def list(self) -> list[TrainingRun]:
        """All runs in ascending order of number."""
        ...

    def page(
        self, *, descending: bool = True, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[TrainingRun]:
        """A page of runs by number: ``descending``: newest first. limit ≤ MAX_PAGE_LIMIT."""
        ...


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------

WatchlistSubject = Literal["IBAN_HASH", "ACCOUNT"]


class WatchlistEntry(BaseModel):
    """A watchlist entry: an IBAN hash (``hash_iban``) or a BoC account; for pooled accounts of exchanges
    and EMIs, an "IBAN + reference" pair. No plain IBAN is stored here."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    subject_type: WatchlistSubject
    subject_id: str
    """``ih_…`` for IBAN_HASH, account_id for ACCOUNT."""
    reference: str | None = None
    """Payment reference for a pooled account (otherwise None)."""
    source: str
    """Where the entry came from: operator, mule_alert, external, etc."""
    note: str | None = None
    created_at: AwareDatetime
    created_by: str
    removed_at: AwareDatetime | None = None
    removed_by: str | None = None


@runtime_checkable
class WatchlistStore(Protocol):
    """Watchlist entry store. The logic (who adds entries and when) is handled by the watchlist module."""

    def add(self, entry: WatchlistEntry) -> None:
        """A new entry; entry_id taken → StorageConflict."""
        ...

    def get(self, entry_id: str) -> WatchlistEntry:
        """An entry (including a removed one); missing → NotFound."""
        ...

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        """Remove an entry (removed_at, removed_by); missing → NotFound; already removed: no change."""
        ...

    def list(
        self, *, include_removed: bool = False, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[WatchlistEntry]:
        """Entries in order of addition."""
        ...


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


class AuditEvent(BaseModel):
    """An audit record. Hashes are computed by the audit module; the store only checks that
    ``prev_hash`` equals the ``hash`` of the last record (the chain is not broken)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    at: AwareDatetime
    actor: str
    action: str
    """decision, upload, commit, training_run, approve, promote, rollback, config, mode, watchlist, erase …"""
    subject: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    """No personal data."""
    prev_hash: str | None = None
    hash: str


@runtime_checkable
class AuditStore(Protocol):
    """Audit log: append only."""

    def append(self, event: AuditEvent) -> None:
        """Append; ``event.prev_hash`` ≠ hash of the last record (or not None for an empty
        log) → StorageConflict. The check and the write are atomic."""
        ...

    def last(self) -> AuditEvent | None:
        """The last record; empty → None."""
        ...

    def list(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> Page[AuditEvent]:
        """Records in order of addition; since/until filter by ``at`` (since <= at < until)."""
        ...
