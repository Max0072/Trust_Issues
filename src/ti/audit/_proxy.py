"""Storage wrappers: a change → an audit record. The wrappers receive a storage (a protocol from
``ti.contracts``) and a write function from the assembly layer; they open no storages themselves.

The write function ``emit(action, *, actor, subject, detail, strict)``: ``strict`` — an audit failure
rejects the action (exception), otherwise only the process log.

- registry: ``history`` records added by a transaction are audited inside the same transaction —
  an audit failure cancels the registry change (approval, release, rollback, configuration change);
- watchlist: audit before the write (on failure the write is not made);
- service state: audit before writing watched keys (retrain policy);
- decision journal: audit after the write, a failure does not break the decision.
"""

from __future__ import annotations

import logging
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Protocol, Sequence

from ti.contracts import (
    DEFAULT_PAGE_LIMIT,
    DecisionLogStore,
    DecisionRecord,
    Page,
    RegistryEvent,
    RegistryState,
    RegistryStore,
    ServiceStateStore,
    StorageConflict,
    WatchlistEntry,
    WatchlistStore,
)

from ti.audit._log import CALLER

log = logging.getLogger("ti.audit")


class Emit(Protocol):
    def __call__(self, action: str, *, actor: str | None = None, subject: str | None = None,
                 detail: dict[str, Any] | None = None, strict: bool = True,
                 role: str | None = None) -> Any: ...


class _Delegate:
    """Other attributes come from the wrapped storage."""

    inner: Any

    def __getattr__(self, name: str) -> Any:
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

REGISTRY_ACTIONS = {
    "approve": "approve",
    "promote": "promote",
    "rollback": "rollback",
    "retire": "retire",
    "register": "register",
    "attach_config": "attach_config",
    "set_config": "config",
}
"""RegistryEvent.action → audit event. ``set_config`` to an earlier version — ``config_rollback``."""

_NUM = re.compile(r"(\d+)$")
_FROM = re.compile(r"^from\s+([^\s;]+)")


def _num(version: str | None) -> int | None:
    m = _NUM.search(version or "")
    return int(m.group(1)) if m else None


def registry_audit_action(ev: RegistryEvent) -> str:
    action = REGISTRY_ACTIONS.get(ev.action, ev.action)
    if ev.action == "set_config":
        m = _FROM.match(ev.detail or "")
        new, prev = _num(ev.version), _num(m.group(1)) if m else None
        if new is not None and prev is not None and new < prev:
            return "config_rollback"
    return action


class AuditedRegistryStore(_Delegate):
    def __init__(self, inner: RegistryStore, emit: Emit) -> None:
        self.inner = inner
        self._emit = emit
        self._tl = threading.local()

    def load(self) -> RegistryState:
        return self.inner.load()

    @contextmanager
    def transaction(self) -> Iterator[RegistryState]:
        """Audit events are written inside the transaction, before the registry commits: an audit failure cancels the change.
        If the commit itself fails (file write, COMMIT), the events already written get a
        compensating ``not_committed`` record — the log never keeps an action that did not happen."""
        depth = getattr(self._tl, "depth", 0)
        self._tl.depth = depth + 1
        emitted: list[tuple[str, RegistryEvent]] = []
        try:
            with self.inner.transaction() as state:
                if depth:  # nested call — the same transaction, the outer one writes the audit
                    yield state
                    return
                before = len(state.history)
                yield state
                for ev in state.history[before:]:
                    detail: dict[str, Any] = {"registry_action": ev.action}
                    if ev.detail:
                        detail["detail"] = ev.detail
                    action = registry_audit_action(ev)
                    # an exception here cancels the transaction: the registry does not change
                    self._emit(action, actor=ev.actor, subject=ev.version, detail=detail, strict=True)
                    emitted.append((action, ev))
        except BaseException:
            for action, ev in emitted:
                self._emit(action, actor=ev.actor, subject=ev.version, strict=False,
                           detail={"registry_action": ev.action, "op": "not_committed",
                                   "why": "registry change not committed"})
            raise
        finally:
            self._tl.depth = depth


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------


class AuditedWatchlistStore(_Delegate):
    def __init__(self, inner: WatchlistStore, emit: Emit) -> None:
        self.inner = inner
        self._emit = emit

    def add(self, entry: WatchlistEntry) -> None:
        """Audit before the write (audit failure — no write). The entry already exists → StorageConflict without an event;
        a concurrent request added it between the check and the write → an ``add_rejected`` event,
        so that the log does not keep an "add" without a change."""
        try:
            self.inner.get(entry.entry_id)
        except FileNotFoundError:
            pass
        else:
            raise StorageConflict(f"watchlist entry {entry.entry_id} already exists")
        ctx = CALLER.get()
        detail = {"op": "add", "subject_type": entry.subject_type, "source": entry.source,
                  "key": ctx.role if ctx is not None else None, "with_reference": entry.reference is not None}
        self._emit("watchlist", actor=entry.created_by, subject=entry.entry_id, strict=True, detail=detail)
        try:
            self.inner.add(entry)
        except StorageConflict:
            self._emit("watchlist", actor=entry.created_by, subject=entry.entry_id, strict=False,
                       detail={**detail, "op": "add_rejected", "why": "entry already exists (concurrent request)"})
            raise

    def get(self, entry_id: str) -> WatchlistEntry:
        return self.inner.get(entry_id)

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        current = self.inner.get(entry_id)  # missing → NotFound
        if current.removed_at is None:
            self._emit("watchlist", actor=by, subject=entry_id, strict=True, role="admin",
                       detail={"op": "remove", "subject_type": current.subject_type, "source": current.source})
        return self.inner.remove(entry_id, at=at, by=by)

    def list(self, *, include_removed: bool = False, cursor: str | None = None,
             limit: int = DEFAULT_PAGE_LIMIT) -> Page[WatchlistEntry]:
        return self.inner.list(include_removed=include_removed, cursor=cursor, limit=limit)


# ---------------------------------------------------------------------------
# Service state
# ---------------------------------------------------------------------------


def _scalars(value: Any) -> dict[str, Any]:
    """Short parameters: only top-level scalar fields."""
    if not isinstance(value, dict):
        return {"value": value} if isinstance(value, (bool, int, float, str)) or value is None else {}
    return {k: v for k, v in value.items() if isinstance(v, (bool, int, float, str)) or v is None}


class AuditedStateStore(_Delegate):
    """``watched``: state key → audit event. Writing such a key is audited before the write."""

    def __init__(self, inner: ServiceStateStore, emit: Emit, watched: dict[str, str]) -> None:
        self.inner = inner
        self._emit = emit
        self.watched = dict(watched)

    def get(self, key: str) -> Any | None:
        return self.inner.get(key)

    def set(self, key: str, value: Any) -> None:
        action = self.watched.get(key)
        if action is not None and value != self.inner.get(key):
            self._emit(action, subject=key, detail=_scalars(value), strict=True)
        self.inner.set(key, value)

    def delete(self, key: str) -> bool:
        action = self.watched.get(key)
        if action is not None and self.inner.get(key) is not None:
            self._emit(action, subject=key, detail={"op": "delete"}, strict=True)
        return self.inner.delete(key)

    def items(self) -> dict[str, Any]:
        return self.inner.items()


# ---------------------------------------------------------------------------
# Decision journal
# ---------------------------------------------------------------------------


def decision_detail(r: DecisionRecord) -> dict[str, Any]:
    """Only the identifier (subject = decision_id) and the action: no customer, payment, amounts or IBAN."""
    d = r.decision
    return {
        "event_type": str(getattr(r.event_type, "value", r.event_type)),
        "decision": str(getattr(d.decision, "value", d.decision)),
        "applied_action": str(getattr(d.applied_action, "value", d.applied_action)),
        "mode": str(getattr(d.mode, "value", d.mode)),
        "decision_config_version": r.decision_config_version,
    }


class AuditedDecisionLog(_Delegate):
    def __init__(self, inner: DecisionLogStore, emit: Emit) -> None:
        self.inner = inner
        self._emit = emit

    def append(self, records: Sequence[DecisionRecord]) -> int:
        n = self.inner.append(records)
        for r in records:
            self._emit("decision", subject=r.decision_id, detail=decision_detail(r), strict=False)
        return n

    def get(self, decision_id: str) -> DecisionRecord | None:
        return self.inner.get(decision_id)

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        return self.inner.by_payment(payment_id)

    def query(self, query: Any = None, *, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
              ) -> Page[DecisionRecord]:
        return self.inner.query(query, cursor=cursor, limit=limit)
