"""ti.audit: the hash chain and its tampering, querying, actor; store wrappers (audit in the registry transaction)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import pytest

from ti import audit
from ti.contracts import (
    AuditEvent,
    DecisionLogQuery,
    NotFound,
    Page,
    RegistryEvent,
    RegistryState,
    StorageConflict,
    WatchlistEntry,
)

T0 = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)


class MemAudit:
    """In-memory AuditStore: the same rules as the ti.storage implementations (prev_hash = hash of the last one)."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []
        self.fail: Exception | None = None

    def append(self, event: AuditEvent) -> None:
        if self.fail is not None:
            raise self.fail
        expected = self.events[-1].hash if self.events else None
        if event.prev_hash != expected:
            raise StorageConflict("prev_hash")
        self.events.append(event)

    def last(self) -> AuditEvent | None:
        return self.events[-1] if self.events else None

    def list(self, *, since: datetime | None = None, until: datetime | None = None, cursor: str | None = None,
             limit: int = 100) -> Page[AuditEvent]:
        items = [e for e in self.events if (since is None or e.at >= since) and (until is None or e.at < until)]
        start = int(cursor or 0)
        nxt = str(start + limit) if start + limit < len(items) else None
        return Page[AuditEvent](items=items[start:start + limit], next_cursor=nxt)


def emit_for(log: audit.AuditLog, calls: list[tuple[str, bool]] | None = None):  # noqa: ANN201
    def emit(action: str, *, actor: str | None = None, subject: str | None = None,
             detail: dict[str, Any] | None = None, strict: bool = True, role: str | None = None) -> Any:
        if calls is not None:
            calls.append((action, strict))
        try:
            return log.record(action, actor=audit.actor_string(action, actor, role), subject=subject, detail=detail)
        except audit.AuditUnavailable:
            if strict:
                raise
            return None

    return emit


@pytest.fixture
def store() -> MemAudit:
    return MemAudit()


@pytest.fixture
def log(store: MemAudit) -> audit.AuditLog:
    return audit.AuditLog(store)


def fill(log: audit.AuditLog, n: int = 5) -> list[AuditEvent]:
    return [log.record("decision" if i % 2 else "approve", actor="admin", subject=f"obj{i}",
                       detail={"i": i, "x": 0.1 * i}, at=T0 + timedelta(minutes=i)) for i in range(n)]


# --- chain --------------------------------------------------------------------------------


def test_each_record_links_previous_hash(log: audit.AuditLog) -> None:
    evs = fill(log)
    assert evs[0].prev_hash is None
    for prev, cur in zip(evs, evs[1:]):
        assert cur.prev_hash == prev.hash
    assert all(audit.event_hash(e) == e.hash for e in evs)
    res = log.verify()
    assert res.ok and res.checked == 5 and res.last_hash == evs[-1].hash and res.first_bad is None


def test_changed_record_is_first_bad(log: audit.AuditLog, store: MemAudit) -> None:
    fill(log)
    store.events[2] = store.events[2].model_copy(update={"detail": {"i": 99}})
    res = log.verify()
    assert not res.ok and res.first_bad is not None
    assert res.first_bad.index == 2 and res.first_bad.reason == "hash_mismatch"
    assert res.first_bad.event_id == store.events[2].event_id


def test_deleted_record_breaks_link(log: audit.AuditLog, store: MemAudit) -> None:
    evs = fill(log)
    del store.events[1]
    res = log.verify()
    assert not res.ok and res.first_bad is not None
    assert res.first_bad.index == 1 and res.first_bad.reason == "broken_link"
    assert res.first_bad.expected == evs[0].hash and res.first_bad.found == evs[1].hash


def test_rehashed_forgery_still_breaks_next_link(log: audit.AuditLog, store: MemAudit) -> None:
    """Forging a record and recomputing its hash breaks the link to the next one."""
    fill(log)
    forged = store.events[1].model_copy(update={"actor": "admin:mallory"})
    store.events[1] = forged.model_copy(update={"hash": audit.event_hash(forged)})
    res = log.verify()
    assert res.first_bad is not None and res.first_bad.index == 2 and res.first_bad.reason == "broken_link"


def test_retry_when_chain_moved(log: audit.AuditLog, store: MemAudit) -> None:
    """Another process appended a record between last() and append(): the append is retried on the new tail."""
    fill(log, 1)
    real_last = store.last
    calls = {"n": 0}

    def stale_last() -> AuditEvent | None:
        calls["n"] += 1
        if calls["n"] == 1:
            ev = real_last()
            store.events.append(audit.build_event("decision", actor="data", prev_hash=ev.hash if ev else None))
            return ev
        return real_last()

    store.last = stale_last  # type: ignore[method-assign]
    ev = log.record("mode", actor="admin")
    assert ev.prev_hash == store.events[-2].hash and log.verify().ok


def test_store_failure_is_audit_unavailable(log: audit.AuditLog, store: MemAudit) -> None:
    store.fail = OSError("disk")
    with pytest.raises(audit.AuditUnavailable):
        log.record("mode", actor="admin")
    assert store.events == []


def test_detail_is_short_and_json(log: audit.AuditLog) -> None:
    ev = log.record("labels", actor="data", detail={"text": "x" * 1000, "n": float("nan"), "at": T0, "s": {"b", "a"}})
    assert len(ev.detail["text"]) == 200 and ev.detail["n"] is None and ev.detail["s"] == ["a", "b"]
    assert ev.detail["at"].startswith("2026-11-28T10:00")
    assert log.verify().ok


# --- querying -----------------------------------------------------------------------------


def test_query_filters_and_pages(log: audit.AuditLog) -> None:
    fill(log, 7)
    approves = log.query(action="approve")
    assert [e.subject for e in approves.items] == ["obj0", "obj2", "obj4", "obj6"]
    first = log.query(action="approve", limit=3)
    assert len(first.items) == 3 and first.next_cursor
    rest = log.query(action="approve", limit=3, cursor=first.next_cursor)
    assert [e.subject for e in rest.items] == ["obj6"] and rest.next_cursor is None
    assert [e.subject for e in log.query(subject="obj3").items] == ["obj3"]
    window = log.query(since=T0 + timedelta(minutes=2), until=T0 + timedelta(minutes=4))
    assert [e.subject for e in window.items] == ["obj2", "obj3"]
    with pytest.raises(ValueError):
        log.query(cursor="not-a-cursor")


def test_actor_role_and_name() -> None:
    assert audit.actor_string("decision") == "data"
    assert audit.actor_string("approve", "api") == "admin"
    assert audit.actor_string("approve", "alice") == "admin:alice"
    assert audit.actor_string("register", "system") == "system"
    with audit.caller("admin", "bob"):
        assert audit.actor_string("decision") == "admin:bob"
        assert audit.actor_string("approve", "alice") == "admin:bob"
    with audit.caller("data"):
        assert audit.actor_string("watchlist", "GUARD") == "data:GUARD"
    assert audit.CALLER.get() is None


def test_query_by_actor_prefix(log: audit.AuditLog) -> None:
    log.record("mode", actor="admin:alice")
    log.record("mode", actor="admin")
    log.record("decision", actor="data")
    assert len(log.query(actor="admin").items) == 2
    assert [e.actor for e in log.query(actor="admin:alice").items] == ["admin:alice"]


# --- store wrappers -----------------------------------------------------------------------


class MemRegistry:
    def __init__(self) -> None:
        self.state = RegistryState()
        self._cur: RegistryState | None = None

    def load(self) -> RegistryState:
        return self.state.model_copy(deep=True)

    @contextmanager
    def transaction(self) -> Iterator[RegistryState]:
        if self._cur is not None:
            yield self._cur
            return
        self._cur = self.state.model_copy(deep=True)
        try:
            yield self._cur
            self.state = self._cur
        finally:
            self._cur = None


def _ev(action: str, version: str, detail: str = "", actor: str = "api") -> RegistryEvent:
    return RegistryEvent(at=T0, action=action, version=version, actor=actor, detail=detail)


def test_registry_changes_audited_inside_transaction(log: audit.AuditLog, store: MemAudit) -> None:
    reg = audit.AuditedRegistryStore(MemRegistry(), emit_for(log))
    with reg.transaction() as st:
        st.history.append(_ev("approve", "fraud-0002", actor="alice"))
        with reg.transaction() as inner:  # nested call: same transaction, audited once
            inner.history.append(_ev("promote", "fraud-0002"))
    assert [(e.action, e.subject, e.actor) for e in store.events] == [
        ("approve", "fraud-0002", "admin:alice"), ("promote", "fraud-0002", "admin")]
    assert len(reg.load().history) == 2


def test_registry_change_rejected_when_audit_fails(log: audit.AuditLog, store: MemAudit) -> None:
    inner = MemRegistry()
    reg = audit.AuditedRegistryStore(inner, emit_for(log))
    store.fail = OSError("no space left")
    with pytest.raises(audit.AuditUnavailable):
        with reg.transaction() as st:
            st.history.append(_ev("approve", "fraud-0002"))
    assert inner.state.history == []  # registry unchanged


def test_registry_config_rollback_name() -> None:
    assert audit.registry_audit_action(_ev("set_config", "dc-0004", "from dc-0003")) == "config"
    assert audit.registry_audit_action(_ev("set_config", "dc-0001", "from dc-0003")) == "config_rollback"
    assert audit.registry_audit_action(_ev("rollback", "fraud-0001")) == "rollback"


class MemWatchlist:
    def __init__(self) -> None:
        self.entries: dict[str, WatchlistEntry] = {}

    def add(self, entry: WatchlistEntry) -> None:
        if entry.entry_id in self.entries:
            raise StorageConflict(entry.entry_id)
        self.entries[entry.entry_id] = entry

    def get(self, entry_id: str) -> WatchlistEntry:
        if entry_id not in self.entries:
            raise NotFound(entry_id)
        return self.entries[entry_id]

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        e = self.get(entry_id)
        if e.removed_at is None:
            e = self.entries[entry_id] = e.model_copy(update={"removed_at": at, "removed_by": by})
        return e

    def list(self, **_: Any) -> Page[WatchlistEntry]:
        return Page[WatchlistEntry](items=list(self.entries.values()))


def test_watchlist_audited_without_subject_value(log: audit.AuditLog, store: MemAudit) -> None:
    inner = MemWatchlist()
    wl = audit.AuditedWatchlistStore(inner, emit_for(log))
    e = WatchlistEntry(entry_id="wl_0123456789", subject_type="ACCOUNT", subject_id="acc_secret", source="operator",
                       created_at=T0, created_by="GUARD")
    wl.add(e)
    wl.remove(e.entry_id, at=T0, by="alice")
    wl.remove(e.entry_id, at=T0, by="alice")  # already removed: no record
    assert [(x.action, x.detail["op"], x.actor) for x in store.events] == [
        ("watchlist", "add", "data:GUARD"), ("watchlist", "remove", "admin:alice")]
    assert "acc_secret" not in str([x.model_dump() for x in store.events])
    store.fail = OSError("x")
    with pytest.raises(audit.AuditUnavailable):
        wl.add(e.model_copy(update={"entry_id": "wl_ffff00000000"}))
    assert "wl_ffff00000000" not in inner.entries


class MemState:
    def __init__(self) -> None:
        self.d: dict[str, Any] = {}

    def get(self, key: str) -> Any | None:
        return self.d.get(key)

    def set(self, key: str, value: Any) -> None:
        self.d[key] = value

    def delete(self, key: str) -> bool:
        return self.d.pop(key, None) is not None

    def items(self) -> dict[str, Any]:
        return dict(self.d)


def test_state_watched_key_audited_before_write(log: audit.AuditLog, store: MemAudit) -> None:
    inner = MemState()
    st = audit.AuditedStateStore(inner, emit_for(log), {"policy": "retraining_policy"})
    st.set("other", {"a": 1})
    st.set("policy", {"min_new_labels": 10, "nested": {"x": 1}})
    st.set("policy", {"min_new_labels": 10, "nested": {"x": 1}})  # same value: no record
    assert [(e.action, e.detail) for e in store.events] == [("retraining_policy", {"min_new_labels": 10})]
    store.fail = OSError("x")
    with pytest.raises(audit.AuditUnavailable):
        st.set("policy", {"min_new_labels": 99})
    assert inner.d["policy"]["min_new_labels"] == 10


class MemDecisions:
    def __init__(self) -> None:
        self.records: list[Any] = []

    def append(self, records: Any) -> int:
        self.records += list(records)
        return len(records)

    def get(self, decision_id: str) -> Any:
        return None

    def by_payment(self, payment_id: str) -> Any:
        return None

    def query(self, query: DecisionLogQuery | None = None, *, cursor: str | None = None, limit: int = 100) -> Any:
        return Page(items=[])


def test_decision_audit_failure_does_not_fail_append(log: audit.AuditLog, store: MemAudit) -> None:
    calls: list[tuple[str, bool]] = []
    inner = MemDecisions()
    dl = audit.AuditedDecisionLog(inner, emit_for(log, calls))
    store.fail = OSError("x")

    class Rec:  # enough fields for decision_detail
        decision_id = "dec_1"
        event_type = "DECISION"
        decision_config_version = "dc-0001"

        class decision:  # noqa: N801
            decision = "HOLD"
            applied_action = "ALLOW"
            mode = "SHADOW"

    assert dl.append([Rec()]) == 1  # type: ignore[list-item]
    assert inner.records and calls == [("decision", False)] and store.events == []
    store.fail = None
    dl.append([Rec()])  # type: ignore[list-item]
    assert store.events[0].subject == "dec_1" and store.events[0].detail["decision"] == "HOLD"
    assert set(store.events[0].detail) == {"event_type", "decision", "applied_action", "mode",
                                           "decision_config_version"}  # degraded removed


# --- review findings ----------------------------------------------------------------------


class _FailingCommit(MemRegistry):
    @contextmanager
    def transaction(self) -> Iterator[RegistryState]:
        cur = self.state.model_copy(deep=True)
        yield cur
        raise OSError("registry write failed")  # the commit failed after the audit events


def test_registry_commit_failure_gets_compensating_event(log: audit.AuditLog, store: MemAudit) -> None:
    """Previously "approve" stayed in the audit even though the registry did not change."""
    reg = audit.AuditedRegistryStore(_FailingCommit(), emit_for(log))
    with pytest.raises(OSError):
        with reg.transaction() as st:
            st.history.append(_ev("approve", "fraud-0002", actor="alice"))
    assert [(e.action, e.detail.get("op")) for e in store.events] == [("approve", None), ("approve", "not_committed")]
    assert log.verify().ok


def test_watchlist_existing_entry_not_audited_as_add(log: audit.AuditLog, store: MemAudit) -> None:
    inner = MemWatchlist()
    wl = audit.AuditedWatchlistStore(inner, emit_for(log))
    e = WatchlistEntry(entry_id="wl_0123456789", subject_type="ACCOUNT", subject_id="acc_x", source="GUARD_OPERATOR",
                       created_at=T0, created_by="GUARD")
    with audit.caller("admin", "bob"):
        wl.add(e)
    assert store.events[0].detail["key"] == "admin" and store.events[0].detail["source"] == "GUARD_OPERATOR"
    with pytest.raises(StorageConflict):
        wl.add(e)  # already present: no "add" event
    assert len(store.events) == 1


def test_watchlist_race_leaves_add_rejected(log: audit.AuditLog, store: MemAudit) -> None:
    class Racy(MemWatchlist):
        def get(self, entry_id: str) -> WatchlistEntry:
            raise NotFound(entry_id)  # the check does not see the entry, a concurrent request has already added it

        def add(self, entry: WatchlistEntry) -> None:
            raise StorageConflict(entry.entry_id)

    wl = audit.AuditedWatchlistStore(Racy(), emit_for(log))
    e = WatchlistEntry(entry_id="wl_0123456789", subject_type="ACCOUNT", subject_id="acc_x", source="operator",
                       created_at=T0, created_by="GUARD")
    with pytest.raises(StorageConflict):
        wl.add(e)
    assert [x.detail["op"] for x in store.events] == ["add", "add_rejected"]


def test_big_float_written_as_int(log: audit.AuditLog, store: MemAudit) -> None:
    ev = log.record("mode", actor="test", detail={"a": 1e16, "b": 0.5, "c": float("nan")})
    assert ev.detail == {"a": 10**16, "b": 0.5, "c": None} and isinstance(ev.detail["a"], int)
