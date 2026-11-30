"""guard.storage: the file store behind the GuardStore protocol."""

from __future__ import annotations

import threading
from datetime import timedelta
from pathlib import Path

import pytest

from guard.contracts import CaseFilter, CaseKind, CaseStatus, GuardStore, OperatorLogEntry
from guard.storage import FileStore
from helpers import T0, make_case, stopped_payment


def payment():
    return stopped_payment()


def test_protocol(store: FileStore) -> None:
    s: GuardStore = store  # type check against the protocol (mypy) and presence of the methods
    for name in ("transaction", "get_payment", "put_payment", "unsettled_payments", "next_case_id", "get_case",
                 "put_case", "find_case", "payment_cases", "list_cases", "append_log", "read_log", "ping"):
        assert callable(getattr(s, name))
    assert s.ping()


def test_payment_roundtrip_and_reopen(store: FileStore) -> None:
    p = payment()
    store.put_payment(p)
    assert store.get_payment(p.payment_id) == p
    assert FileStore(store.root).get_payment(p.payment_id) == p
    assert store.get_payment("nope") is None
    assert not list(store.root.rglob("*.tmp"))


def test_ids_are_safe(store: FileStore) -> None:
    with pytest.raises(ValueError):
        store.get_payment("../etc/passwd")
    with pytest.raises(ValueError):  # "$" let a trailing newline through: file "abc\n.json"
        store.get_payment("abc\n")
    with pytest.raises(ValueError):
        store.put_payment(stopped_payment(payment_id="pay_1\n"))


def test_unsettled_payments_and_payment_cases(store: FileStore) -> None:
    from guard.contracts import FinalState

    open_ = stopped_payment(payment_id="p_open")
    pending = stopped_payment(payment_id="p_pending", final=FinalState.CANCELLED, final_at=T0)
    done = stopped_payment(payment_id="p_done", final=FinalState.CANCELLED, final_at=T0, outcome_reported=True)
    for p in (open_, pending, done):
        store.put_payment(p)
    assert sorted(p.payment_id for p in store.unsettled_payments()) == ["p_open", "p_pending"]
    store.put_case(make_case("case_000001", payment_id="p_open"))
    store.put_case(make_case("case_000002", "REVIEW_REQUEST", payment_id="p_open", status="RESOLVED"))
    store.put_case(make_case("case_000003", payment_id="other"))
    assert [c.case_id for c in store.payment_cases("p_open")] == ["case_000001"]
    assert len(store.payment_cases("p_open", open_only=False)) == 2


def test_cases_filter_page_order(store: FileStore) -> None:
    p = payment()
    a = make_case(store.next_case_id(), "PAYMENT_HOLD", payment_id=p.payment_id)
    b = make_case(store.next_case_id(), "ALARMING_ANSWER", at=T0 + timedelta(minutes=1), priority=100)
    c = make_case(store.next_case_id(), "REVIEW_REQUEST", status="RESOLVED", assignee="olga", priority=80)
    for x in (a, b, c):
        store.put_case(x)
    assert [a.case_id, b.case_id, c.case_id] == ["case_000001", "case_000002", "case_000003"]
    page = store.list_cases(CaseFilter(), 0, 10)
    assert page.total == 3 and [x.case_id for x in page.items] == [b.case_id, a.case_id, c.case_id]
    assert store.list_cases(CaseFilter(status=CaseStatus.RESOLVED), 0, 10).total == 1
    assert store.list_cases(CaseFilter(kind=CaseKind.PAYMENT_HOLD), 0, 10).items[0].case_id == a.case_id
    assert store.list_cases(CaseFilter(assignee="olga"), 0, 10).total == 1
    assert len(store.list_cases(CaseFilter(), 1, 1).items) == 1
    assert store.find_case(CaseKind.PAYMENT_HOLD, payment_id=p.payment_id).case_id == a.case_id
    assert store.find_case(CaseKind.REVIEW_REQUEST, payment_id=p.payment_id) is None
    assert store.find_case(CaseKind.REVIEW_REQUEST, payment_id=p.payment_id, open_only=False) is not None


def test_case_ids_unique_under_threads(store: FileStore) -> None:
    ids: list[str] = []
    def take() -> None:
        for _ in range(20):
            ids.append(store.next_case_id())
    ts = [threading.Thread(target=take) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(ids)) == 80


def test_operator_log_append_only(store: FileStore, tmp_path: Path) -> None:
    for i in range(3):
        store.append_log(OperatorLogEntry(entry_id=f"log_{i}", at=T0, operator="olga", case_id=f"case_{i % 2}",
                                          action="resolve", decision="keep"))
    assert store.read_log(0, 10).total == 3
    assert [e.entry_id for e in store.read_log(0, 10, case_id="case_0").items] == ["log_0", "log_2"]
    assert store.read_log(1, 1).items[0].entry_id == "log_1"
