"""ti.watchlist on stub stores (without neighbouring modules)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import pytest
from pydantic import ValidationError

from ti import watchlist as wl
from ti.contracts import (
    DecisionRecord,
    NotFound,
    Page,
    StorageConflict,
    WatchlistEntry,
    hash_iban,
    read_decision_log,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures"
KEY = json.loads((FIX / "fixture_info.json").read_text())["iban_hash_key"].encode()
IBAN = "CY17 0020 0128 0000 0012 0052 7600"
T0 = datetime(2026, 11, 27, 10, tzinfo=timezone.utc)


class MemStore:
    def __init__(self) -> None:
        self.entries: list[WatchlistEntry] = []
        self.lists = 0

    def add(self, entry: WatchlistEntry) -> None:
        if any(e.entry_id == entry.entry_id for e in self.entries):
            raise StorageConflict(entry.entry_id)
        self.entries.append(entry)

    def get(self, entry_id: str) -> WatchlistEntry:
        for e in self.entries:
            if e.entry_id == entry_id:
                return e
        raise NotFound(entry_id)

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        for i, e in enumerate(self.entries):
            if e.entry_id == entry_id:
                if e.removed_at is None:
                    self.entries[i] = e.model_copy(update={"removed_at": at, "removed_by": by})
                return self.entries[i]
        raise NotFound(entry_id)

    def list(self, *, include_removed: bool = False, cursor: str | None = None, limit: int = 100) -> Page[WatchlistEntry]:
        self.lists += 1
        items = [e for e in self.entries if include_removed or e.removed_at is None]
        start = int(cursor or 0)
        nxt = str(start + limit) if start + limit < len(items) else None
        return Page[WatchlistEntry](items=items[start:start + limit], next_cursor=nxt)


class MemJournal:
    def __init__(self, records: Sequence[DecisionRecord]) -> None:
        self.records = list(records)

    def get(self, decision_id: str) -> DecisionRecord | None:
        return next((r for r in reversed(self.records) if r.decision_id == decision_id), None)

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        return next((r for r in self.records if r.payment_id == payment_id), None)


@pytest.fixture
def journal() -> MemJournal:
    return MemJournal(read_decision_log(FIX / "data" / "decisions"))


def test_open_iban_is_hashed_and_not_stored() -> None:
    store = MemStore()
    res = wl.add(store, wl.WatchlistAdd(iban=IBAN, source="external", reason="bank list"), iban_hash_key=KEY, now=T0)
    assert res.created and res.entry.subject_type == "IBAN_HASH"
    assert res.entry.subject_id == hash_iban(IBAN, KEY)
    dumped = json.dumps([e.model_dump(mode="json") for e in store.entries])
    assert "0012 0052" not in dumped and "CY1700200128" not in dumped.replace(" ", "")
    assert "CY17" not in repr(wl.WatchlistAdd(iban=IBAN))


def test_repeat_is_idempotent_and_readd_after_remove_is_new() -> None:
    store = MemStore()
    body = wl.WatchlistAdd(account_id="acc_x", reason="MULE_CONFIRMED", case_id="case_1", added_at=T0)
    first = wl.add(store, body, iban_hash_key=KEY)
    again = wl.add(store, body, iban_hash_key=KEY)
    assert first.created and not again.created and again.entry.entry_id == first.entry.entry_id
    assert len(store.entries) == 1 and first.entry.created_at == T0
    assert wl.case_id_of(first.entry) == "case_1" and "MULE_CONFIRMED" in (first.entry.note or "")

    wl.remove(store, first.entry.entry_id, actor="admin", now=T0 + timedelta(hours=1))
    third = wl.add(store, body, iban_hash_key=KEY)
    assert third.created and third.entry.entry_id != first.entry.entry_id and len(store.entries) == 2


def test_subject_from_payment_and_decision(journal: MemJournal) -> None:
    store = MemStore()
    rec = journal.records[0]
    by_pay = wl.add(store, wl.WatchlistAdd(payment_id=rec.payment_id), iban_hash_key=KEY, journal=journal)
    assert by_pay.entry.subject_id == rec.request.creditor_iban_hash
    by_dec = wl.add(store, wl.WatchlistAdd(decision_id=rec.decision_id), iban_hash_key=KEY, journal=journal)
    assert not by_dec.created and by_dec.entry.entry_id == by_pay.entry.entry_id

    with pytest.raises(wl.WatchlistError) as e:
        wl.add(store, wl.WatchlistAdd(payment_id="pay_nope"), iban_hash_key=KEY, journal=journal)
    assert e.value.status == 404


@pytest.mark.parametrize("body", [
    {},
    {"account_id": "acc_1", "iban_hash": "ih_" + "0" * 32},
    {"iban_hash": "ih_short"},
    {"account_id": "acc 1"},
    {"account_id": "acc_1", "unknown": 1},
])
def test_body_validation(body: dict) -> None:
    with pytest.raises(ValidationError):
        wl.WatchlistAdd.model_validate(body)


def test_index_match_account_iban_reference() -> None:
    store = MemStore()
    ih_plain, ih_pool = "ih_" + "a" * 32, "ih_" + "b" * 32
    wl.add(store, wl.WatchlistAdd(account_id="acc_m"), iban_hash_key=KEY)
    wl.add(store, wl.WatchlistAdd(iban_hash=ih_plain), iban_hash_key=KEY)
    pooled = wl.add(store, wl.WatchlistAdd(iban_hash=ih_pool, reference=" ref  42 "), iban_hash_key=KEY)
    assert pooled.entry.reference == "REF 42"
    idx = wl.WatchlistIndex(wl.iter_entries(store))
    assert idx.match(iban_hash=None, account_id="acc_m") is not None
    assert idx.match(iban_hash=ih_plain, account_id=None) is not None
    assert idx.match(iban_hash=ih_pool, account_id=None, remittance_info="top up Ref 42") is not None
    assert idx.match(iban_hash=ih_pool, account_id=None, remittance_info="top up ref 43") is None
    assert idx.match(iban_hash=ih_pool, account_id=None) is None
    assert idx.match(iban_hash="ih_" + "c" * 32, account_id="acc_other") is None


def test_cache_reloads_after_invalidate() -> None:
    store = MemStore()
    cache = wl.WatchlistCache(store, ttl_s=3600)
    assert len(cache.index()) == 0
    wl.add(store, wl.WatchlistAdd(account_id="acc_m"), iban_hash_key=KEY)
    assert len(cache.index()) == 0  # the cache is still in effect
    cache.invalidate()
    assert len(cache.index()) == 1
    reads = store.lists
    cache.index()
    assert store.lists == reads
