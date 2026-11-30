"""One set of contract tests for both storage implementations (ti.contracts.storage).

Postgres runs if TI_TEST_DATABASE_URL is set (each test in its own schema), otherwise it is skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest

from ti.contracts import (
    AuditEvent,
    DecisionEventType,
    DecisionLogQuery,
    DecisionMode,
    DecisionRecord,
    ModelEntry,
    ModelName,
    ModelStatus,
    NotFound,
    PaymentAction,
    RegistryState,
    StorageConflict,
    TrainingRun,
    TrainingRunStatus,
    TrainingStep,
    ModelFitProgress,
    WatchlistEntry,
    paths,
    read_decision_config,
    read_decision_log,
)
from ti.storage import Storage, copy_storage, open_files, open_postgres

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
PG_URL = os.environ.get("TI_TEST_DATABASE_URL")
T0 = datetime(2026, 11, 26, 9, 0, tzinfo=timezone.utc)

KINDS = ["files", pytest.param("postgres", marks=pytest.mark.skipif(not PG_URL, reason="TI_TEST_DATABASE_URL not set"))]


def _drop_schema(schema: str) -> None:
    import psycopg

    with psycopg.connect(PG_URL, autocommit=True) as c:  # type: ignore[arg-type]
        c.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


@pytest.fixture
def opener(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator:
    """A function that reopens the storage with the same implementation over the same data."""
    kind = request.param
    opened: list[Storage] = []
    schema = f"ti_test_{uuid.uuid4().hex[:12]}"

    def open_() -> Storage:
        st = open_files(tmp_path / "data") if kind == "files" else open_postgres(PG_URL, schema=schema)  # type: ignore[arg-type]
        opened.append(st)
        return st

    yield open_
    for st in opened:
        st.close()
    if kind == "postgres":
        _drop_schema(schema)


@pytest.fixture
def st(opener) -> Storage:  # noqa: ANN001
    return opener()


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "opener" in metafunc.fixturenames:
        metafunc.parametrize("opener", KINDS, indirect=True)


def fixture_records() -> list[DecisionRecord]:
    return read_decision_log(paths.decision_log_dir(FIX))


def _rec(base: DecisionRecord, i: int, *, day: int = 0, mode: DecisionMode = DecisionMode.LIVE,
         customer: str | None = None) -> DecisionRecord:
    at = T0 + timedelta(days=day, minutes=i)
    dec = base.decision.model_copy(update={"decision_id": f"dec_{i:03d}", "payment_id": f"pmt_{i:03d}", "mode": mode,
                                           "applied_action": PaymentAction.ALLOW if mode == DecisionMode.SHADOW
                                           else base.decision.decision})
    req = base.request.model_copy(update={"payment_id": f"pmt_{i:03d}",
                                          "customer_id": customer or base.request.customer_id})
    return base.model_copy(update={"decision_id": f"dec_{i:03d}", "payment_id": f"pmt_{i:03d}", "created_at": at,
                                   "decision": dec, "request": req})


# --- service state ---------------------------------------------------------------------


def test_state_roundtrip_and_persistence(opener) -> None:  # noqa: ANN001
    st = opener()
    assert st.state.get("x") is None and st.state.items() == {}
    st.state.set("service_mode", {"mode": "SHADOW", "n": 1})
    st.state.set("other", [1, 2])
    st.state.set("service_mode", {"mode": "LIVE"})
    assert opener().state.get("service_mode") == {"mode": "LIVE"}
    assert st.state.items() == {"service_mode": {"mode": "LIVE"}, "other": [1, 2]}
    assert st.state.delete("other") and not st.state.delete("other")
    with pytest.raises(TypeError):
        st.state.set("bad", object())


# --- registry --------------------------------------------------------------------------


def _entry(v: str) -> ModelEntry:
    return ModelEntry(name=ModelName.FRAUD, version=v, status=ModelStatus.CANDIDATE, package_dir=f"models/{v}",
                      feature_set_version="fs", registered_at=T0)


def test_registry_transaction_commit_rollback_nested(opener) -> None:  # noqa: ANN001
    st = opener()
    assert st.registry.load() == RegistryState()
    with st.registry.transaction() as state:
        state.entries.append(_entry("fraud-0001"))
        with st.registry.transaction() as inner:  # nested call: the same transaction
            assert inner is state
            inner.active_decision_config = "dc-0001"
    assert [e.version for e in opener().registry.load().entries] == ["fraud-0001"]
    with pytest.raises(RuntimeError):
        with st.registry.transaction() as state:
            state.entries.append(_entry("fraud-0002"))
            raise RuntimeError("cancel")
    loaded = st.registry.load()
    assert [e.version for e in loaded.entries] == ["fraud-0001"] and loaded.active_decision_config == "dc-0001"


def test_registry_transactions_are_serialized(opener) -> None:  # noqa: ANN001
    import threading

    st = opener()

    def add(i: int) -> None:
        with st.registry.transaction() as state:
            state.entries.append(_entry(f"fraud-{i:04d}"))

    threads = [threading.Thread(target=add, args=(i,)) for i in range(1, 9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(e.version for e in st.registry.load().entries) == [f"fraud-{i:04d}" for i in range(1, 9)]


# --- decision configs ------------------------------------------------------------------


def test_decision_configs(st: Storage) -> None:
    cfg = read_decision_config(paths.decision_config_path("dc-0001", FIX))
    store = st.decision_configs
    assert store.versions() == [] and store.next_version() == "dc-0001"
    store.add(cfg)
    with pytest.raises(StorageConflict):
        store.add(cfg)
    for n in (2, 10):
        store.add(cfg.model_copy(update={"version": f"dc-{n:04d}"}))
    assert store.versions() == ["dc-0001", "dc-0002", "dc-0010"] and store.next_version() == "dc-0011"
    assert store.get("dc-0001") == cfg
    with pytest.raises(NotFound):
        store.get("dc-0404")


# --- decision log ----------------------------------------------------------------------


def test_decision_log_lookup(st: Storage) -> None:
    recs = fixture_records()
    log = st.decisions
    assert log.get("nope") is None and log.by_payment("nope") is None
    assert log.append(recs) == len(recs)
    first = recs[0]
    assert log.get(first.decision_id) == first
    assert log.by_payment(first.payment_id) == first
    answered = first.model_copy(update={"event_type": DecisionEventType.CHALLENGE_ANSWERED, "created_at": first.created_at
                                        + timedelta(minutes=5)})
    log.append([answered])
    assert log.get(first.decision_id).event_type == "CHALLENGE_ANSWERED"  # the decision's latest record
    assert log.by_payment(first.payment_id).event_type == "CHALLENGE_ANSWERED"


def test_old_records_get_applied_action(st: Storage) -> None:
    """Log records of schema 1.2 (before applied_action) are readable: applied_action is derived from mode."""
    st.decisions.append(fixture_records())
    for r in st.decisions.query(limit=100).items:
        want = PaymentAction.ALLOW if r.decision.mode == DecisionMode.SHADOW else r.decision.decision
        assert r.decision.applied_action == want


def test_decision_log_query_filters_and_pages(st: Storage) -> None:
    base = fixture_records()[0]
    recs = [_rec(base, i, day=i % 3, mode=DecisionMode.SHADOW if i % 2 else DecisionMode.LIVE,
                 customer="cust_x" if i < 4 else "cust_y") for i in range(10)]
    st.decisions.append(recs)
    log = st.decisions

    # order: day, then insertion order
    expected = sorted(recs, key=lambda r: (r.created_at.date(), recs.index(r)))
    got, cursor = [], None
    while True:
        page = log.query(cursor=cursor, limit=3)
        got += page.items
        assert len(page.items) <= 3
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert [r.decision_id for r in got] == [r.decision_id for r in expected]

    desc, cursor = [], None
    while True:
        page = log.query(DecisionLogQuery(descending=True), cursor=cursor, limit=4)
        desc += page.items
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert [r.decision_id for r in desc] == [r.decision_id for r in reversed(expected)]

    shadow = log.query(DecisionLogQuery(mode=DecisionMode.SHADOW), limit=100).items
    assert {r.decision_id for r in shadow} == {r.decision_id for r in recs if r.decision.mode == DecisionMode.SHADOW}
    assert all(r.decision.applied_action == PaymentAction.ALLOW for r in shadow)
    q = DecisionLogQuery(customer_id="cust_x", since=T0 + timedelta(days=1), until=T0 + timedelta(days=3))
    assert {r.decision_id for r in log.query(q).items} == {
        r.decision_id for r in recs if r.request.customer_id == "cust_x" and r.created_at >= T0 + timedelta(days=1)}
    assert [r.decision_id for r in log.query(DecisionLogQuery(payment_id="pmt_005")).items] == ["dec_005"]
    act = base.decision.decision
    assert len(log.query(DecisionLogQuery(decision=act), limit=100).items) == 10
    assert log.query(DecisionLogQuery(event_type=DecisionEventType.CHALLENGE_ANSWERED)).items == []
    with pytest.raises(ValueError):
        log.query(limit=0)
    with pytest.raises(ValueError):
        log.query(cursor="garbage")


# --- training runs ---------------------------------------------------------------------


def test_training_runs(st: Storage) -> None:
    runs = st.training_runs
    assert runs.list() == [] and runs.next_id() == "tr_0001"
    for rid in ("tr_9999", "tr_10000"):
        runs.save(TrainingRun(run_id=rid, status=TrainingRunStatus.QUEUED, dataset_id="ds_0001", created_at=T0))
    run = runs.get("tr_9999")
    run.status = TrainingRunStatus.SUCCEEDED
    runs.save(run)  # replacement
    assert runs.get("tr_9999").status == TrainingRunStatus.SUCCEEDED
    assert [r.run_id for r in runs.list()] == ["tr_9999", "tr_10000"] and runs.next_id() == "tr_10001"
    with pytest.raises(NotFound):
        runs.get("tr_0404")


def test_interrupted_training_runs_swept(st: Storage) -> None:
    """Abandoned runs (no owner) → FAILED on both storages; live and finished runs are left alone."""
    from ti.api import progress

    now = datetime.now(timezone.utc)
    runs = st.training_runs
    stale = now - timedelta(seconds=progress.STALE_AFTER_S + 5)
    rows = {
        "tr_0001": (TrainingRunStatus.RUNNING, "other-host:1:x", stale),  # another replica, no heartbeat
        "tr_0002": (TrainingRunStatus.RUNNING, None, None),  # record from before 1.3
        "tr_0003": (TrainingRunStatus.QUEUED, "other-host:1:x", now),  # another replica, alive
        "tr_0004": (TrainingRunStatus.RUNNING, progress.owner(), now),  # this process
        "tr_0005": (TrainingRunStatus.SUCCEEDED, None, None),
    }
    for rid, (status, who, at) in rows.items():
        r = TrainingRun(run_id=rid, status=status, dataset_id="ds_0001", created_at=T0, owner=who, heartbeat_at=at)
        r.progress.step = TrainingStep.FRAUD
        runs.save(r)
    assert progress.sweep_interrupted_runs(runs) == ["tr_0001", "tr_0002"]
    for rid in ("tr_0001", "tr_0002"):
        r = runs.get(rid)
        assert r.status == TrainingRunStatus.FAILED and r.failed_step == TrainingStep.FRAUD
        assert r.error == progress.TRAINING_INTERRUPTED and r.finished_at and r.finished_at >= now
        assert r.progress.step is None
    assert [runs.get(r).status for r in ("tr_0003", "tr_0004", "tr_0005")] == [
        TrainingRunStatus.QUEUED, TrainingRunStatus.RUNNING, TrainingRunStatus.SUCCEEDED]
    assert progress.sweep_interrupted_runs(runs) == []


def test_training_runs_page_newest_first(st: Storage) -> None:
    runs = st.training_runs
    for i in (1, 2, 3, 10, 11):
        runs.save(TrainingRun(run_id=f"tr_{i:04d}", status=TrainingRunStatus.QUEUED, dataset_id="ds_0001",
                              created_at=T0))
    seen, cursor = [], None
    while True:
        page = runs.page(cursor=cursor, limit=2)
        assert len(page.items) <= 2
        seen += [r.run_id for r in page.items]
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert seen == ["tr_0011", "tr_0010", "tr_0003", "tr_0002", "tr_0001"]
    asc = runs.page(descending=False, limit=3)
    assert [r.run_id for r in asc.items] == ["tr_0001", "tr_0002", "tr_0003"] and asc.next_cursor is not None
    assert [r.run_id for r in runs.page(descending=False, cursor=asc.next_cursor).items] == ["tr_0010", "tr_0011"]
    assert runs.page(limit=5).next_cursor is None
    # run progress survives a write and a read
    run = runs.get("tr_0011")
    run.progress.step, run.progress.step_number, run.progress.eta_seconds = TrainingStep.FRAUD, 5, 12.5
    run.progress.fit = ModelFitProgress(phase="fit", iteration=10, iterations=500, started_at=T0)
    run.failed_step = TrainingStep.FRAUD
    runs.save(run)
    assert runs.get("tr_0011") == run
    with pytest.raises(ValueError):
        runs.page(limit=0)


# --- watchlist -------------------------------------------------------------------------


def _wl(i: int) -> WatchlistEntry:
    return WatchlistEntry(entry_id=f"wl_{i:04d}", subject_type="IBAN_HASH", subject_id=f"ih_{i:032x}",
                          source="operator", created_at=T0, created_by="test")


def test_watchlist(st: Storage) -> None:
    wl = st.watchlist
    for i in range(1, 6):
        wl.add(_wl(i))
    with pytest.raises(StorageConflict):
        wl.add(_wl(1))
    removed = wl.remove("wl_0002", at=T0 + timedelta(hours=1), by="admin")
    assert removed.removed_by == "admin" and wl.get("wl_0002").removed_at is not None
    assert wl.remove("wl_0002", at=T0 + timedelta(hours=2), by="other").removed_by == "admin"  # already removed
    with pytest.raises(NotFound):
        wl.remove("wl_0404", at=T0, by="x")
    with pytest.raises(NotFound):
        wl.get("wl_0404")
    ids, cursor = [], None
    while True:
        page = wl.list(cursor=cursor, limit=2)
        ids += [e.entry_id for e in page.items]
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert ids == ["wl_0001", "wl_0003", "wl_0004", "wl_0005"]
    assert len(wl.list(include_removed=True).items) == 5


# --- audit -----------------------------------------------------------------------------


def _ev(i: int, prev: str | None) -> AuditEvent:
    return AuditEvent(event_id=f"au_{i}", at=T0 + timedelta(minutes=i), actor="test", action="mode",
                      detail={"i": i}, prev_hash=prev, hash=f"h{i}")


def test_audit_append_only_chain(opener) -> None:  # noqa: ANN001
    st = opener()
    au = st.audit
    assert au.last() is None
    with pytest.raises(StorageConflict):
        au.append(_ev(0, "not-empty"))
    prev = None
    for i in range(5):
        au.append(_ev(i, prev))
        prev = f"h{i}"
    with pytest.raises(StorageConflict):  # prev_hash of a record that is not the last
        au.append(_ev(9, "h1"))
    assert opener().audit.last() == _ev(4, "h3")
    got, cursor = [], None
    while True:
        page = au.list(cursor=cursor, limit=2)
        got += [e.event_id for e in page.items]
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert got == [f"au_{i}" for i in range(5)]
    assert [e.event_id for e in au.list(since=T0 + timedelta(minutes=3)).items] == ["au_3", "au_4"]
    assert [e.event_id for e in au.list(until=T0 + timedelta(minutes=1)).items] == ["au_0"]


# --- migration (ti storage migrate) ----------------------------------------------------


def test_copy_from_fixture_files_is_repeatable(opener, tmp_path: Path) -> None:  # noqa: ANN001
    src_root = tmp_path / "src"
    shutil.copytree(FIX, src_root)
    src = open_files(src_root)
    src.state.set("service_mode", {"mode": "SHADOW"})
    dst = opener()
    first = copy_storage(src, dst)
    assert first["registry"] == len(src.registry.load().entries) and first["decision_configs"] == 1
    assert first["decisions"] == len(fixture_records()) and first["training_runs"] == 1 and first["state"] == 1
    assert dst.registry.load() == src.registry.load()
    assert dst.decision_configs.get("dc-0001") == src.decision_configs.get("dc-0001")
    assert [r.decision_id for r in dst.decisions.query(limit=100).items] == [r.decision_id for r in fixture_records()]
    again = copy_storage(src, dst)
    assert again["decision_configs"] == 0 and again["training_runs"] == 0 and again["state"] == 0
    assert isinstance(again["registry"], str)
    assert len(dst.decisions.query(limit=100).items) == len(fixture_records())  # no duplicates


# --- file format does not change -------------------------------------------------------


def test_file_formats_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "data"
    shutil.copytree(FIX, root)
    before = {p: p.read_bytes() for p in [paths.registry_path(root), paths.decision_config_path("dc-0001", root)]}
    st = open_files(root)
    with st.registry.transaction():
        pass  # reading and writing without changes gives the same file
    assert paths.registry_path(root).read_bytes() == before[paths.registry_path(root)]
    rec = _rec(fixture_records()[0], 1, day=1)
    st.decisions.append([rec])
    day_file = paths.decision_log_dir(root) / f"{rec.created_at.date().isoformat()}.jsonl"
    assert json.loads(day_file.read_text().splitlines()[-1])["decision_id"] == "dec_001"
    run = TrainingRun(run_id="tr_0002", status=TrainingRunStatus.QUEUED, dataset_id="ds_0001", created_at=T0)
    st.training_runs.save(run)
    assert paths.training_run_path("tr_0002", root).exists()


# --- review findings -------------------------------------------------------------------


def test_training_run_create_is_exclusive(st: Storage) -> None:
    """Two processes took the same next_id and overwrote each other's run (save replaces)."""
    run = TrainingRun(run_id="tr_0001", status=TrainingRunStatus.QUEUED, dataset_id="ds_0001", created_at=T0)
    st.training_runs.create(run)
    with pytest.raises(StorageConflict):
        st.training_runs.create(run.model_copy(update={"dataset_id": "ds_0002"}))
    assert st.training_runs.get("tr_0001").dataset_id == "ds_0001"


def test_audit_float_survives_roundtrip(opener) -> None:  # noqa: ANN001
    """jsonb stores 1e16 as an integer: the hash of a record with such a float did not match when checking the chain."""
    from ti import audit

    st = opener()
    log = audit.AuditLog(st.audit)
    log.record("mode", actor="test", detail={"big": 1e16, "huge": 3.5e20, "small": 0.1})
    assert audit.AuditLog(opener().audit).verify().ok


def test_torn_audit_line_is_not_a_record(tmp_path: Path) -> None:
    """A process crashed in the middle of writing an audit line: previously the next append was glued to the fragment,
    the log became unreadable and the chain broke."""
    from ti import audit

    st = open_files(tmp_path / "data")
    log = audit.AuditLog(st.audit)
    log.record("mode", actor="test", detail={"i": 1})
    path = st.audit.path  # type: ignore[attr-defined]
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"event_id": "au_torn", "at"')  # no trailing newline
    assert [e.detail["i"] for e in st.audit.list().items] == [1]
    log.record("mode", actor="test", detail={"i": 2})
    assert [e.detail["i"] for e in open_files(tmp_path / "data").audit.list().items] == [1, 2]
    assert log.verify().ok and "au_torn" not in path.read_text()


def test_migrate_hashes_open_iban_in_old_journal(opener, tmp_path: Path) -> None:  # noqa: ANN001
    """``ti storage migrate`` copied old log records with a plain IBAN as is."""
    from ti.contracts import hash_iban

    key = b"migrate-key"
    src_root = tmp_path / "src"
    shutil.copytree(FIX, src_root)
    src = open_files(src_root)
    base = fixture_records()[0]
    iban = "CY17002001280000001200527600"
    req = base.request.model_copy(update={"payment_id": "pmt_open", "creditor_iban": iban,
                                          "creditor_iban_hash": None})
    old = base.model_copy(update={"decision_id": "dec_open_iban", "payment_id": "pmt_open", "request": req,
                                  "decision": base.decision.model_copy(update={"decision_id": "dec_open_iban",
                                                                               "payment_id": "pmt_open"})})
    src.decisions.append([old])
    dst = opener()
    copy_storage(src, dst, iban_hash_key=key)
    got = dst.decisions.get("dec_open_iban")
    assert got.request.creditor_iban is None and got.request.creditor_iban_hash == hash_iban(iban, key)
    copy_storage(src, dst, iban_hash_key=key)  # a repeat creates no duplicates
    assert sum(r.decision_id == "dec_open_iban" for r in dst.decisions.query(limit=1000).items) == 1
