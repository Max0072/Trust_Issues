"""Shared by the implementations: file locks, atomic writes, the decision-journal filter."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ti.contracts import (
    DECISION_LOG_SCHEMA_VERSION,
    MAX_PAGE_LIMIT,
    DecisionLogQuery,
    DecisionRecord,
    check_schema_version,
)

_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_HELD = threading.local()


def _thread_lock(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = _THREAD_LOCKS[key] = threading.RLock()
        return lock


@contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    """Thread and process lock (fcntl.flock on ``lock_path``); re-entrant within a thread."""
    lock_path = Path(lock_path)
    key = os.path.abspath(lock_path)
    held: dict[str, int] = getattr(_HELD, "d", None) or {}
    _HELD.d = held
    with _thread_lock(key):
        if held.get(key):
            held[key] += 1
            try:
                yield
            finally:
                held[key] -= 1
            return
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held[key] = 1
            try:
                yield
            finally:
                held[key] = 0
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Temporary file in the same folder → fsync → os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def check_limit(limit: int) -> int:
    if not 1 <= int(limit) <= MAX_PAGE_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE_LIMIT}")
    return int(limit)


def parse_decision_line(line: str, where: str) -> DecisionRecord:
    raw = json.loads(line)
    check_schema_version(raw.get("schema_version"), DECISION_LOG_SCHEMA_VERSION, f"decision_log {where}")
    return DecisionRecord.model_validate(raw)


def record_matches(r: DecisionRecord, q: DecisionLogQuery) -> bool:
    """DecisionLogQuery filters for implementations without SQL."""
    checks: list[tuple[Any, Any]] = [
        (q.event_type, r.event_type),
        (q.decision, r.decision.decision),
        (q.applied_action, r.decision.applied_action),
        (q.mode, r.decision.mode),
        (q.customer_id, r.request.customer_id),
        (q.payment_id, r.payment_id),
        (q.segment, r.segment),
        (q.degraded, r.degraded),
    ]
    if any(want is not None and want != got for want, got in checks):
        return False
    if q.since is not None and r.created_at < q.since:
        return False
    if q.until is not None and r.created_at >= q.until:
        return False
    return True
