"""Audit log on top of ``AuditStore``: hash chain, filtered listing, chain verification."""

from __future__ import annotations

import base64
import contextvars
import hashlib
import json
import logging
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator

from pydantic import BaseModel

from ti.contracts import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT, AuditEvent, AuditStore, Page, StorageConflict

log = logging.getLogger("ti.audit")

GENESIS = None
"""prev_hash of the first record."""

ROLES = ("read", "data", "admin", "system")

ACTION_ROLE: dict[str, str] = {
    "decision": "data",
    "upload": "data",
    "commit": "data",
    "labels": "data",
    "watchlist": "data",
}
"""Default role when the caller key's role is unknown (CLI, a route without :func:`caller`): the lowest
key that can perform the action. All other actions — ``admin``."""

DETAIL_MAX_STR = 200
"""Strings in ``detail`` are truncated: the audit gets short parameters, not texts."""


class AuditUnavailable(Exception):
    """Writing to the audit log failed. For an administrative action the action is rejected (HTTP 503)."""


# ---------------------------------------------------------------------------
# Who: key role and X-Actor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Caller:
    role: str
    """read | data | admin (role of the X-API-Key key) or system."""
    name: str | None = None
    """The X-Actor header (optional)."""


CALLER: contextvars.ContextVar[Caller | None] = contextvars.ContextVar("ti_audit_caller", default=None)
"""Who is making the current request. Set by the assembly layer (the route) via :func:`caller`; audit records
in this context take the role and name from here."""


@contextmanager
def caller(role: str, name: str | None = None) -> Iterator[Caller]:
    c = Caller(role=role, name=(name or None) and name[:100])
    token = CALLER.set(c)
    try:
        yield c
    finally:
        CALLER.reset(token)


_ANONYMOUS_NAMES = {"", "api"}
"""Default name used by routes (``deps.actor`` without X-Actor) — same as no name."""


def actor_string(action: str, name: str | None = None, role: str | None = None) -> str:
    """``<role>`` or ``<role>:<name>``. Role: explicit → :data:`CALLER` context → :data:`ACTION_ROLE`."""
    ctx = CALLER.get()
    if role is None:
        role = ctx.role if ctx is not None else ("system" if name == "system" else ACTION_ROLE.get(action, "admin"))
    if ctx is not None and ctx.name:
        name = ctx.name
    if name is None or name in _ANONYMOUS_NAMES or name == role:
        return role
    return f"{role}:{name[:100]}"


# ---------------------------------------------------------------------------
# Record hash
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """A JSON value that survives a round trip (file, jsonb) unchanged: strings truncated, everything else str."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        # jsonb (Postgres) stores a number as numeric: 1e+16 comes back as the integer 10000000000000000, and the record hash
        # would not match. From 1e16 Python prints floats in exponent form — such (always integral) values are written as int
        return int(value) if abs(value) >= 1e16 else value
    if isinstance(value, str):
        return value[:DETAIL_MAX_STR]
    if isinstance(value, dict):
        return {str(k)[:DETAIL_MAX_STR]: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [_jsonable(v) for v in items]
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, BaseModel):
        return _jsonable(value.model_dump(mode="json"))
    return str(value)[:DETAIL_MAX_STR]


def _canonical(event: AuditEvent) -> bytes:
    body = event.model_dump(mode="json", exclude={"hash"})
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def event_hash(event: AuditEvent) -> str:
    """sha256 of the canonical JSON of the record without the ``hash`` field (including ``prev_hash``)."""
    return hashlib.sha256(_canonical(event)).hexdigest()


def build_event(
    action: str,
    *,
    actor: str,
    prev_hash: str | None,
    subject: str | None = None,
    detail: dict[str, Any] | None = None,
    at: datetime | None = None,
    event_id: str | None = None,
) -> AuditEvent:
    at = (at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ev = AuditEvent(
        event_id=event_id or f"au_{uuid.uuid4().hex[:20]}",
        at=at,
        actor=actor[:200],
        action=action,
        subject=None if subject is None else str(subject)[:DETAIL_MAX_STR],
        detail=_jsonable(detail or {}),
        prev_hash=prev_hash,
        hash="",
    )
    # time as after a JSON round trip (microseconds, UTC)
    ev = AuditEvent.model_validate_json(ev.model_dump_json())
    return ev.model_copy(update={"hash": event_hash(ev)})


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------


class VerifyProblem(BaseModel):
    index: int
    """Record number from 0 in log order."""
    event_id: str
    at: datetime
    reason: str
    """hash_mismatch — the record was changed; broken_link — prev_hash differs from the previous hash (a record was deleted or inserted)."""
    expected: str | None = None
    found: str | None = None


class VerifyResult(BaseModel):
    ok: bool
    checked: int
    last_hash: str | None = None
    first_bad: VerifyProblem | None = None


def _encode_cursor(store_cursor: str | None, skip: int) -> str:
    raw = json.dumps({"c": store_cursor, "s": skip}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: str) -> tuple[str | None, int]:
    try:
        pad = "=" * (-len(cursor) % 4)
        raw = json.loads(base64.urlsafe_b64decode(cursor + pad))
        skip = int(raw["s"])
        if skip < 0:
            raise ValueError
        return raw["c"], skip
    except Exception:  # noqa: BLE001
        raise ValueError("invalid cursor") from None


class AuditLog:
    """Append-only log. Each record contains ``prev_hash`` = ``hash`` of the previous one;
    the storage checks the link on write (StorageConflict), and the write is retried with the new chain end."""

    RETRIES = 5
    SCAN_PAGE = 500

    def __init__(self, store: AuditStore) -> None:
        self.store = store
        self._lock = threading.Lock()

    def ready(self) -> None:
        """The audit storage responds (a check before an action whose result is written afterwards)."""
        try:
            self.store.last()
        except Exception as exc:  # noqa: BLE001
            raise AuditUnavailable(f"audit unavailable: {type(exc).__name__}: {exc}") from exc

    def record(
        self,
        action: str,
        *,
        actor: str,
        subject: str | None = None,
        detail: dict[str, Any] | None = None,
        at: datetime | None = None,
    ) -> AuditEvent:
        """Append a record. Failed (storage unavailable, chain busy for longer than RETRIES attempts) →
        :class:`AuditUnavailable`."""
        try:
            with self._lock:
                for _ in range(self.RETRIES):
                    last = self.store.last()
                    ev = build_event(action, actor=actor, subject=subject, detail=detail, at=at,
                                     prev_hash=last.hash if last is not None else GENESIS)
                    try:
                        self.store.append(ev)
                        return ev
                    except StorageConflict:  # another process appended a record between last() and append()
                        continue
        except AuditUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AuditUnavailable(f"audit write failed: {type(exc).__name__}: {exc}") from exc
        raise AuditUnavailable(f"audit write failed: chain busy ({self.RETRIES} attempts)")

    def iter_all(self, *, since: datetime | None = None, until: datetime | None = None) -> Iterator[AuditEvent]:
        cursor: str | None = None
        while True:
            page = self.store.list(since=since, until=until, cursor=cursor, limit=self.SCAN_PAGE)
            yield from page.items
            if page.next_cursor is None:
                return
            cursor = page.next_cursor

    def query(
        self,
        *,
        action: str | None = None,
        subject: str | None = None,
        actor: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> Page[AuditEvent]:
        """Records in log order. ``action``/``subject`` — exact match, ``actor`` — role or
        ``role:name`` (prefix match); since <= at < until. The cursor is opaque."""
        if not 1 <= limit <= MAX_PAGE_LIMIT:
            raise ValueError(f"limit: 1..{MAX_PAGE_LIMIT}")
        store_cursor, skip = _decode_cursor(cursor) if cursor else (None, 0)

        def ok(ev: AuditEvent) -> bool:
            return ((action is None or ev.action == action) and (subject is None or ev.subject == subject)
                    and (actor is None or ev.actor == actor or ev.actor.startswith(actor + ":")))

        out: list[AuditEvent] = []
        while True:
            page = self.store.list(since=since, until=until, cursor=store_cursor, limit=self.SCAN_PAGE)
            items = page.items
            for i in range(skip, len(items)):
                if ok(items[i]):
                    out.append(items[i])
                    if len(out) == limit:
                        more = i + 1 < len(items) or page.next_cursor is not None
                        nxt = (_encode_cursor(store_cursor, i + 1) if i + 1 < len(items)
                               else _encode_cursor(page.next_cursor, 0) if page.next_cursor is not None else None)
                        return Page[AuditEvent](items=out, next_cursor=nxt if more else None)
            if page.next_cursor is None:
                return Page[AuditEvent](items=out, next_cursor=None)
            store_cursor, skip = page.next_cursor, 0

    def verify(self) -> VerifyResult:
        """Recompute the chain from the start. The first corrupted record is in ``first_bad``."""
        prev: str | None = GENESIS
        n = 0
        for i, ev in enumerate(self.iter_all()):
            n = i + 1
            if ev.prev_hash != prev:
                return VerifyResult(ok=False, checked=n, last_hash=prev, first_bad=VerifyProblem(
                    index=i, event_id=ev.event_id, at=ev.at, reason="broken_link", expected=prev, found=ev.prev_hash))
            h = event_hash(ev)
            if h != ev.hash:
                return VerifyResult(ok=False, checked=n, last_hash=prev, first_bad=VerifyProblem(
                    index=i, event_id=ev.event_id, at=ev.at, reason="hash_mismatch", expected=h, found=ev.hash))
            prev = ev.hash
        return VerifyResult(ok=True, checked=n, last_hash=prev)
