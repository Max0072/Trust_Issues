"""Журнал аудита поверх ``AuditStore``: цепочка хешей, выборка с фильтрами, проверка цепочки."""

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
"""prev_hash первой записи."""

ROLES = ("read", "data", "admin", "system")

ACTION_ROLE: dict[str, str] = {
    "decision": "data",
    "upload": "data",
    "commit": "data",
    "labels": "data",
    "watchlist": "data",
}
"""Роль по умолчанию, если роль ключа вызывающего неизвестна (CLI, маршрут без :func:`caller`): младший
ключ, которым действие можно выполнить. Остальные действия — ``admin``."""

DETAIL_MAX_STR = 200
"""Строки в ``detail`` обрезаются: в аудит идут краткие параметры, а не тексты."""


class AuditUnavailable(Exception):
    """Запись в аудит не удалась. Для административного действия — действие отклоняется (HTTP 503)."""


# ---------------------------------------------------------------------------
# Кто: роль ключа и X-Actor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Caller:
    role: str
    """read | data | admin (роль ключа X-API-Key) или system."""
    name: str | None = None
    """Заголовок X-Actor (необязательный)."""


CALLER: contextvars.ContextVar[Caller | None] = contextvars.ContextVar("ti_audit_caller", default=None)
"""Кто выполняет текущий запрос. Ставит слой сборки (маршрут) через :func:`caller`; записи аудита
в этом контексте берут роль и имя отсюда."""


@contextmanager
def caller(role: str, name: str | None = None) -> Iterator[Caller]:
    c = Caller(role=role, name=(name or None) and name[:100])
    token = CALLER.set(c)
    try:
        yield c
    finally:
        CALLER.reset(token)


_ANONYMOUS_NAMES = {"", "api"}
"""Имя по умолчанию маршрутов (``deps.actor`` без X-Actor) — то же, что имени нет."""


def actor_string(action: str, name: str | None = None, role: str | None = None) -> str:
    """``<роль>`` или ``<роль>:<имя>``. Роль: явная → контекст :data:`CALLER` → :data:`ACTION_ROLE`."""
    ctx = CALLER.get()
    if role is None:
        role = ctx.role if ctx is not None else ("system" if name == "system" else ACTION_ROLE.get(action, "admin"))
    if ctx is not None and ctx.name:
        name = ctx.name
    if name is None or name in _ANONYMOUS_NAMES or name == role:
        return role
    return f"{role}:{name[:100]}"


# ---------------------------------------------------------------------------
# Хеш записи
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """JSON-значение без потерь при круговом пути (файл, jsonb): строки обрезаны, прочее — str."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        # jsonb (Postgres) хранит число как numeric: 1e+16 вернётся целым 10000000000000000, и хеш записи
        # не сошёлся бы. От 1e16 Python печатает float в экспоненте — такие (всегда целые) значения пишем int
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
    """sha256 канонического JSON записи без поля ``hash`` (включая ``prev_hash``)."""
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
    # время — как после кругового пути через JSON (микросекунды, UTC)
    ev = AuditEvent.model_validate_json(ev.model_dump_json())
    return ev.model_copy(update={"hash": event_hash(ev)})


# ---------------------------------------------------------------------------
# Журнал
# ---------------------------------------------------------------------------


class VerifyProblem(BaseModel):
    index: int
    """Номер записи с 0 в порядке журнала."""
    event_id: str
    at: datetime
    reason: str
    """hash_mismatch — запись изменена; broken_link — prev_hash не равен hash предыдущей (удалена или вставлена запись)."""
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
        raise ValueError("некорректный cursor") from None


class AuditLog:
    """Журнал только на добавление. Каждая запись содержит ``prev_hash`` = ``hash`` предыдущей;
    хранилище проверяет связку при записи (StorageConflict), запись повторяется с новым концом цепочки."""

    RETRIES = 5
    SCAN_PAGE = 500

    def __init__(self, store: AuditStore) -> None:
        self.store = store
        self._lock = threading.Lock()

    def ready(self) -> None:
        """Хранилище аудита отвечает (проверка перед действием, результат которого пишется после)."""
        try:
            self.store.last()
        except Exception as exc:  # noqa: BLE001
            raise AuditUnavailable(f"аудит недоступен: {type(exc).__name__}: {exc}") from exc

    def record(
        self,
        action: str,
        *,
        actor: str,
        subject: str | None = None,
        detail: dict[str, Any] | None = None,
        at: datetime | None = None,
    ) -> AuditEvent:
        """Дописать запись. Не удалось (хранилище недоступно, цепочка занята дольше RETRIES попыток) →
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
                    except StorageConflict:  # другой процесс дописал запись между last() и append()
                        continue
        except AuditUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AuditUnavailable(f"запись аудита не удалась: {type(exc).__name__}: {exc}") from exc
        raise AuditUnavailable(f"запись аудита не удалась: цепочка занята ({self.RETRIES} попыток)")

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
        """Записи в порядке журнала. ``action``/``subject`` — точное совпадение, ``actor`` — роль или
        ``роль:имя`` (совпадение с началом); since <= at < until. Курсор непрозрачен."""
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
        """Пересчитать цепочку с начала. Первая повреждённая запись — в ``first_bad``."""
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
