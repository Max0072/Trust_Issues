"""Watchlist: внести (ключ данных — так ходит guard — или администратора), снять (администратор), список (чтение)."""

from __future__ import annotations

import re
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Response

from ti import watchlist
from ti.api.deps import AdminSvc, ApiError, DataSvc, ReadSvc, actor, check_id
from ti.contracts import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT, WatchlistEntry

router = APIRouter(tags=["serving-watchlist"])

ENTRY_ID = re.compile(r"^wl_[0-9a-f]{8,40}$")


def entry_view(e: WatchlistEntry) -> dict[str, Any]:
    """Запись для ответа: без открытого IBAN (его и нет в хранилище), case_id — отдельным полем."""
    out = e.model_dump(mode="json")
    out["case_id"] = watchlist.case_id_of(e)
    out["active"] = e.removed_at is None
    return out


@router.post("/v1/serving/watchlist")
def add_entry(body: watchlist.WatchlistAdd, svc: DataSvc, response: Response,
              x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    """Один из ``account_id`` | ``iban`` (хешируется при приёме) | ``iban_hash`` | ``payment_id`` |
    ``decision_id`` (хеш IBAN получателя — из журнала решений). Повтор действующей записи → 200
    с прежней записью (``created: false``); новая — 201."""
    try:
        res = watchlist.add(svc.storage.watchlist, body, iban_hash_key=svc.settings.iban_hash_key,
                            journal=svc.storage.decisions, actor=actor(x_actor, body.source))
    except watchlist.WatchlistError as exc:
        raise ApiError(exc.status, "not_found" if exc.status == 404 else "bad_request", str(exc)) from None
    svc.watchlist.invalidate()
    response.status_code = 201 if res.created else 200
    return {"entry": entry_view(res.entry), "created": res.created}


@router.delete("/v1/serving/watchlist/{entry_id}")
def remove_entry(entry_id: str, svc: AdminSvc,
                 x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    check_id(entry_id, ENTRY_ID, "entry_id")
    e = watchlist.remove(svc.storage.watchlist, entry_id, actor=actor(x_actor))
    svc.watchlist.invalidate()
    return {"entry": entry_view(e)}


@router.get("/v1/serving/watchlist")
def list_entries(
    svc: ReadSvc,
    include_removed: bool = False,
    subject_type: Annotated[str | None, Query(pattern="^(IBAN_HASH|ACCOUNT)$")] = None,
    source: str | None = None,
    cursor: str | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)] = DEFAULT_PAGE_LIMIT,
) -> dict[str, Any]:
    """Записи в порядке добавления, постранично (``next_cursor``). Фильтры subject_type и source
    применяются к странице хранилища, поэтому страница может быть короче ``limit``."""
    page = svc.storage.watchlist.list(include_removed=include_removed, cursor=cursor, limit=limit)
    items = [e for e in page.items
             if (subject_type is None or e.subject_type == subject_type) and (source is None or e.source == source)]
    return {"items": [entry_view(e) for e in items], "next_cursor": page.next_cursor}
