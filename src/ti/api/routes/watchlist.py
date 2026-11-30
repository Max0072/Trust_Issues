"""Watchlist: add an entry (data key — that is how the guard calls it — or admin), remove one (admin), list (read)."""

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
    """Entry for the response: no plain IBAN (the store does not have it either), case_id as a separate field."""
    out = e.model_dump(mode="json")
    out["case_id"] = watchlist.case_id_of(e)
    out["active"] = e.removed_at is None
    return out


@router.post("/v1/serving/watchlist")
def add_entry(body: watchlist.WatchlistAdd, svc: DataSvc, response: Response,
              x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    """One of ``account_id`` | ``iban`` (hashed on receipt) | ``iban_hash`` | ``payment_id`` |
    ``decision_id`` (the recipient IBAN hash is taken from the decision journal). Repeating an active entry → 200
    with the existing entry (``created: false``); a new one → 201."""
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
    """Entries in insertion order, paginated (``next_cursor``). The subject_type and source filters
    are applied to a page of the store, so a page may be shorter than ``limit``."""
    page = svc.storage.watchlist.list(include_removed=include_removed, cursor=cursor, limit=limit)
    items = [e for e in page.items
             if (subject_type is None or e.subject_type == subject_type) and (source is None or e.source == source)]
    return {"items": [entry_view(e) for e in items], "next_cursor": page.next_cursor}
