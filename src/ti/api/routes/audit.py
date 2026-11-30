"""Audit and erasure on a subject's request (admin key).

- ``GET /v1/audit`` — the journal: filters by event, object, actor, time; paginated;
- ``GET /v1/audit/verify`` — hash chain check, first corrupted record;
- ``POST /v1/serving/subjects/{customer_id}/erase`` — erase a subject (``dry_run=true`` — plan only).

A failure to write the audit record of an administrative action → 503 ``audit_unavailable`` (the handler below
applies to all routes).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import JSONResponse

from ti import audit
from ti.api.deps import AdminSvc, check_id
from ti.api.pipeline import dump, to_aware
from ti.api.routes.monitoring import clear_reference_cache
from ti.contracts import DEFAULT_PAGE_LIMIT, MAX_PAGE_LIMIT

router = APIRouter()

CUSTOMER_ID = re.compile(r"^[A-Za-z0-9_.:@-]{1,128}$")
ACTION = re.compile(r"^[a-z_]{1,40}$")


@router.get("/v1/audit", tags=["audit"])
def list_audit(
    svc: AdminSvc,
    event: Annotated[str | None, Query(description="Event: decision, commit, approve, erase …")] = None,
    subject: Annotated[str | None, Query(max_length=200, description="Object: decision_id, version, dataset_id …")] = None,
    actor: Annotated[str | None, Query(max_length=200, description="Role (admin) or role:name (admin:alice)")] = None,
    since: datetime | None = None,
    until: datetime | None = None,
    cursor: Annotated[str | None, Query(max_length=2000)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)] = DEFAULT_PAGE_LIMIT,
) -> dict[str, Any]:
    """Records in journal order (oldest first); ``next_cursor`` is the next page."""
    if event is not None:
        check_id(event, ACTION, "event")
    page = svc.audit.query(action=event, subject=subject, actor=actor,
                           since=to_aware(since) if since else None, until=to_aware(until) if until else None,
                           cursor=cursor, limit=limit)
    return {"items": [e.model_dump(mode="json") for e in page.items], "next_cursor": page.next_cursor}


@router.get("/v1/audit/verify", tags=["audit"])
def verify_audit(svc: AdminSvc) -> dict[str, Any]:
    """Recompute the chain: ``ok``, how many records were checked, ``first_bad`` — the first corrupted record."""
    return dump(svc.audit.verify())


@router.post("/v1/serving/subjects/{customer_id}/erase", tags=["serving-subjects"])
def erase_subject(
    customer_id: str,
    svc: AdminSvc,
    dry_run: bool = False,
    x_actor: Annotated[str | None, Header(alias="X-Actor")] = None,
) -> dict[str, Any]:
    """Erase a customer: rows are removed from the raw store, events and dataset versions; requests in the decision
    journal are anonymised; the online store forgets the customer; the audit gets a record without personal data.
    A repeat is idempotent (``already_erased``); an interrupted erasure is continued by a repeat using the saved
    list of identifiers (``resumed``). The audit gets the plan (before changes) and the result. Payment decisions
    do not stop during erasure. ``dry_run=true`` shows what would be affected and changes nothing."""
    check_id(customer_id, CUSTOMER_ID, "customer_id")
    with audit.caller("admin", x_actor):
        report = svc.erase_subject(customer_id, actor=x_actor or "api", dry_run=dry_run)
    if not dry_run and report.changed:
        clear_reference_cache()  # the in-memory monitoring training feature table may have contained the subject
    return dump(report)


async def _audit_unavailable(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": "audit_unavailable",
                                                  "message": f"action rejected: {exc}"})


EXCEPTION_HANDLERS = {audit.AuditUnavailable: _audit_unavailable}

