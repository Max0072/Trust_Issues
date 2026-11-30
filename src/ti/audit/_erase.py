"""Erasure at the subject's request: identifier discovery, plan (dry_run), audit record, execution.

The module does not know where data lives. The assembly layer passes a list of :class:`Eraser` — one
per data owner (raw storage and dataset versions, feature tables, decision log, …); each can find
related identifiers and delete or pseudonymize the subject in its own data.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, Mapping

from pydantic import BaseModel, Field

from ti.audit._scrub import Pseudonymizer, Scrubber, SubjectIds


class OwnerResult(BaseModel):
    """Result for one data owner (or the plan under dry_run)."""

    owner: str
    files: int = 0
    """Files or store records changed (to be changed)."""
    rows_deleted: int = 0
    records_pseudonymized: int = 0
    values_pseudonymized: int = 0
    affected: dict[str, list[str]] = Field(default_factory=dict)
    """Affected objects by kind: datasets, feature_tables, models, uploads … (no personal data)."""
    notes: list[str] = Field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.files or self.rows_deleted or self.records_pseudonymized or self.values_pseudonymized)


@dataclass
class ErasureContext:
    """What a data owner receives: identifiers, pseudonymization, mode. ``affected`` is shared by all
    owners in list order (datasets affected by the first owner are needed by the registry for marks)."""

    ids: SubjectIds
    pseudonymize: Pseudonymizer
    scrub: Scrubber
    dry_run: bool
    erasure_id: str | None
    subject: str
    affected: dict[str, set[str]] = field(default_factory=dict)

    def mark(self, kind: str, values: Iterable[str]) -> None:
        self.affected.setdefault(kind, set()).update(values)


Discover = Callable[[SubjectIds], Mapping[str, Iterable[str]]]
EraseFn = Callable[[ErasureContext], OwnerResult]


@dataclass
class Eraser:
    """'Erase the subject' at one data owner."""

    owner: str
    erase: EraseFn
    """dry_run → only count; otherwise delete/pseudonymize and return the same as was counted."""
    discover: Discover | None = None
    """The subject's related identifiers at this owner (category → values)."""


class ErasureReport(BaseModel):
    erasure_id: str | None
    """None means dry_run."""
    subject: str
    """Pseudonym of customer_id (irreversible)."""
    dry_run: bool
    changed: bool
    already_erased: bool = False
    """Repeated request: nothing left to change, the earlier record is returned."""
    at: datetime
    identifiers: dict[str, int]
    """How many of the subject's identifiers were found per category (values are not returned)."""
    owners: list[OwnerResult]
    affected: dict[str, list[str]] = Field(default_factory=dict)
    previous: list[str] = Field(default_factory=list)
    """Earlier erasure_id values for this subject."""
    resumed: bool = False
    """Resumption of an interrupted erasure: identifiers come from the saved list, erasure_id is the earlier one."""

    def summary(self) -> dict[str, object]:
        """Short parameters for the audit (no personal data)."""
        return {
            "erasure_id": self.erasure_id,
            "identifiers": self.identifiers,
            "owners": {o.owner: {"files": o.files, "rows_deleted": o.rows_deleted,
                                 "records_pseudonymized": o.records_pseudonymized,
                                 "values_pseudonymized": o.values_pseudonymized} for o in self.owners if o.changed},
            "affected": self.affected,
        }


MAX_DISCOVERY_ROUNDS = 5


def discover_ids(customer_id: str, erasers: Iterable[Eraser]) -> SubjectIds:
    """The subject's identifiers: walk the owners while new ones turn up (account → its postings → …)."""
    ids = SubjectIds(customer_id=customer_id)
    finders = [e.discover for e in erasers if e.discover is not None]
    for _ in range(MAX_DISCOVERY_ROUNDS):
        added = 0
        for find in finders:
            for cat, values in find(ids).items():
                added += ids.add(cat, values)
        if not added:
            break
    return ids


def _run(erasers: list[Eraser], ctx: ErasureContext) -> list[OwnerResult]:
    out = []
    for e in erasers:
        r = e.erase(ctx)
        r.owner = r.owner or e.owner
        for kind, values in r.affected.items():
            ctx.mark(kind, values)
        out.append(r)
    return out


Finalize = Callable[[ErasureContext], list[OwnerResult]]


def _merge(results: list[OwnerResult], extra: list[OwnerResult]) -> list[OwnerResult]:
    by_owner = {r.owner: r for r in results}
    for e in extra:
        r = by_owner.get(e.owner)
        if r is None:
            results.append(e)
            by_owner[e.owner] = e
            continue
        r.files += e.files
        r.rows_deleted += e.rows_deleted
        r.records_pseudonymized += e.records_pseudonymized
        r.values_pseudonymized += e.values_pseudonymized
        for k, v in e.affected.items():
            r.affected[k] = sorted(set(r.affected.get(k, [])) | set(v))
        r.notes += e.notes
    return results


def erase_subject(
    customer_id: str,
    erasers: Iterable[Eraser],
    *,
    pseudonymize: Pseudonymizer,
    dry_run: bool = False,
    record: Callable[[ErasureReport], object] | None = None,
    previous: Callable[[str], list[str]] | None = None,
    now: datetime | None = None,
    ids: SubjectIds | None = None,
    erasure_id: str | None = None,
    persist: Callable[[str, SubjectIds], object] | None = None,
    finalize: Finalize | None = None,
    record_done: Callable[[ErasureReport], object] | None = None,
) -> ErasureReport:
    """Erase the subject at all owners.

    1. Identifiers: ``ids`` (saved by an interrupted erasure) or :func:`discover_ids`;
       the plan is every owner in dry_run mode.
    2. ``dry_run`` → the plan, nothing changes.
    3. Nothing to change, the subject was already erased (``previous(subject)``) and this is not a
       resumption → the earlier erasure_id, ``already_erased``; no audit is written (the repeat is
       idempotent).
    4. ``persist(erasure_id, ids)`` — save the identifier list before the first change: after a
       failure midway, the retry takes it (``ids``, ``erasure_id``) instead of searching again — some
       identifiers can no longer be found (datasets are cleaned first).
    5. ``record(plan)`` — audit record before changes; an exception cancels the whole erasure.
    6. Execution at each owner in list order; ``finalize(ctx)`` is the assembly layer's last step
       (e.g. a short lock on decisions: clean up what was written during erasure, reset memory);
       its results are added to the owners.
    7. ``record_done(result)`` — the result goes to the audit.
    """
    if not customer_id:
        raise ValueError("empty customer_id")
    erasers = list(erasers)
    subject = pseudonymize(customer_id)
    at = now or datetime.now(timezone.utc)
    resuming = ids is not None
    if ids is None:
        ids = discover_ids(customer_id, erasers)
    scrub = Scrubber(ids, pseudonymize)
    prev = previous(subject) if previous is not None else []

    def report(results: list[OwnerResult], ctx: ErasureContext, **kw: object) -> ErasureReport:
        return ErasureReport(
            erasure_id=ctx.erasure_id, subject=subject, dry_run=ctx.dry_run, at=at, identifiers=ids.counts(),
            owners=results, changed=any(r.changed for r in results), previous=prev, resumed=resuming,
            affected={k: sorted(v) for k, v in ctx.affected.items() if v}, **kw,  # type: ignore[arg-type]
        )

    plan_ctx = ErasureContext(ids=ids, pseudonymize=pseudonymize, scrub=scrub, dry_run=True, erasure_id=None,
                              subject=subject)
    plan = report(_run(erasers, plan_ctx), plan_ctx)
    if dry_run:
        return plan
    if not plan.changed and prev and not resuming:
        return plan.model_copy(update={"erasure_id": prev[-1], "dry_run": False, "already_erased": True})

    erasure_id = erasure_id or f"er_{uuid.uuid4().hex[:16]}"
    if persist is not None:
        persist(erasure_id, ids)
    if record is not None:
        record(plan.model_copy(update={"erasure_id": erasure_id, "dry_run": False}))
    ctx = ErasureContext(ids=ids, pseudonymize=pseudonymize, scrub=scrub, dry_run=False, erasure_id=erasure_id,
                         subject=subject)
    results = _run(erasers, ctx)
    if finalize is not None:
        extra = finalize(ctx)
        for r in extra:
            for kind, values in r.affected.items():
                ctx.mark(kind, values)
        results = _merge(results, extra)
    final = report(results, ctx)
    if record_done is not None:
        record_done(final)
    return final
