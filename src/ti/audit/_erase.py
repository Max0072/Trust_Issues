"""Удаление по запросу субъекта: сбор идентификаторов, план (dry_run), запись в аудит, исполнение.

Модуль не знает, где лежат данные. Слой сборки передаёт список :class:`Eraser` — по одному на
владельца данных (сырое хранилище и версии датасета, таблицы признаков, журнал решений, …);
каждый умеет найти связанные идентификаторы и удалить или обезличить субъекта у себя.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, Mapping

from pydantic import BaseModel, Field

from ti.audit._scrub import Pseudonymizer, Scrubber, SubjectIds


class OwnerResult(BaseModel):
    """Итог одного владельца данных (или план при dry_run)."""

    owner: str
    files: int = 0
    """Файлов или записей хранилища изменено (будет изменено)."""
    rows_deleted: int = 0
    records_pseudonymized: int = 0
    values_pseudonymized: int = 0
    affected: dict[str, list[str]] = Field(default_factory=dict)
    """Затронутые объекты по видам: datasets, feature_tables, models, uploads … (без персональных данных)."""
    notes: list[str] = Field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.files or self.rows_deleted or self.records_pseudonymized or self.values_pseudonymized)


@dataclass
class ErasureContext:
    """Что получает владелец данных: идентификаторы, обезличивание, режим. ``affected`` — общий для всех
    владельцев по порядку списка (датасеты, затронутые первым, нужны реестру для отметок)."""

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
    """«Удалить субъекта» у одного владельца данных."""

    owner: str
    erase: EraseFn
    """dry_run → только посчитать; иначе удалить/обезличить и вернуть то же, что посчитано."""
    discover: Discover | None = None
    """Связанные идентификаторы субъекта у этого владельца (категория → значения)."""


class ErasureReport(BaseModel):
    erasure_id: str | None
    """None — dry_run."""
    subject: str
    """Псевдоним customer_id (необратимый)."""
    dry_run: bool
    changed: bool
    already_erased: bool = False
    """Повторный запрос: менять уже нечего, возвращена прежняя запись."""
    at: datetime
    identifiers: dict[str, int]
    """Сколько идентификаторов субъекта найдено по категориям (сами значения не возвращаются)."""
    owners: list[OwnerResult]
    affected: dict[str, list[str]] = Field(default_factory=dict)
    previous: list[str] = Field(default_factory=list)
    """Прежние erasure_id этого субъекта."""
    resumed: bool = False
    """Продолжение прерванного удаления: идентификаторы взяты из сохранённого списка, erasure_id — прежний."""

    def summary(self) -> dict[str, object]:
        """Краткие параметры для аудита (без персональных данных)."""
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
    """Идентификаторы субъекта: обход владельцев, пока находится новое (счёт → его проводки → …)."""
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
    """Удалить субъекта у всех владельцев.

    1. Идентификаторы: ``ids`` (сохранённые прерванным удалением) или :func:`discover_ids`;
       план — каждый владелец в режиме dry_run.
    2. ``dry_run`` → план, ничего не меняется.
    3. Менять нечего, субъект уже удалялся (``previous(subject)``) и это не продолжение → прежний
       erasure_id, ``already_erased``; аудит не пишется (повтор идемпотентен).
    4. ``persist(erasure_id, ids)`` — сохранить список идентификаторов до первого изменения: после
       сбоя посередине повтор берёт его (``ids``, ``erasure_id``), а не ищет заново — часть
       идентификаторов уже не найти (датасеты чистятся первыми).
    5. ``record(план)`` — запись в аудит до изменений; исключение отменяет удаление целиком.
    6. Исполнение у каждого владельца по порядку списка; ``finalize(ctx)`` — последний шаг слоя сборки
       (например, короткая блокировка решений: дочистить записанное за время удаления, сбросить память);
       его результаты добавляются к владельцам.
    7. ``record_done(итог)`` — итог в аудит.
    """
    if not customer_id:
        raise ValueError("пустой customer_id")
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
