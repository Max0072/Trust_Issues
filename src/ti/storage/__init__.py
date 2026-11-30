"""Service storages behind the ``ti.contracts.storage`` interfaces: ``files`` and ``postgres`` implementations.

The assembly layer chooses (``ti.api.pipeline.storage``): with ``TI_DATABASE_URL`` set — Postgres,
otherwise files in TI_DATA_DIR (the existing format). Modules receive individual storages from
:class:`Storage` as arguments and do not know which implementation is behind them.

Imports only ti.contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from ti.contracts import (
    AuditStore,
    DecisionConfigStore,
    DecisionLogStore,
    NotFound,
    RegistryStore,
    ServiceStateStore,
    TrainingRunStore,
    WatchlistStore,
    redact_payment_request,
)

__all__ = ["Storage", "open_files", "open_postgres", "open_storage", "copy_storage"]


@dataclass
class Storage:
    """The set of storages of one process."""

    kind: Literal["files", "postgres"]
    state: ServiceStateStore
    registry: RegistryStore
    decision_configs: DecisionConfigStore
    decisions: DecisionLogStore
    training_runs: TrainingRunStore
    watchlist: WatchlistStore
    audit: AuditStore
    _close: Callable[[], None] = field(default=lambda: None, repr=False)

    def close(self) -> None:
        self._close()


def open_files(data_root: Path) -> Storage:
    from ti.storage import files as f

    root = Path(data_root)
    return Storage(
        kind="files",
        state=f.FileServiceState(root),
        registry=f.FileRegistryStore(root),
        decision_configs=f.FileDecisionConfigStore(root),
        decisions=f.FileDecisionLog(root),
        training_runs=f.FileTrainingRuns(root),
        watchlist=f.FileWatchlist(root),
        audit=f.FileAudit(root),
    )


def open_postgres(database_url: str, *, schema: str | None = None) -> Storage:
    """Connection pool + schema migrations on open."""
    from ti.storage import postgres as pg

    db = pg.PostgresDatabase(database_url, schema=schema)
    return Storage(
        kind="postgres",
        state=pg.PgServiceState(db),
        registry=pg.PgRegistryStore(db),
        decision_configs=pg.PgDecisionConfigStore(db),
        decisions=pg.PgDecisionLog(db),
        training_runs=pg.PgTrainingRuns(db),
        watchlist=pg.PgWatchlist(db),
        audit=pg.PgAudit(db),
        _close=db.close,
    )


def open_storage(data_root: Path, database_url: str | None = None, *, schema: str | None = None) -> Storage:
    """``database_url`` set → Postgres, otherwise files in ``data_root``."""
    return open_postgres(database_url, schema=schema) if database_url else open_files(data_root)


def copy_storage(src: Storage, dst: Storage, *, iban_hash_key: bytes | None = None) -> dict[str, Any]:
    """Move data ``src`` → ``dst`` (``ti storage migrate``: files → Postgres). Repeatable:
    only what is not yet in ``dst`` is moved; the registry and the audit log only into an empty ``dst``.
    With ``iban_hash_key``, decision-journal records are moved without plain IBANs and supplier bank details
    (old journal files contain them): ``redact_payment_request`` with the same key as the service;
    the result is deterministic, so repeating the migration does not duplicate records.
    Returns the number of moved records per storage (or the reason it was skipped)."""
    out: dict[str, Any] = {}

    def clean(records: list[Any]) -> list[Any]:
        if iban_hash_key is None:
            return records
        return [r.model_copy(update={"request": redact_payment_request(r.request, iban_hash_key)}) for r in records]

    n = 0
    for key, value in src.state.items().items():
        if dst.state.get(key) is None:
            dst.state.set(key, value)
            n += 1
    out["state"] = n

    reg = src.registry.load()
    if not reg.entries and not reg.history and reg.active_decision_config is None:
        out["registry"] = 0
    else:
        with dst.registry.transaction() as state:
            if state.entries or state.history or state.active_decision_config is not None:
                out["registry"] = "skipped: destination already has a registry"
            else:
                state.entries, state.history = reg.entries, reg.history
                state.active_decision_config = reg.active_decision_config
                out["registry"] = len(reg.entries)

    have = set(dst.decision_configs.versions())
    n = 0
    for v in src.decision_configs.versions():
        if v not in have:
            dst.decision_configs.add(src.decision_configs.get(v))
            n += 1
    out["decision_configs"] = n

    n = 0
    for run in src.training_runs.list():
        try:
            dst.training_runs.get(run.run_id)
        except NotFound:
            dst.training_runs.save(run)
            n += 1
    out["training_runs"] = n

    # Postgres does not duplicate a record that matches byte for byte (repeating the migration is safe);
    # into a file destination the journal is moved only as a whole, into an empty one.
    if dst.kind == "postgres" or not dst.decisions.query(limit=1).items:
        n, cursor = 0, None
        while True:
            page = src.decisions.query(cursor=cursor, limit=500)
            n += dst.decisions.append(clean(list(page.items)))
            if page.next_cursor is None:
                break
            cursor = page.next_cursor
        out["decisions"] = n
    else:
        out["decisions"] = "skipped: destination already has a journal"

    n, cursor = 0, None
    while True:
        wl = src.watchlist.list(include_removed=True, cursor=cursor, limit=500)
        for e in wl.items:
            try:
                dst.watchlist.get(e.entry_id)
            except NotFound:
                dst.watchlist.add(e)
                n += 1
        if wl.next_cursor is None:
            break
        cursor = wl.next_cursor
    out["watchlist"] = n

    if dst.audit.last() is not None:
        out["audit"] = "skipped: destination already has an audit log" if src.audit.last() is not None else 0
    else:
        n, cursor = 0, None
        while True:
            au = src.audit.list(cursor=cursor, limit=500)
            for ev in au.items:
                dst.audit.append(ev)
                n += 1
            if au.next_cursor is None:
                break
            cursor = au.next_cursor
        out["audit"] = n
    return out
