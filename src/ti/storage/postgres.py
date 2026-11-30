"""Postgres storages (psycopg 3, connection pool, no ORM). The schema is created by migrations
(:data:`MIGRATIONS`) on open; applied versions are kept in ``ti_schema_migrations``,
and several processes starting at once are serialised by an advisory lock.

Documents (RegistryState, DecisionConfig, TrainingRun, WatchlistEntry, AuditEvent) are stored as
jsonb; a decision-journal record is stored as JSON text exactly as in the file (byte for byte), alongside columns for
filters and indexes.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, Iterator, Sequence

from psycopg import Connection, sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ti.contracts import (
    DECISION_CONFIG_SCHEMA_VERSION,
    DEFAULT_PAGE_LIMIT,
    REGISTRY_SCHEMA_VERSION,
    TRAINING_RUN_SCHEMA_VERSION,
    AuditEvent,
    DecisionConfig,
    DecisionLogQuery,
    DecisionRecord,
    NotFound,
    Page,
    RegistryState,
    StorageConflict,
    TrainingRun,
    WatchlistEntry,
    check_schema_version,
)
from ti.storage._common import check_limit, parse_decision_line

_MIGRATION_LOCK = 0x7469_0001  # pg_advisory_xact_lock: migrations
_AUDIT_LOCK = 0x7469_0002  # pg_advisory_xact_lock: appending to the audit log
_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE ti_service_state (
            key text PRIMARY KEY,
            value jsonb NOT NULL,
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE ti_registry (
            id smallint PRIMARY KEY CHECK (id = 1),
            state jsonb,
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        INSERT INTO ti_registry (id, state) VALUES (1, NULL);
        CREATE TABLE ti_decision_configs (
            version text PRIMARY KEY,
            num integer NOT NULL UNIQUE,
            doc jsonb NOT NULL,
            created_at timestamptz NOT NULL
        );
        CREATE TABLE ti_decisions (
            seq bigserial PRIMARY KEY,
            day date NOT NULL,
            created_at timestamptz NOT NULL,
            decision_id text NOT NULL,
            payment_id text NOT NULL,
            customer_id text NOT NULL,
            event_type text NOT NULL,
            decision text NOT NULL,
            applied_action text NOT NULL,
            mode text NOT NULL,
            segment text,
            degraded boolean NOT NULL,
            doc text NOT NULL,
            doc_hash text NOT NULL UNIQUE
        );
        CREATE INDEX ti_decisions_order ON ti_decisions (day, seq);
        CREATE INDEX ti_decisions_decision_id ON ti_decisions (decision_id, day, seq);
        CREATE INDEX ti_decisions_payment_id ON ti_decisions (payment_id, day, seq);
        CREATE INDEX ti_decisions_created_at ON ti_decisions (created_at);
        CREATE INDEX ti_decisions_customer ON ti_decisions (customer_id, day, seq);
        CREATE TABLE ti_training_runs (
            run_id text PRIMARY KEY,
            num integer NOT NULL UNIQUE,
            doc jsonb NOT NULL
        );
        CREATE TABLE ti_watchlist (
            seq bigserial PRIMARY KEY,
            entry_id text NOT NULL UNIQUE,
            removed boolean NOT NULL DEFAULT false,
            doc jsonb NOT NULL
        );
        CREATE TABLE ti_audit (
            seq bigserial PRIMARY KEY,
            event_id text NOT NULL UNIQUE,
            at timestamptz NOT NULL,
            hash text NOT NULL,
            doc jsonb NOT NULL
        );
        CREATE INDEX ti_audit_at ON ti_audit (at);
        """,
    ),
]
"""Schema migrations: (version, SQL). Append only; never change applied ones."""


def _num(identifier: str, prefix: str) -> int:
    tail = identifier[len(prefix):]
    if not identifier.startswith(prefix) or not tail.isdigit():
        raise ValueError(f"invalid identifier {identifier!r}: expected {prefix}NNNN")
    return int(tail)


def _seq_cursor(cursor: str | None) -> int:
    if cursor is None:
        return 0
    if not cursor.isdigit():
        raise ValueError(f"invalid cursor {cursor!r}")
    return int(cursor)


def migrate(conn: Connection) -> list[int]:
    """Apply the missing migrations (in one transaction under an advisory lock)."""
    applied: list[int] = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS ti_schema_migrations ("
            " version integer PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {r[0] for r in conn.execute("SELECT version FROM ti_schema_migrations").fetchall()}
        for version, ddl in MIGRATIONS:
            if version in done:
                continue
            conn.execute(ddl)  # type: ignore[arg-type]
            conn.execute("INSERT INTO ti_schema_migrations (version) VALUES (%s)", (version,))
            applied.append(version)
    return applied


class PostgresDatabase:
    """Connection pool to one schema. ``schema`` is for test isolation (default: the server search_path)."""

    def __init__(self, url: str, *, schema: str | None = None, max_size: int = 8) -> None:
        kwargs: dict[str, Any] = {"autocommit": True}
        if schema is not None:
            if not _SCHEMA_RE.match(schema):
                raise ValueError(f"invalid schema name {schema!r}")
            with Connection.connect(url, autocommit=True) as c:
                c.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            kwargs["options"] = f"-c search_path={schema}"
        self.schema = schema
        self.pool = ConnectionPool(url, min_size=1, max_size=max_size, kwargs=kwargs, open=True,
                                   name="ti-storage")
        self.pool.wait(timeout=15)
        with self.pool.connection() as conn:
            self.applied_migrations = migrate(conn)

    @contextmanager
    def tx(self) -> Iterator[Connection]:
        with self.pool.connection() as conn, conn.transaction():
            yield conn

    def close(self) -> None:
        self.pool.close()

    def __repr__(self) -> str:  # the database URL with its password never reaches the log
        return f"PostgresDatabase(schema={self.schema!r})"


# ---------------------------------------------------------------------------


class PgServiceState:
    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db

    def get(self, key: str) -> Any | None:
        with self.db.tx() as c:
            row = c.execute("SELECT value FROM ti_service_state WHERE key = %s", (key,)).fetchone()
        return row[0] if row else None

    def set(self, key: str, value: Any) -> None:
        json.dumps(value)
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO ti_service_state (key, value) VALUES (%s, %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                (key, Jsonb(value)),
            )

    def delete(self, key: str) -> bool:
        with self.db.tx() as c:
            return c.execute("DELETE FROM ti_service_state WHERE key = %s", (key,)).rowcount > 0

    def items(self) -> dict[str, Any]:
        with self.db.tx() as c:
            return {k: v for k, v in c.execute("SELECT key, value FROM ti_service_state ORDER BY key").fetchall()}


class PgRegistryStore:
    """A single ``ti_registry`` row (id = 1); transaction — SELECT … FOR UPDATE."""

    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db
        self._local = threading.local()

    @staticmethod
    def _parse(doc: Any) -> RegistryState:
        if doc is None:
            return RegistryState()
        check_schema_version(doc.get("schema_version"), REGISTRY_SCHEMA_VERSION, "registry")
        return RegistryState.model_validate(doc)

    def load(self) -> RegistryState:
        with self.db.tx() as c:
            row = c.execute("SELECT state FROM ti_registry WHERE id = 1").fetchone()
        return self._parse(row[0] if row else None)

    @contextmanager
    def transaction(self) -> Iterator[RegistryState]:
        current = getattr(self._local, "state", None)
        if current is not None:
            yield current
            return
        with self.db.tx() as c:
            row = c.execute("SELECT state FROM ti_registry WHERE id = 1 FOR UPDATE").fetchone()
            state = self._parse(row[0] if row else None)
            self._local.state = state
            try:
                yield state
            finally:
                self._local.state = None
            c.execute(
                "UPDATE ti_registry SET state = %s, updated_at = now() WHERE id = 1",
                (Jsonb(state.model_dump(mode="json", by_alias=True)),),
            )


class PgDecisionConfigStore:
    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db

    def next_version(self) -> str:
        with self.db.tx() as c:
            n = c.execute("SELECT coalesce(max(num), 0) FROM ti_decision_configs").fetchone()[0]  # type: ignore[index]
        return f"dc-{n + 1:04d}"

    def add(self, config: DecisionConfig) -> None:
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO ti_decision_configs (version, num, doc, created_at) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT DO NOTHING",
                (config.version, _num(config.version, "dc-"), Jsonb(config.model_dump(mode="json", by_alias=True)),
                 config.created_at),
            )
            if cur.rowcount == 0:
                raise StorageConflict(f"configuration {config.version} already exists")

    def get(self, version: str) -> DecisionConfig:
        with self.db.tx() as c:
            row = c.execute("SELECT doc FROM ti_decision_configs WHERE version = %s", (version,)).fetchone()
        if row is None:
            raise NotFound(f"decision configuration {version} not found")
        check_schema_version(row[0].get("schema_version"), DECISION_CONFIG_SCHEMA_VERSION, "decision_config")
        return DecisionConfig.model_validate(row[0])

    def versions(self) -> list[str]:
        with self.db.tx() as c:
            return [r[0] for r in c.execute("SELECT version FROM ti_decision_configs ORDER BY num").fetchall()]


class PgDecisionLog:
    """``ti_decisions``: order is (day, seq), like the per-day files and the lines in them."""

    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db

    def append(self, records: Sequence[DecisionRecord]) -> int:
        """A repeat of the same record (byte for byte) is not duplicated, so migrating from files can be repeated."""
        n = 0
        with self.db.tx() as c:
            for r in records:
                doc = r.model_dump_json(by_alias=True)
                cur = c.execute(
                    "INSERT INTO ti_decisions (day, created_at, decision_id, payment_id, customer_id, event_type,"
                    " decision, applied_action, mode, segment, degraded, doc, doc_hash)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (doc_hash) DO NOTHING",
                    (r.created_at.date(), r.created_at, r.decision_id, r.payment_id, r.request.customer_id,
                     str(r.event_type), str(r.decision.decision), str(r.decision.applied_action),
                     str(r.decision.mode), r.segment, r.degraded, doc,
                     hashlib.sha256(doc.encode()).hexdigest()),
                )
                n += cur.rowcount
        return n

    def get(self, decision_id: str) -> DecisionRecord | None:
        with self.db.tx() as c:
            row = c.execute(
                "SELECT doc, day FROM ti_decisions WHERE decision_id = %s ORDER BY day DESC, seq DESC LIMIT 1",
                (decision_id,),
            ).fetchone()
        return parse_decision_line(row[0], f"{row[1]}") if row else None

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        with self.db.tx() as c:
            row = c.execute(
                "SELECT decision_id FROM ti_decisions WHERE payment_id = %s ORDER BY day, seq LIMIT 1", (payment_id,)
            ).fetchone()
        return self.get(row[0]) if row else None

    def query(
        self, query: DecisionLogQuery | None = None, *, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[DecisionRecord]:
        """Cursor — ``<YYYY-MM-DD>:<seq>`` of the last returned record."""
        q = query or DecisionLogQuery()
        limit = check_limit(limit)
        where: list[sql.Composable] = []
        args: list[Any] = []
        cols = {
            "event_type": q.event_type, "decision": q.decision, "applied_action": q.applied_action, "mode": q.mode,
            "customer_id": q.customer_id, "payment_id": q.payment_id, "segment": q.segment, "degraded": q.degraded,
        }
        for col, val in cols.items():
            if val is not None:
                where.append(sql.SQL("{} = %s").format(sql.Identifier(col)))
                args.append(val.value if hasattr(val, "value") else val)
        if q.since is not None:
            where.append(sql.SQL("created_at >= %s"))
            args.append(q.since)
        if q.until is not None:
            where.append(sql.SQL("created_at < %s"))
            args.append(q.until)
        if cursor is not None:
            day_s, _, seq_s = cursor.partition(":")
            try:
                day, seq = date.fromisoformat(day_s), int(seq_s)
            except ValueError:
                raise ValueError(f"invalid cursor {cursor!r}") from None
            where.append(sql.SQL("(day, seq) < (%s, %s)" if q.descending else "(day, seq) > (%s, %s)"))
            args += [day, seq]
        order = sql.SQL("ORDER BY day DESC, seq DESC" if q.descending else "ORDER BY day, seq")
        stmt = sql.SQL("SELECT doc, day, seq FROM ti_decisions {} {} LIMIT %s").format(
            sql.SQL("WHERE ") + sql.SQL(" AND ").join(where) if where else sql.SQL(""), order
        )
        with self.db.tx() as c:
            rows = c.execute(stmt, [*args, limit + 1]).fetchall()
        items = [parse_decision_line(doc, f"{day}#{seq}") for doc, day, seq in rows[:limit]]
        nxt = f"{rows[limit - 1][1].isoformat()}:{rows[limit - 1][2]}" if len(rows) > limit else None
        return Page[DecisionRecord](items=items, next_cursor=nxt)


class PgTrainingRuns:
    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db

    def next_id(self) -> str:
        with self.db.tx() as c:
            n = c.execute("SELECT coalesce(max(num), 0) FROM ti_training_runs").fetchone()[0]  # type: ignore[index]
        return f"tr_{n + 1:04d}"

    def save(self, run: TrainingRun) -> None:
        with self.db.tx() as c:
            c.execute(
                "INSERT INTO ti_training_runs (run_id, num, doc) VALUES (%s, %s, %s) "
                "ON CONFLICT (run_id) DO UPDATE SET doc = EXCLUDED.doc",
                (run.run_id, _num(run.run_id, "tr_"), Jsonb(run.model_dump(mode="json", by_alias=True))),
            )

    def create(self, run: TrainingRun) -> None:
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO ti_training_runs (run_id, num, doc) VALUES (%s, %s, %s) ON CONFLICT (run_id) DO NOTHING",
                (run.run_id, _num(run.run_id, "tr_"), Jsonb(run.model_dump(mode="json", by_alias=True))),
            )
            if cur.rowcount == 0:
                raise StorageConflict(f"training run {run.run_id} already exists")

    @staticmethod
    def _parse(doc: Any) -> TrainingRun:
        check_schema_version(doc.get("schema_version"), TRAINING_RUN_SCHEMA_VERSION, "training_run")
        return TrainingRun.model_validate(doc)

    def get(self, run_id: str) -> TrainingRun:
        with self.db.tx() as c:
            row = c.execute("SELECT doc FROM ti_training_runs WHERE run_id = %s", (run_id,)).fetchone()
        if row is None:
            raise NotFound(f"training run {run_id} not found")
        return self._parse(row[0])

    def list(self) -> list[TrainingRun]:
        with self.db.tx() as c:
            return [self._parse(r[0]) for r in c.execute("SELECT doc FROM ti_training_runs ORDER BY num").fetchall()]

    def page(
        self, *, descending: bool = True, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[TrainingRun]:
        limit = check_limit(limit)
        after = _seq_cursor(cursor) if cursor is not None else None
        if descending:
            sql = "SELECT doc, num FROM ti_training_runs WHERE (%s::int IS NULL OR num < %s) ORDER BY num DESC LIMIT %s"
        else:
            sql = "SELECT doc, num FROM ti_training_runs WHERE (%s::int IS NULL OR num > %s) ORDER BY num LIMIT %s"
        with self.db.tx() as c:
            rows = c.execute(sql, (after, after, limit + 1)).fetchall()
        items = [self._parse(r[0]) for r in rows[:limit]]
        return Page[TrainingRun](items=items, next_cursor=str(rows[limit - 1][1]) if len(rows) > limit else None)


class PgWatchlist:
    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db

    def add(self, entry: WatchlistEntry) -> None:
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO ti_watchlist (entry_id, removed, doc) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (entry.entry_id, entry.removed_at is not None, Jsonb(entry.model_dump(mode="json"))),
            )
            if cur.rowcount == 0:
                raise StorageConflict(f"watchlist entry {entry.entry_id} already exists")

    def get(self, entry_id: str) -> WatchlistEntry:
        with self.db.tx() as c:
            row = c.execute("SELECT doc FROM ti_watchlist WHERE entry_id = %s", (entry_id,)).fetchone()
        if row is None:
            raise NotFound(f"watchlist entry {entry_id} not found")
        return WatchlistEntry.model_validate(row[0])

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        with self.db.tx() as c:
            row = c.execute("SELECT doc FROM ti_watchlist WHERE entry_id = %s FOR UPDATE", (entry_id,)).fetchone()
            if row is None:
                raise NotFound(f"watchlist entry {entry_id} not found")
            entry = WatchlistEntry.model_validate(row[0])
            if entry.removed_at is not None:
                return entry
            entry = entry.model_copy(update={"removed_at": at, "removed_by": by})
            c.execute("UPDATE ti_watchlist SET removed = true, doc = %s WHERE entry_id = %s",
                      (Jsonb(entry.model_dump(mode="json")), entry_id))
            return entry

    def list(
        self, *, include_removed: bool = False, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[WatchlistEntry]:
        """Cursor — seq of the last returned record."""
        limit = check_limit(limit)
        cond = "" if include_removed else " AND NOT removed"
        with self.db.tx() as c:
            rows = c.execute(
                f"SELECT doc, seq FROM ti_watchlist WHERE seq > %s{cond} ORDER BY seq LIMIT %s",  # noqa: S608
                (_seq_cursor(cursor), limit + 1),
            ).fetchall()
        items = [WatchlistEntry.model_validate(d) for d, _ in rows[:limit]]
        return Page[WatchlistEntry](items=items, next_cursor=str(rows[limit - 1][1]) if len(rows) > limit else None)


class PgAudit:
    def __init__(self, db: PostgresDatabase) -> None:
        self.db = db

    def last(self) -> AuditEvent | None:
        with self.db.tx() as c:
            row = c.execute("SELECT doc FROM ti_audit ORDER BY seq DESC LIMIT 1").fetchone()
        return AuditEvent.model_validate(row[0]) if row else None

    def append(self, event: AuditEvent) -> None:
        with self.db.tx() as c:
            c.execute("SELECT pg_advisory_xact_lock(%s)", (_AUDIT_LOCK,))
            row = c.execute("SELECT hash FROM ti_audit ORDER BY seq DESC LIMIT 1").fetchone()
            expected = row[0] if row else None
            if event.prev_hash != expected:
                raise StorageConflict(f"prev_hash {event.prev_hash!r} ≠ hash of the last record {expected!r}")
            cur = c.execute(
                "INSERT INTO ti_audit (event_id, at, hash, doc) VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (event.event_id, event.at, event.hash, Jsonb(event.model_dump(mode="json"))),
            )
            if cur.rowcount == 0:
                raise StorageConflict(f"audit event {event.event_id} already exists")

    def list(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> Page[AuditEvent]:
        """Cursor — seq of the last returned record."""
        limit = check_limit(limit)
        cond, args = ["seq > %s"], [_seq_cursor(cursor)]
        if since is not None:
            cond.append("at >= %s")
            args.append(since)  # type: ignore[arg-type]
        if until is not None:
            cond.append("at < %s")
            args.append(until)  # type: ignore[arg-type]
        with self.db.tx() as c:
            rows = c.execute(
                f"SELECT doc, seq FROM ti_audit WHERE {' AND '.join(cond)} ORDER BY seq LIMIT %s",  # noqa: S608
                (*args, limit + 1),
            ).fetchall()
        items = [AuditEvent.model_validate(d) for d, _ in rows[:limit]]
        return Page[AuditEvent](items=items, next_cursor=str(rows[limit - 1][1]) if len(rows) > limit else None)
