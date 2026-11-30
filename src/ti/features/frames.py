"""Loading of dataset version entities into Arrow with the full column set of the stored schema."""

from __future__ import annotations

import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow as pa

from ti.contracts import (
    ENTITY_NAMES,
    arrow_schema,
    dataset_entity_path,
    read_dataset_entity,
)
from ti.contracts import paths

# Entities needed for feature computation (decisions do not go into the model).
FEATURE_ENTITIES: tuple[str, ...] = (
    "customers",
    "accounts",
    "devices",
    "sessions",
    "payees",
    "transactions",
    "payments",
    "labels",
)


def empty_entity(entity: str) -> pa.Table:
    return arrow_schema(entity, stored=True).empty_table()


def complete_entity(table: pa.Table, entity: str) -> pa.Table:
    """Add missing optional columns (NULL) and order columns by the schema."""
    schema = arrow_schema(entity, stored=True)
    cols = []
    for field in schema:
        if field.name in table.column_names:
            cols.append(table.column(field.name).cast(field.type))
        else:
            cols.append(pa.nulls(table.num_rows, type=field.type))
    return pa.Table.from_arrays(cols, schema=pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema]))


def load_entities(dataset_dir: Path) -> tuple[dict[str, pa.Table], dict[str, set[str]]]:
    """Read the dataset entities. Returns (tables, present columns per entity)."""
    tables: dict[str, pa.Table] = {}
    present: dict[str, set[str]] = {}
    for entity in FEATURE_ENTITIES:
        assert entity in ENTITY_NAMES
        path = dataset_entity_path(dataset_dir, entity)
        if path.exists():
            raw = read_dataset_entity(dataset_dir, entity)
            present[entity] = set(raw.column_names)
            tables[entity] = complete_entity(raw, entity)
        else:
            present[entity] = set()
            tables[entity] = complete_entity(empty_entity(entity), entity)
    return tables, present


# Snapshot entity: an account row carries the balance at known_at, while the account attributes
# (owner, IBAN, type, currency, opened_at) are known from opening (event_time). So the account is
# visible from event_time, and features use accounts.balance only if known_at <= the moment
# (see sql.py).
VISIBLE_FROM: dict[str, str] = {"accounts": "event_time"}


def filter_known(table: pa.Table, as_of: datetime | None, entity: str | None = None) -> pa.Table:
    """Only rows visible at as_of (known_at <= as_of; for accounts, event_time <= as_of)."""
    if as_of is None or table.num_rows == 0:
        return table
    import pyarrow.compute as pc

    column = VISIBLE_FROM.get(entity or "", "known_at")
    ts = pa.scalar(to_utc(as_of), type=pa.timestamp("us", tz="UTC"))
    return table.filter(pc.less_equal(table.column(column), ts))


def to_utc(t: datetime) -> datetime:
    if t.tzinfo is None:
        return t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc)


MEMORY_LIMIT_ENV = "TI_DUCKDB_MEMORY_LIMIT"
"""DuckDB memory limit per connection: a DuckDB string ('8GB', '512MiB') or a share of machine
memory ('60%'). Default: :data:`DEFAULT_MEMORY_SHARE` of machine (or container) memory."""
TEMP_DIR_ENV = "TI_DUCKDB_TEMP_DIR"
"""Directory for spilling intermediate data to disk. Default: ``<TI_DATA_DIR>/tmp/duckdb``."""
DEFAULT_MEMORY_SHARE = 0.6


def _total_memory_bytes() -> int | None:
    """Machine memory; in a container, the cgroup limit if it is smaller."""
    total: int | None = None
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        total = None
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text().strip()
        except OSError:
            continue
        if raw.isdigit() and int(raw) > 0:
            total = int(raw) if total is None else min(total, int(raw))
    return total


def memory_limit() -> str | None:
    """DuckDB ``memory_limit`` value from the environment (None: keep the DuckDB default)."""
    raw = os.environ.get(MEMORY_LIMIT_ENV, "").strip()
    share = DEFAULT_MEMORY_SHARE
    if raw and not raw.endswith("%"):
        return raw
    if raw:
        share = float(raw[:-1]) / 100.0
        if not 0 < share <= 1:
            raise ValueError(f"{MEMORY_LIMIT_ENV}={raw!r}: share must be in (0%, 100%]")
    total = _total_memory_bytes()
    if total is None:
        return None
    return f"{max(64, int(total * share) // 2**20)}MiB"


def cpu_limit() -> int | None:
    """Container CPU count from the cgroup quota (``cpu.max``), if it is below the machine's cores.

    DuckDB sizes its thread count by host cores: in a container with an 8 vCPU quota on a host with
    dozens of cores, that is dozens of threads on 8 vCPU — each with its own hash table buffers,
    all sharing one ``memory_limit``, and the query spills to disk. None: no quota, DuckDB default.
    """
    cores = os.cpu_count()
    quota: int | None = None
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if len(raw) == 2 and raw[0] != "max":
            quota = max(1, int(int(raw[0]) / int(raw[1]) + 0.999))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    if quota is None:
        try:
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if q > 0 and p > 0:
                quota = max(1, int(q / p + 0.999))
        except (OSError, ValueError):
            pass
    if quota is None or (cores is not None and quota >= cores):
        return None
    return quota


def temp_directory() -> Path:
    raw = os.environ.get(TEMP_DIR_ENV, "").strip()
    return Path(raw) if raw else paths.data_dir() / "tmp" / "duckdb"


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def connect(*, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection: UTC, memory limit, disk spilling, no insertion-order preservation.

    Each connection has its own spill subdirectory: DuckDB creates it on the first spill and deletes
    it on close, so parallel connections (processes, threads) do not interfere with each other.
    Queries set the result row order explicitly (ORDER BY), so ``preserve_insertion_order`` is
    off: this way DuckDB holds less in memory.
    """
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'")
    limit = memory_limit()
    if limit is not None:
        con.execute(f"SET memory_limit = {_quote(limit)}")
    base = temp_directory()
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:  # TI_DATA_DIR is read-only: use the system temp directory
        base = Path(tempfile.gettempdir()) / "ti-duckdb"
        base.mkdir(parents=True, exist_ok=True)
    spill = base / f"duckdb-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    con.execute(f"SET temp_directory = {_quote(str(spill))}")
    con.execute("SET preserve_insertion_order = false")
    if threads is None:
        threads = cpu_limit()
    if threads is not None:
        con.execute(f"SET threads = {int(threads)}")
    return con

