"""Загрузка сущностей версии датасета в Arrow с полным набором колонок stored-схемы."""

from __future__ import annotations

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

# Сущности, которые нужны расчёту признаков (decisions в модели не идут).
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
    """Добавить отсутствующие необязательные колонки (NULL) и упорядочить по схеме."""
    schema = arrow_schema(entity, stored=True)
    cols = []
    for field in schema:
        if field.name in table.column_names:
            cols.append(table.column(field.name).cast(field.type))
        else:
            cols.append(pa.nulls(table.num_rows, type=field.type))
    return pa.Table.from_arrays(cols, schema=pa.schema([pa.field(f.name, f.type, nullable=True) for f in schema]))


def load_entities(dataset_dir: Path) -> tuple[dict[str, pa.Table], dict[str, set[str]]]:
    """Прочитать сущности датасета. Возвращает (таблицы, присутствующие колонки по сущности)."""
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


# Сущность-снимок: строка счёта несёт остаток на known_at, а атрибуты счёта (владелец, IBAN,
# тип, валюта, opened_at) известны с открытия (event_time). Поэтому счёт виден с event_time,
# а остаток accounts.balance признаки берут, только если known_at <= момента (см. sql.py).
VISIBLE_FROM: dict[str, str] = {"accounts": "event_time"}


def filter_known(table: pa.Table, as_of: datetime | None, entity: str | None = None) -> pa.Table:
    """Только строки, видимые на as_of (known_at <= as_of; для accounts — event_time <= as_of)."""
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


def connect(*, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'")
    if threads is not None:
        con.execute(f"SET threads = {int(threads)}")
    return con

