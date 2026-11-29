"""Сброс демо-истории: таблицы ``ti_decisions`` и ``ti_watchlist`` (Postgres) или их файлы.

Включается только переменной окружения :data:`ENABLED_ENV` = "1" (иначе маршрут отвечает 404)."""

from __future__ import annotations

import os
from typing import Any

from ti.storage import Storage

ENABLED_ENV = "TI_DEMO_RESET_ENABLED"


def enabled() -> bool:
    return os.environ.get(ENABLED_ENV, "") == "1"


def _inner(store: Any) -> Any:
    return getattr(store, "inner", store)


def wipe_tables(st: Storage) -> dict[str, int]:
    """Удалить все строки журнала решений и watchlist; ответ — сколько удалено."""
    counts = {"decisions": 0, "watchlist": 0}
    if st.kind == "postgres":
        db = _inner(st.decisions).db
        with db.tx() as c:
            counts["decisions"] = c.execute("DELETE FROM ti_decisions").rowcount or 0
            counts["watchlist"] = c.execute("DELETE FROM ti_watchlist").rowcount or 0
        return counts
    wl = _inner(st.watchlist)
    path = getattr(wl, "path", None)
    if path is not None and path.exists():
        counts["watchlist"] = len(wl._read())
        path.unlink()
    dec_dir = getattr(_inner(st.decisions), "dir", None)
    if dec_dir is not None and dec_dir.is_dir():
        counts["decisions"] = sum(
            1 for p in dec_dir.glob("*.jsonl") for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    return counts
