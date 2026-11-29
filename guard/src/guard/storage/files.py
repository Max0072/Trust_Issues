"""Файловое хранилище: JSON на запись, журнал оператора — jsonl только на добавление.

Раскладка ``<root>/``:
  payments/<payment_id>.json   остановленные платежи
  unscreened/<payment_id>.json пропущенные без проверки (ядро не ответило, GUARD_FAIL_MODE=open)
  cases/<case_id>.json         кейсы
  operator_log.jsonl           журнал действий оператора
  counters.json                счётчики идентификаторов

Запись атомарная (временный файл + os.replace), блокировка — в процессе (RLock). Хранилище
рассчитано на ОДИН процесс guard: ``transaction()`` — только блокировка, отката нет; несколько
экземпляров над одной папкой дадут гонки и одинаковые case_id. Postgres — отдельная реализация
GuardStore с настоящей транзакцией и блокировкой строк.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, TypeVar

from pydantic import BaseModel

from guard.contracts import (
    Case,
    CaseFilter,
    CaseKind,
    CaseStatus,
    OperatorLogEntry,
    Page,
    StoppedPayment,
    UnscreenedPayment,
    queue_order,
)

_SAFE_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
M = TypeVar("M", bound=BaseModel)


def _safe(value: str) -> str:
    if not _SAFE_ID.fullmatch(value) or value.startswith("."):
        raise ValueError(f"недопустимый идентификатор: {value!r}")
    return value


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class FileStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.RLock()
        for d in ("payments", "cases", "unscreened"):
            (self.root / d).mkdir(parents=True, exist_ok=True)

    # --- общее ---------------------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self._lock:
            yield

    def ping(self) -> bool:
        return self.root.is_dir() and os.access(self.root, os.W_OK)

    def _read(self, path: Path, model: type[M]) -> M | None:
        if not path.exists():
            return None
        return model.model_validate_json(path.read_text(encoding="utf-8"))

    def _write(self, path: Path, obj: BaseModel) -> None:
        with self._lock:
            _atomic_write(path, obj.model_dump_json(indent=1))

    # --- платежи -------------------------------------------------------------
    def get_payment(self, payment_id: str) -> StoppedPayment | None:
        return self._read(self.root / "payments" / f"{_safe(payment_id)}.json", StoppedPayment)

    def put_payment(self, payment: StoppedPayment) -> None:
        self._write(self.root / "payments" / f"{_safe(payment.payment_id)}.json", payment)

    def unsettled_payments(self) -> list[StoppedPayment]:
        with self._lock:
            out = []
            for f in sorted((self.root / "payments").glob("*.json")):
                p = StoppedPayment.model_validate_json(f.read_text(encoding="utf-8"))
                if p.final is None or (not p.outcome_reported and p.outcome_rejected is None):
                    out.append(p)
            return out

    # --- пропущенные без проверки ------------------------------------------
    def get_unscreened(self, payment_id: str) -> UnscreenedPayment | None:
        return self._read(self.root / "unscreened" / f"{_safe(payment_id)}.json", UnscreenedPayment)

    def put_unscreened(self, payment: UnscreenedPayment) -> None:
        self._write(self.root / "unscreened" / f"{_safe(payment.payment_id)}.json", payment)

    def _all_unscreened(self) -> list[UnscreenedPayment]:
        with self._lock:
            return [UnscreenedPayment.model_validate_json(f.read_text(encoding="utf-8"))
                    for f in (self.root / "unscreened").glob("*.json")]

    def list_unscreened(self, offset: int, limit: int) -> Page[UnscreenedPayment]:
        items = sorted(self._all_unscreened(), key=lambda u: (u.passed_at, u.payment_id), reverse=True)
        return Page[UnscreenedPayment](items=items[offset:offset + limit], total=len(items), offset=offset,
                                       limit=limit)

    def undelivered_unscreened(self) -> list[UnscreenedPayment]:
        return sorted((u for u in self._all_unscreened() if u.outcome_pending), key=lambda u: u.passed_at)

    def demo_reset(self) -> dict[str, int]:
        """Стереть демо-историю: cases/*, payments/*, unscreened/*, operator_log.jsonl, counters.json."""
        counts: dict[str, int] = {}
        with self._lock:
            for d in ("cases", "payments", "unscreened"):
                files = [p for p in (self.root / d).glob("*") if p.is_file()]
                for p in files:
                    p.unlink()
                counts[d] = len(files)
                (self.root / d).mkdir(parents=True, exist_ok=True)
            log_path = self.root / "operator_log.jsonl"
            counts["operator_log"] = (sum(1 for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip())
                                      if log_path.exists() else 0)
            log_path.unlink(missing_ok=True)
            counters = self.root / "counters.json"
            counts["counters"] = int(counters.exists())
            counters.unlink(missing_ok=True)
        return counts

    # --- кейсы ---------------------------------------------------------------
    def next_case_id(self) -> str:
        with self._lock:
            path = self.root / "counters.json"
            counters = json.loads(path.read_text()) if path.exists() else {}
            n = int(counters.get("case", 0)) + 1
            counters["case"] = n
            _atomic_write(path, json.dumps(counters))
            return f"case_{n:06d}"

    def get_case(self, case_id: str) -> Case | None:
        return self._read(self.root / "cases" / f"{_safe(case_id)}.json", Case)

    def put_case(self, case: Case) -> None:
        self._write(self.root / "cases" / f"{_safe(case.case_id)}.json", case)

    def _all_cases(self) -> list[Case]:
        out = []
        for p in (self.root / "cases").glob("case_*.json"):
            out.append(Case.model_validate_json(p.read_text(encoding="utf-8")))
        return out

    def find_case(self, kind: CaseKind, *, payment_id: str | None = None, alert_id: str | None = None,
                  open_only: bool = True) -> Case | None:
        with self._lock:
            for c in sorted(self._all_cases(), key=lambda c: c.created_at, reverse=True):
                if c.kind != kind or (open_only and c.status == CaseStatus.RESOLVED):
                    continue
                if payment_id is not None and c.payment_id != payment_id:
                    continue
                if alert_id is not None and c.alert_id != alert_id:
                    continue
                return c
        return None

    def payment_cases(self, payment_id: str, open_only: bool = True) -> list[Case]:
        with self._lock:
            return sorted((c for c in self._all_cases() if c.payment_id == payment_id
                           and not (open_only and c.status == CaseStatus.RESOLVED)), key=lambda c: c.created_at)

    def list_cases(self, flt: CaseFilter, offset: int, limit: int) -> Page[Case]:
        with self._lock:
            items = [c for c in self._all_cases()
                     if (flt.status is None or c.status == flt.status)
                     and (flt.kind is None or c.kind == flt.kind)
                     and (flt.assignee is None or c.assignee == flt.assignee)]
        items.sort(key=queue_order)
        return Page[Case](items=items[offset:offset + limit], total=len(items), offset=offset, limit=limit)

    # --- журнал оператора ----------------------------------------------------
    def append_log(self, entry: OperatorLogEntry) -> None:
        with self._lock:
            path = self.root / "operator_log.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(entry.model_dump_json() + "\n")
                f.flush()
                os.fsync(f.fileno())

    def read_log(self, offset: int, limit: int, case_id: str | None = None) -> Page[OperatorLogEntry]:
        path = self.root / "operator_log.jsonl"
        with self._lock:
            lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        items = [OperatorLogEntry.model_validate_json(x) for x in lines if x.strip()]
        if case_id is not None:
            items = [e for e in items if e.case_id == case_id]
        return Page[OperatorLogEntry](items=items[offset:offset + limit], total=len(items), offset=offset, limit=limit)
