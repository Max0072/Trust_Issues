"""Хранилища на файлах в TI_DATA_DIR. Формат прежний (тот, что писали модули и слой сборки):

| Хранилище | Файлы |
| --- | --- |
| состояние сервиса | ``state/service_state.json`` (новый файл) |
| реестр | ``registry/registry.json`` (+ ``registry.json.lock``, та же блокировка, что у ti.registry) |
| конфигурации решений | ``config/decision/<dc-NNNN>.json`` |
| журнал решений | ``decisions/<YYYY-MM-DD>.jsonl`` |
| запуски обучения | ``training_runs/<tr_NNNN>.json`` |
| watchlist | ``watchlist/entries.json`` (новый файл) |
| аудит | ``audit/audit.jsonl`` (новый файл) |
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

from ti.contracts import (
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
    decision_log_file,
    paths,
    read_decision_config,
    read_json,
    write_decision_config,
)
from ti.storage._common import atomic_write_text, check_limit, file_lock, parse_decision_line, record_matches

STATE_SCHEMA_VERSION = "1.0"

log = logging.getLogger(__name__)


def _offset(cursor: str | None) -> int:
    if cursor is None:
        return 0
    if not cursor.isdigit():
        raise ValueError(f"invalid cursor {cursor!r}")
    return int(cursor)


# ---------------------------------------------------------------------------
# Состояние сервиса
# ---------------------------------------------------------------------------


class FileServiceState:
    def __init__(self, root: Path) -> None:
        self.path = paths.data_dir(root) / "state" / "service_state.json"
        self._lock_path = self.path.with_name(self.path.name + ".lock")

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return dict(raw.get("values", {}))

    def _write(self, values: dict[str, Any]) -> None:
        doc = {"schema_version": STATE_SCHEMA_VERSION, "values": values}
        atomic_write_text(self.path, json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    def get(self, key: str) -> Any | None:
        return self._read().get(key)

    def set(self, key: str, value: Any) -> None:
        json.dumps(value)  # не JSON → TypeError до записи
        with file_lock(self._lock_path):
            values = self._read()
            values[key] = value
            self._write(values)

    def delete(self, key: str) -> bool:
        with file_lock(self._lock_path):
            values = self._read()
            if key not in values:
                return False
            del values[key]
            self._write(values)
            return True

    def items(self) -> dict[str, Any]:
        return self._read()


# ---------------------------------------------------------------------------
# Реестр
# ---------------------------------------------------------------------------


class FileRegistryStore:
    """``registry/registry.json`` в формате RegistryState; запись атомарная, под flock."""

    def __init__(self, root: Path) -> None:
        self.path = paths.registry_path(root)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._local = threading.local()

    def load(self) -> RegistryState:
        if not self.path.exists():
            return RegistryState()
        return read_json(self.path, RegistryState, REGISTRY_SCHEMA_VERSION, "registry")

    @contextmanager
    def transaction(self) -> Iterator[RegistryState]:
        current = getattr(self._local, "state", None)
        if current is not None:  # вложенный вызов — та же транзакция
            yield current
            return
        with file_lock(self._lock_path):
            state = self.load()
            self._local.state = state
            try:
                yield state
            finally:
                self._local.state = None
            atomic_write_text(self.path, state.model_dump_json(indent=2, by_alias=True) + "\n")


# ---------------------------------------------------------------------------
# Конфигурации решений
# ---------------------------------------------------------------------------


class FileDecisionConfigStore:
    def __init__(self, root: Path) -> None:
        self.root = paths.data_dir(root)
        self.dir = paths.decision_configs_root(self.root)

    def next_version(self) -> str:
        return paths.next_id(self.dir, "dc-", ".json")

    def add(self, config: DecisionConfig) -> None:
        target = paths.decision_config_path(config.version, self.root)
        with file_lock(self.dir / ".lock"):
            if target.exists():
                raise StorageConflict(f"configuration {config.version} already exists")
            write_decision_config(target, config)

    def get(self, version: str) -> DecisionConfig:
        p = paths.decision_config_path(version, self.root)
        if not p.exists():
            raise NotFound(f"decision configuration {version} not found")
        return read_decision_config(p)

    def versions(self) -> list[str]:
        if not self.dir.is_dir():
            return []
        return [p.stem for p in paths.sort_numbered(self.dir.glob("dc-*.json"))]


# ---------------------------------------------------------------------------
# Журнал решений
# ---------------------------------------------------------------------------

_IDS_RE = re.compile(r'"decision_id":"([^"]+)","payment_id":"([^"]+)"')
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class FileDecisionLog:
    """``decisions/<YYYY-MM-DD>.jsonl``, только дописывание.

    Поиск по decision_id / payment_id — по индексу в памяти: payment_id → decision_id и
    decision_id → (файл, смещение, длина) последней строки этого решения. Индекс строится один раз
    (O(размер журнала)), дальше дочитывается инкрементально: для каждого файла помнится inode и
    сколько байт проиндексировано, и читаются только дописанные байты (свои записи индексируются
    при записи, чужие — записал другой процесс, например CLI — при следующем обращении).
    Поэтому промах (новый payment_id — обычный случай) стоит O(1), а не чтения всего журнала.

    Какие файлы сверять: при каждом обращении — два последних (сегодня и вчера: дописывают только
    в файл дня ``created_at``); все — когда изменилась сама папка (новый файл или атомарная замена
    файла при удалении субъекта). Файл заменён (другой inode) или стал короче — индекс строится
    заново. Строка по смещению не та (файл переписан на месте) — тоже.
    """

    _TAIL_FILES = 2

    def __init__(self, root: Path) -> None:
        self.dir = paths.decision_log_dir(root)
        self._lock = threading.RLock()
        self.reset_index()

    def reset_index(self) -> None:
        """Забыть индекс (после переписывания файлов: удаление субъекта); построится при обращении."""
        with self._lock:
            self._built = False
            self._by_payment: dict[str, str] = {}
            self._pos: dict[str, tuple[str, int, int]] = {}
            self._state: dict[str, tuple[int, int]] = {}
            """Имя файла → (inode, проиндексировано байт: до конца последней целой строки)."""
            self._dir_mtime: int | None = None
            self._names: list[str] = []

    def _files(self, descending: bool = False) -> list[Path]:
        if not self.dir.is_dir():
            return []
        return sorted((p for p in self.dir.glob("*.jsonl") if _DAY_RE.match(p.stem)), reverse=descending)

    @staticmethod
    def _ids(line: str) -> tuple[str | None, str | None]:
        m = _IDS_RE.search(line)
        if m is not None:
            return m.group(1), m.group(2)
        raw = json.loads(line)
        return raw.get("decision_id"), raw.get("payment_id")

    def _note(self, name: str, offset: int, length: int, did: str, pid: str) -> None:
        self._by_payment.setdefault(pid, did)
        prev = self._pos.get(did)
        if prev is None or (name, offset) >= (prev[0], prev[1]):
            self._pos[did] = (name, offset, length)

    def _scan(self, name: str, ino: int, start: int) -> None:
        """Проиндексировать целые строки файла начиная с байта ``start``."""
        pos = start
        with (self.dir / name).open("rb") as fh:  # построчно: память — одна строка, не весь файл
            fh.seek(start)
            for raw in fh:
                if not raw.endswith(b"\n"):  # оборванная последняя строка (запись идёт) — в следующий раз
                    break
                line = raw[:-1]
                if line.strip():
                    did, pid = self._ids(line.decode("utf-8"))
                    if did and pid:
                        self._note(name, pos, len(line), did, pid)
                pos += len(raw)
        self._state[name] = (ino, pos)

    def _refresh(self) -> None:
        """Дочитать индекс до текущего состояния файлов (под ``self._lock``)."""
        try:
            dir_mtime = self.dir.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if dir_mtime != self._dir_mtime:
            self._names = [p.name for p in self._files()]
            self._dir_mtime = dir_mtime
            check = self._names
        else:
            check = self._names[-self._TAIL_FILES:]
        for name in check:
            try:
                st = (self.dir / name).stat()
            except FileNotFoundError:
                continue
            known = self._state.get(name)
            if known is None:
                self._scan(name, st.st_ino, 0)
            elif known[0] != st.st_ino or st.st_size < known[1]:
                self._rebuild()  # файл переписан: прежние смещения и id в нём недействительны
                return
            elif st.st_size > known[1]:
                self._scan(name, st.st_ino, known[1])
        self._built = True

    def _rebuild(self) -> None:
        self.reset_index()
        self._refresh()

    def append(self, records: Sequence[DecisionRecord]) -> int:
        with self._lock, file_lock(self.dir / ".lock"):
            self.dir.mkdir(parents=True, exist_ok=True)
            if self._built:
                self._refresh()  # под файловой блокировкой: чужие записи до нашей уже в индексе
            for r in records:
                path = decision_log_file(self.dir, r.created_at)
                line = (r.model_dump_json(by_alias=True) + "\n").encode("utf-8")
                with path.open("ab") as fh:
                    fh.seek(0, os.SEEK_END)
                    offset = fh.tell()
                    fh.write(line)
                    ino = os.fstat(fh.fileno()).st_ino
                if not self._built:
                    continue
                known = self._state.get(path.name)
                if known is None and offset == 0 or known is not None and known == (ino, offset):
                    self._note(path.name, offset, len(line) - 1, r.decision_id, r.payment_id)
                    self._state[path.name] = (ino, offset + len(line))
                    if path.name not in self._names:  # новый файл дня: папка сверится при обращении
                        self._names = sorted([*self._names, path.name])
            return len(records)

    def _read_at(self, decision_id: str) -> DecisionRecord | None:
        """Последняя запись решения по индексу; None — в индексе нет. Строка по смещению не та → KeyError."""
        at = self._pos.get(decision_id)
        if at is None:
            return None
        name, offset, length = at
        with (self.dir / name).open("rb") as fh:
            fh.seek(offset)
            line = fh.read(length).decode("utf-8", errors="replace")
        if f'"decision_id":"{decision_id}"' not in line:
            raise KeyError(decision_id)
        return parse_decision_line(line, name)

    def get(self, decision_id: str) -> DecisionRecord | None:
        with self._lock:
            self._refresh()
            try:
                return self._read_at(decision_id)
            except (KeyError, FileNotFoundError, ValueError):
                self._rebuild()
                return self._read_at(decision_id)

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        with self._lock:
            self._refresh()
            decision_id = self._by_payment.get(payment_id)
            if decision_id is None:  # индекс полон: такого платежа в журнале нет
                return None
        return self.get(decision_id)

    def query(
        self, query: DecisionLogQuery | None = None, *, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[DecisionRecord]:
        """Курсор — ``<YYYY-MM-DD>:<номер строки>`` последней выданной записи."""
        q = query or DecisionLogQuery()
        limit = check_limit(limit)
        after: tuple[str, int] | None = None
        if cursor is not None:
            day, _, line_no = cursor.partition(":")
            if not _DAY_RE.match(day) or not line_no.isdigit():
                raise ValueError(f"invalid cursor {cursor!r}")
            after = (day, int(line_no))
        lo = q.since.date() if q.since is not None else None
        hi = q.until.date() if q.until is not None else None
        out: list[DecisionRecord] = []
        last: tuple[str, int] | None = None
        for path in self._files(descending=q.descending):
            d = date.fromisoformat(path.stem)
            if (lo is not None and d < lo) or (hi is not None and d > hi):
                continue
            if after is not None:
                if (not q.descending and path.stem < after[0]) or (q.descending and path.stem > after[0]):
                    continue
            lines = list(enumerate(path.read_text(encoding="utf-8").splitlines()))
            if q.descending:
                lines.reverse()
            for i, line in lines:
                if after is not None and path.stem == after[0]:
                    if (not q.descending and i <= after[1]) or (q.descending and i >= after[1]):
                        continue
                if not line.strip():
                    continue
                if q.payment_id is not None and f'"payment_id":"{q.payment_id}"' not in line:
                    continue
                rec = parse_decision_line(line, f"{path.name}:{i + 1}")
                if not record_matches(rec, q):
                    continue
                if len(out) == limit:
                    return Page[DecisionRecord](items=out, next_cursor=f"{last[0]}:{last[1]}" if last else None)
                out.append(rec)
                last = (path.stem, i)
        return Page[DecisionRecord](items=out, next_cursor=None)


# ---------------------------------------------------------------------------
# Запуски обучения
# ---------------------------------------------------------------------------


class FileTrainingRuns:
    """``training_runs/<tr_NNNN>.json``. Запись атомарная (ход пишется каждые 2–10 с, читатель не должен видеть
    полузаписанный файл). Битый или пустой файл (сбой старой неатомарной записи, ручная правка) в
    :meth:`list` / :meth:`page` пропускается с предупреждением; :meth:`get` по такому id — ошибка чтения."""

    def __init__(self, root: Path) -> None:
        self.root = paths.data_dir(root)
        self.dir = self.root / "training_runs"
        self._warned: set[str] = set()

    def next_id(self) -> str:
        return paths.next_id(self.dir, "tr_", ".json")

    @staticmethod
    def _write(path: Path, run: TrainingRun) -> None:
        atomic_write_text(path, run.model_dump_json(indent=2, by_alias=True) + "\n")

    def save(self, run: TrainingRun) -> None:
        self._write(paths.training_run_path(run.run_id, self.root), run)

    def create(self, run: TrainingRun) -> None:
        target = paths.training_run_path(run.run_id, self.root)
        with file_lock(self.dir / ".lock"):
            if target.exists():
                raise StorageConflict(f"training run {run.run_id} already exists")
            self._write(target, run)

    def get(self, run_id: str) -> TrainingRun:
        p = paths.training_run_path(run_id, self.root)
        if not p.exists():
            raise NotFound(f"training run {run_id} not found")
        return read_json(p, TrainingRun, TRAINING_RUN_SCHEMA_VERSION, "training_run")

    def _load(self, p: Path) -> TrainingRun | None:
        """Запуск из файла; битый/пустой/исчезнувший — None (предупреждение один раз на файл)."""
        try:
            return self.get(p.stem)
        except NotFound:
            return None
        except Exception as exc:  # noqa: BLE001 - один битый файл не должен ронять список и статус
            if p.name not in self._warned:
                self._warned.add(p.name)
                log.warning("training run %s is unreadable and skipped: %s: %s", p.stem, type(exc).__name__, exc)
            return None

    def list(self) -> list[TrainingRun]:
        return [r for p in self._files() if (r := self._load(p)) is not None]

    def _files(self) -> list[Path]:
        if not self.dir.is_dir():
            return []
        return list(paths.sort_numbered(self.dir.glob("tr_*.json")))

    def page(
        self, *, descending: bool = True, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[TrainingRun]:
        """Курсор — число просмотренных файлов; битые файлы занимают место в странице, но не выдаются."""
        limit = check_limit(limit)
        files = self._files()
        if descending:
            files.reverse()
        start = _offset(cursor)
        chunk = files[start:start + limit]
        nxt = str(start + limit) if start + limit < len(files) else None
        return Page[TrainingRun](items=[r for p in chunk if (r := self._load(p)) is not None], next_cursor=nxt)


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------


class FileWatchlist:
    def __init__(self, root: Path) -> None:
        self.path = paths.data_dir(root) / "watchlist" / "entries.json"
        self._lock_path = self.path.with_name(self.path.name + ".lock")

    def _read(self) -> list[WatchlistEntry]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return [WatchlistEntry.model_validate(e) for e in raw.get("entries", [])]

    def _write(self, entries: list[WatchlistEntry]) -> None:
        doc = {"schema_version": STATE_SCHEMA_VERSION, "entries": [e.model_dump(mode="json") for e in entries]}
        atomic_write_text(self.path, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")

    def add(self, entry: WatchlistEntry) -> None:
        with file_lock(self._lock_path):
            entries = self._read()
            if any(e.entry_id == entry.entry_id for e in entries):
                raise StorageConflict(f"watchlist entry {entry.entry_id} already exists")
            self._write([*entries, entry])

    def get(self, entry_id: str) -> WatchlistEntry:
        for e in self._read():
            if e.entry_id == entry_id:
                return e
        raise NotFound(f"watchlist entry {entry_id} not found")

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        with file_lock(self._lock_path):
            entries = self._read()
            for i, e in enumerate(entries):
                if e.entry_id == entry_id:
                    if e.removed_at is not None:
                        return e
                    entries[i] = e.model_copy(update={"removed_at": at, "removed_by": by})
                    self._write(entries)
                    return entries[i]
        raise NotFound(f"watchlist entry {entry_id} not found")

    def list(
        self, *, include_removed: bool = False, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[WatchlistEntry]:
        """Курсор — число записей файла, уже просмотренных."""
        limit = check_limit(limit)
        entries = self._read()
        start = _offset(cursor)
        out: list[WatchlistEntry] = []
        for i in range(start, len(entries)):
            e = entries[i]
            if e.removed_at is not None and not include_removed:
                continue
            if len(out) == limit:
                return Page[WatchlistEntry](items=out, next_cursor=str(i))
            out.append(e)
        return Page[WatchlistEntry](items=out, next_cursor=None)


# ---------------------------------------------------------------------------
# Аудит
# ---------------------------------------------------------------------------


def _complete_end(path: Path) -> int:
    """Длина файла без оборванной последней строки (запись прервана сбоем: нет перевода строки в конце)."""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        end = fh.tell()
        pos = end
        while pos > 0:
            step = min(4096, pos)
            fh.seek(pos - step)
            chunk = fh.read(step)
            i = chunk.rfind(b"\n")
            if i >= 0:
                return pos - step + i + 1
            pos -= step
        return 0


def _last_line(path: Path) -> str | None:
    """Последняя целая строка (оборванный хвост без перевода строки не считается)."""
    if not path.exists():
        return None
    end = _complete_end(path)
    with path.open("rb") as fh:
        block, data = 4096, b""
        pos = end
        while pos > 0:
            step = min(block, pos)
            pos -= step
            fh.seek(pos)
            data = fh.read(step) + data
            if data.rstrip(b"\n").count(b"\n") >= 1:
                break
    lines = [ln for ln in data.decode("utf-8").splitlines() if ln.strip()]
    return lines[-1] if lines else None


class FileAudit:
    """``audit/audit.jsonl``, только добавление; проверка prev_hash и запись — под flock."""

    def __init__(self, root: Path) -> None:
        self.path = paths.data_dir(root) / "audit" / "audit.jsonl"
        self._lock_path = self.path.with_name(self.path.name + ".lock")

    def last(self) -> AuditEvent | None:
        line = _last_line(self.path)
        return AuditEvent.model_validate_json(line) if line is not None else None

    def append(self, event: AuditEvent) -> None:
        """Под блокировкой: оборванный хвост (сбой прошлой записи, её никто не подтвердил) отрезается —
        иначе каждое следующее действие упиралось бы в нечитаемую последнюю строку."""
        with file_lock(self._lock_path):
            last = self.last()
            expected = last.hash if last is not None else None
            if event.prev_hash != expected:
                raise StorageConflict(f"prev_hash {event.prev_hash!r} ≠ hash of the last record {expected!r}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                end = _complete_end(self.path)
                if end != self.path.stat().st_size:
                    with self.path.open("r+b") as fh:
                        fh.truncate(end)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")

    def list(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> Page[AuditEvent]:
        """Курсор — номер строки, с которой продолжать."""
        limit = check_limit(limit)
        if not self.path.exists():
            return Page[AuditEvent](items=[])
        start = _offset(cursor)
        out: list[AuditEvent] = []
        text = self.path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            text = text[: text.rfind("\n") + 1]  # оборванная последняя строка — не запись
        lines = [ln for ln in text.splitlines() if ln.strip()]
        for i in range(start, len(lines)):
            e = AuditEvent.model_validate_json(lines[i])
            if (since is not None and e.at < since) or (until is not None and e.at >= until):
                continue
            if len(out) == limit:
                return Page[AuditEvent](items=out, next_cursor=str(i))
            out.append(e)
        return Page[AuditEvent](items=out, next_cursor=None)
