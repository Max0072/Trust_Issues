"""File storages in TI_DATA_DIR. The existing format (the one the modules and the assembly layer wrote):

| Storage | Files |
| --- | --- |
| service state | ``state/service_state.json`` (new file) |
| registry | ``registry/registry.json`` (+ ``registry.json.lock``, the same lock as ti.registry) |
| decision configurations | ``config/decision/<dc-NNNN>.json`` |
| decision journal | ``decisions/<YYYY-MM-DD>.jsonl`` |
| training runs | ``training_runs/<tr_NNNN>.json`` |
| watchlist | ``watchlist/entries.json`` (new file) |
| audit | ``audit/audit.jsonl`` (new file) |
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
# Service state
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
        json.dumps(value)  # not JSON → TypeError before the write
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
# Registry
# ---------------------------------------------------------------------------


class FileRegistryStore:
    """``registry/registry.json`` in RegistryState format; atomic write, under flock."""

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
        if current is not None:  # nested call — the same transaction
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
# Decision configurations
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
# Decision journal
# ---------------------------------------------------------------------------

_IDS_RE = re.compile(r'"decision_id":"([^"]+)","payment_id":"([^"]+)"')
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class FileDecisionLog:
    """``decisions/<YYYY-MM-DD>.jsonl``, append only.

    Lookup by decision_id / payment_id uses an in-memory index: payment_id → decision_id and
    decision_id → (file, offset, length) of the last line of that decision. The index is built once
    (O(journal size)), then read incrementally: for each file the inode and the number of indexed
    bytes are remembered, and only appended bytes are read (own records are indexed
    on write, others — written by another process, e.g. the CLI — on the next access).
    So a miss (a new payment_id — the usual case) costs O(1) rather than reading the whole journal.

    Which files to check: on every access, the last two (today and yesterday: records are only appended
    to the file of their ``created_at`` day); all of them when the folder itself changed (a new file or an atomic replacement
    of a file during subject erasure). A file replaced (different inode) or shorter — the index is rebuilt
    from scratch. The line at the offset is not the expected one (file rewritten in place) — likewise.
    """

    _TAIL_FILES = 2

    def __init__(self, root: Path) -> None:
        self.dir = paths.decision_log_dir(root)
        self._lock = threading.RLock()
        self.reset_index()

    def reset_index(self) -> None:
        """Forget the index (after files were rewritten: subject erasure); it is rebuilt on access."""
        with self._lock:
            self._built = False
            self._by_payment: dict[str, str] = {}
            self._pos: dict[str, tuple[str, int, int]] = {}
            self._state: dict[str, tuple[int, int]] = {}
            """File name → (inode, bytes indexed: up to the end of the last complete line)."""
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
        """Index the complete lines of a file starting at byte ``start``."""
        pos = start
        with (self.dir / name).open("rb") as fh:  # line by line: memory holds one line, not the whole file
            fh.seek(start)
            for raw in fh:
                if not raw.endswith(b"\n"):  # truncated last line (a write is in progress) — next time
                    break
                line = raw[:-1]
                if line.strip():
                    did, pid = self._ids(line.decode("utf-8"))
                    if did and pid:
                        self._note(name, pos, len(line), did, pid)
                pos += len(raw)
        self._state[name] = (ino, pos)

    def _refresh(self) -> None:
        """Bring the index up to the current state of the files (under ``self._lock``)."""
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
                self._rebuild()  # file rewritten: earlier offsets and ids in it are invalid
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
                self._refresh()  # under the file lock: others' records written before ours are already indexed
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
                    if path.name not in self._names:  # a new day file: the folder is checked on access
                        self._names = sorted([*self._names, path.name])
            return len(records)

    def _read_at(self, decision_id: str) -> DecisionRecord | None:
        """The last record of a decision from the index; None — not in the index. Wrong line at the offset → KeyError."""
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
            if decision_id is None:  # the index is complete: no such payment in the journal
                return None
        return self.get(decision_id)

    def query(
        self, query: DecisionLogQuery | None = None, *, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[DecisionRecord]:
        """Cursor — ``<YYYY-MM-DD>:<line number>`` of the last returned record."""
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
# Training runs
# ---------------------------------------------------------------------------


class FileTrainingRuns:
    """``training_runs/<tr_NNNN>.json``. Atomic write (progress is written every 2–10 s, a reader must not see
    a half-written file). A corrupt or empty file (a crash of an old non-atomic write, a manual edit) is
    skipped with a warning in :meth:`list` / :meth:`page`; :meth:`get` for such an id is a read error."""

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
        """A run from a file; corrupt/empty/vanished — None (warning once per file)."""
        try:
            return self.get(p.stem)
        except NotFound:
            return None
        except Exception as exc:  # noqa: BLE001 - one corrupt file must not break the listing and the status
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
        """Cursor — the number of files viewed; corrupt files take space in the page but are not returned."""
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
        """Cursor — the number of file records already viewed."""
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
# Audit
# ---------------------------------------------------------------------------


def _complete_end(path: Path) -> int:
    """File length without a truncated last line (a write interrupted by a crash: no newline at the end)."""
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
    """The last complete line (a truncated tail without a newline does not count)."""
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
    """``audit/audit.jsonl``, append only; the prev_hash check and the write happen under flock."""

    def __init__(self, root: Path) -> None:
        self.path = paths.data_dir(root) / "audit" / "audit.jsonl"
        self._lock_path = self.path.with_name(self.path.name + ".lock")

    def last(self) -> AuditEvent | None:
        line = _last_line(self.path)
        return AuditEvent.model_validate_json(line) if line is not None else None

    def append(self, event: AuditEvent) -> None:
        """Under the lock: a truncated tail (a crash of the previous write, which nobody acknowledged) is cut off —
        otherwise every following action would hit an unreadable last line."""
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
        """Cursor — the line number to continue from."""
        limit = check_limit(limit)
        if not self.path.exists():
            return Page[AuditEvent](items=[])
        start = _offset(cursor)
        out: list[AuditEvent] = []
        text = self.path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            text = text[: text.rfind("\n") + 1]  # a truncated last line is not a record
        lines = [ln for ln in text.splitlines() if ln.strip()]
        for i in range(start, len(lines)):
            e = AuditEvent.model_validate_json(lines[i])
            if (since is not None and e.at < since) or (until is not None and e.at >= until):
                continue
            if len(out) == limit:
                return Page[AuditEvent](items=out, next_cursor=str(i))
            out.append(e)
        return Page[AuditEvent](items=out, next_cursor=None)
