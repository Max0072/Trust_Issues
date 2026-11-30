"""Model registry: RegistryState kept in a ``RegistryStore`` (from the assembly layer) or,
if a path is given, in a single JSON file with atomic writes (previous behaviour)."""

from __future__ import annotations

import fcntl
import os
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

from ti.contracts import (
    REGISTRY_SCHEMA_VERSION,
    ActiveRelease,
    ModelEntry,
    ModelName,
    ModelStatus,
    ModelVersions,
    RegistryEvent,
    RegistryState,
    RegistryStore,
    TrainingReport,
    read_json,
    read_model_manifest,
)


class RegistryError(Exception):
    """Invalid status transition, unknown version, or blocking checks not passed."""


_LOCK = threading.RLock()
_ROLLBACK_DETAIL = "rollback"


def _now() -> datetime:
    return datetime.now(timezone.utc)


Registry = Path | RegistryStore
"""Where the registry lives: a path to registry.json or a store from ti.contracts.storage."""


def _is_path(registry: Registry) -> bool:
    return isinstance(registry, (str, os.PathLike))


def load_state(registry_path: Registry) -> RegistryState:
    if not _is_path(registry_path):
        return registry_path.load()  # type: ignore[union-attr]
    path = Path(registry_path)  # type: ignore[arg-type]
    if not path.exists():
        return RegistryState()
    return read_json(path, RegistryState, REGISTRY_SCHEMA_VERSION, "registry")


def save_state(registry_path: Registry, state: RegistryState) -> None:
    """Atomic write: temp file in the same folder → fsync → os.replace 
    (a store — by transaction)."""
    if not _is_path(registry_path):
        with registry_path.transaction() as cur:  # type: ignore[union-attr]
            for name in RegistryState.model_fields:
                setattr(cur, name, getattr(state, name))
        return
    path = Path(registry_path)  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    data = state.model_dump_json(indent=2, by_alias=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


_DEPTH = threading.local()


@contextmanager
def _file_lock(registry_path: Registry) -> Iterator[None]:
    """Inter-process lock (fcntl.flock on ``registry.json.lock``); reentrant within a thread."""
    depth = getattr(_DEPTH, "n", 0)
    if depth:
        _DEPTH.n = depth + 1
        try:
            yield
        finally:
            _DEPTH.n -= 1
        return
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_name(path.name + ".lock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _DEPTH.n = 1
        try:
            yield
        finally:
            _DEPTH.n = 0
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def _transaction(registry_path: Registry) -> Iterator[RegistryState]:
    """Read → modify → write under a thread and process lock. On exception the file is unchanged."""
    if not _is_path(registry_path):
        with registry_path.transaction() as state:  # type: ignore[union-attr]
            yield state
        return
    with _LOCK, _file_lock(registry_path):  # type: ignore[arg-type]
        state = load_state(registry_path)
        yield state
        save_state(registry_path, state)


def _event(state: RegistryState, action: str, version: str, actor: str, detail: str = "") -> None:
    state.history.append(RegistryEvent(at=_now(), action=action, version=version, actor=actor, detail=detail))


def _find(state: RegistryState, version: str) -> ModelEntry:
    for e in state.entries:
        if e.version == version:
            return e
    raise RegistryError(f"version {version} not in the registry")


def _champion(state: RegistryState, name: ModelName) -> ModelEntry | None:
    for e in state.entries:
        if e.name == name and e.status == ModelStatus.CHAMPION:
            return e
    return None


def _version_number(name: str, version: str) -> int | None:
    m = re.fullmatch(rf"{re.escape(name)}-(\d+)", version)
    return int(m.group(1)) if m else None


def next_model_version(registry_path: Registry, models_root: Path, name: ModelName) -> str:
    name = ModelName(name)
    best = 0
    for e in load_state(registry_path).entries:
        n = _version_number(name.value, e.version)
        if n is not None:
            best = max(best, n)
    root = Path(models_root)
    if root.exists():
        for p in root.iterdir():
            n = _version_number(name.value, p.name)
            if n is not None:
                best = max(best, n)
    return f"{name.value}-{best + 1:04d}"


def _relative(package_dir: Path, data_root: Path) -> str:
    try:
        return Path(package_dir).resolve().relative_to(Path(data_root).resolve()).as_posix()
    except ValueError:
        return str(Path(package_dir).resolve())


def register(registry_path: Registry, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry:
    manifest = read_model_manifest(package_dir)
    with _transaction(registry_path) as state:
        if any(e.version == manifest.version for e in state.entries):
            raise RegistryError(f"version {manifest.version} already registered")
        entry = ModelEntry(
            name=manifest.name,
            version=manifest.version,
            status=ModelStatus.CANDIDATE,
            package_dir=_relative(package_dir, data_root),
            training_run_id=manifest.training_run_id,
            feature_set_version=manifest.feature_set_version,
            registered_at=_now(),
            metrics=dict(manifest.metrics),
        )
        state.entries.append(entry)
        _event(state, "register", entry.version, actor)
    return entry


def attach_decision_config(
    registry_path: Registry, version: str, decision_config_version: str, *, actor: str = "system"
) -> ModelEntry:
    with _transaction(registry_path) as state:
        entry = _find(state, version)
        entry.decision_config_version = decision_config_version
        _event(state, "attach_config", version, actor, decision_config_version)
    return entry


def _sort_key(e: ModelEntry) -> tuple:
    return (e.registered_at, _version_number(e.name.value, e.version) or 0)


def list_models(registry_path: Registry, name: ModelName | None = None) -> list[ModelEntry]:
    entries = load_state(registry_path).entries
    if name is not None:
        entries = [e for e in entries if e.name == ModelName(name)]
    return sorted(entries, key=_sort_key, reverse=True)


def get_entry(registry_path: Registry, version: str) -> ModelEntry:
    return _find(load_state(registry_path), version)


def champion(registry_path: Registry, name: ModelName) -> ModelEntry | None:
    """Current model version (CHAMPION) by name; none — None."""
    return _champion(load_state(registry_path), ModelName(name))


def approve(
    registry_path: Registry, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = ""
) -> ModelEntry:
    with _transaction(registry_path) as state:
        entry = _find(state, version)
        if entry.status != ModelStatus.CANDIDATE:
            raise RegistryError(f"{version}: approve only from CANDIDATE, current status {entry.status}")
        if report.model_version != version:
            raise RegistryError(f"{version}: the report belongs to {report.model_version}")
        failures = report.blocking_failures
        if failures and not force:
            raise RegistryError(
                f"{version}: blocking checks failed: {', '.join(failures)} "
                "(approving despite them requires an explicit force)"
            )
        entry.status = ModelStatus.CHALLENGER
        if failures:
            entry.forced_approval = list(failures)
            detail = f"FORCED: {', '.join(failures)}" + (f"; {reason}" if reason else "")
        else:
            detail = reason
        _event(state, "approve", version, actor, detail)
    return entry


def set_active_decision_config(registry_path: Registry, decision_config_version: str, *, actor: str,
                               detail: str = "") -> RegistryState:
    """Make a decision configuration active without changing models
    (PUT /v1/settings/decision-config).
    The caller checks configuration compatibility with CHAMPION (check_config_models). ``detail`` —
    appended to the event after ``from <previous>`` (e.g. a forced change despite control cases)."""
    with _transaction(registry_path) as state:
        if _champion(state, ModelName.FRAUD) is None:
            raise RegistryError("no CHAMPION fraud model: the decision configuration is released by promote")
        prev = state.active_decision_config
        state.active_decision_config = decision_config_version
        _event(state, "set_config", decision_config_version, actor, f"from {prev}" + (f"; {detail}" if detail else ""))
    return state


ReleaseCheck = Callable[[ActiveRelease], None]
"""Release check before the registry is written: raises an exception — the registry is unchanged."""


def _release_of(state: RegistryState) -> ActiveRelease:
    champs = {n: _champion(state, n) for n in ModelName}
    models = None
    if all(champs.values()):
        models = ModelVersions(
            fraud=champs[ModelName.FRAUD].version,  # type: ignore[union-attr]
            scam_type=champs[ModelName.SCAM_TYPE].version,  # type: ignore[union-attr]
            mule=champs[ModelName.MULE].version,  # type: ignore[union-attr]
        )
    return ActiveRelease(models=models, decision_config_version=state.active_decision_config)


def _release_members(state: RegistryState, training_run_id: str | None, what: str) -> dict[ModelName, ModelEntry]:
    """Three models of one training run (the latest version of each name)."""
    if training_run_id is None:
        raise RegistryError(f"{what}: no training_run_id — cannot determine the release (three models from one run)")
    found: dict[ModelName, ModelEntry] = {}
    for e in sorted((e for e in state.entries if e.training_run_id == training_run_id), key=_sort_key):
        found[e.name] = e
    missing = [n.value for n in ModelName if n not in found]
    if missing:
        raise RegistryError(f"release {training_run_id}: missing models {', '.join(missing)}")
    return found


def _activate(
    state: RegistryState, members: dict[ModelName, ModelEntry], *, actor: str, action: str, retire_detail: str
) -> None:
    """Make ``members`` CHAMPION (previous CHAMPIONs → RETIRED) and make their fraud configuration
    active."""
    fraud = members[ModelName.FRAUD]
    if not fraud.decision_config_version:
        raise RegistryError(f"{fraud.version}: no decision configuration is attached to the fraud model")
    for name, entry in members.items():
        prev = _champion(state, name)
        if prev is not None and prev.version != entry.version:
            prev.status = ModelStatus.RETIRED
            _event(state, "retire", prev.version, actor, retire_detail)
    prev_config = state.active_decision_config
    for name in ModelName:
        entry = members[name]
        was = entry.status
        entry.status = ModelStatus.CHAMPION
        if was != ModelStatus.CHAMPION:
            _event(state, action, entry.version, actor, f"release {entry.training_run_id}; {fraud.decision_config_version}")
    state.active_decision_config = fraud.decision_config_version
    if prev_config != state.active_decision_config:
        _event(state, "set_config", fraud.decision_config_version, actor, f"{action}; from {prev_config}")


def promote(registry_path: Registry, version: str, *, actor: str, check: ReleaseCheck | None = None) -> ModelEntry:
    with _transaction(registry_path) as state:
        entry = _find(state, version)
        members = _release_members(state, entry.training_run_id, version)
        if all(m.status == ModelStatus.CHAMPION for m in members.values()):
            return entry  # release already active: change nothing
        not_ready = [m.version for m in members.values() if m.status not in (ModelStatus.CHALLENGER, ModelStatus.CHAMPION)]
        if not_ready:
            raise RegistryError(
                f"{version}: promote of release {entry.training_run_id} only when all its models are CHALLENGER; "
                f"not approved: {', '.join(f'{v} ({_find(state, v).status})' for v in not_ready)}"
            )
        _activate(state, members, actor=actor, action="promote", retire_detail=f"replaced by release {entry.training_run_id}")
        if check is not None:
            check(_release_of(state))
    return entry


def _rollback_target(state: RegistryState, current: dict[ModelName, ModelEntry]) -> dict[ModelName, ModelEntry] | None:
    """The most recently retired release (all three models RETIRED), except those retired by a
    rollback and the current one."""
    rolled_back = {
        ev.version for ev in state.history if ev.action == "retire" and ev.detail.startswith(_ROLLBACK_DETAIL)
    }
    retired_at: dict[str, int] = {}
    for i, ev in enumerate(state.history):
        if ev.action == "retire":
            retired_at[ev.version] = i
    current_versions = {e.version for e in current.values()}
    best: tuple[tuple[int, int], dict[ModelName, ModelEntry]] | None = None
    for run_id in sorted({e.training_run_id for e in state.entries if e.training_run_id}):
        try:
            members = _release_members(state, run_id, run_id)
        except RegistryError:
            continue
        vs = [m.version for m in members.values()]
        if any(m.status != ModelStatus.RETIRED for m in members.values()):
            continue
        if set(vs) & (rolled_back | current_versions):
            continue
        key = (max(retired_at.get(v, -1) for v in vs), _version_number("fraud", members[ModelName.FRAUD].version) or 0)
        if best is None or key > best[0]:
            best = (key, members)
    return best[1] if best else None


def rollback(registry_path: Registry, name: ModelName, *, actor: str, check: ReleaseCheck | None = None) -> ModelEntry:
    name = ModelName(name)
    with _transaction(registry_path) as state:
        if _champion(state, name) is None:
            raise RegistryError(f"{name}: no CHAMPION, nothing to roll back")
        current = {n: e for n in ModelName if (e := _champion(state, n)) is not None}
        target = _rollback_target(state, current)
        if target is None:
            raise RegistryError(f"{name}: no previous release (three models from one run) to roll back to")
        run_id = target[ModelName.FRAUD].training_run_id
        if not target[ModelName.FRAUD].decision_config_version:
            raise RegistryError(f"{target[ModelName.FRAUD].version}: no attached decision configuration")
        _activate(state, target, actor=actor, action="rollback", retire_detail=f"{_ROLLBACK_DETAIL} to release {run_id}")
        if check is not None:
            check(_release_of(state))
    return target[name]


def active_release(registry_path: Registry) -> ActiveRelease:
    return _release_of(load_state(registry_path))


def release_versions(registry_path: Registry, training_run_id: str) -> ModelVersions:
    entries = [e for e in load_state(registry_path).entries if e.training_run_id == training_run_id]
    found: dict[ModelName, ModelEntry] = {}
    for e in sorted(entries, key=_sort_key):
        found[e.name] = e
    missing = [n.value for n in ModelName if n not in found]
    if missing:
        raise RegistryError(f"run {training_run_id}: missing models {', '.join(missing)}")
    return ModelVersions(
        fraud=found[ModelName.FRAUD].version,
        scam_type=found[ModelName.SCAM_TYPE].version,
        mule=found[ModelName.MULE].version,
    )
