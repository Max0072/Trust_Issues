"""Реестр моделей на одном JSON-файле с атомарной записью."""

from __future__ import annotations

import os
import re
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from ti.contracts import (
    REGISTRY_SCHEMA_VERSION,
    ActiveRelease,
    ModelEntry,
    ModelName,
    ModelStatus,
    ModelVersions,
    RegistryEvent,
    RegistryState,
    TrainingReport,
    read_json,
    read_model_manifest,
)


class RegistryError(Exception):
    """Недопустимый переход статуса, неизвестная версия или блокирующие проверки не пройдены."""


_LOCK = threading.RLock()
_ROLLBACK_DETAIL = "rollback"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def load_state(registry_path: Path) -> RegistryState:
    path = Path(registry_path)
    if not path.exists():
        return RegistryState()
    return read_json(path, RegistryState, REGISTRY_SCHEMA_VERSION, "registry")


def save_state(registry_path: Path, state: RegistryState) -> None:
    """Атомарная запись: временный файл в той же папке → fsync → os.replace."""
    path = Path(registry_path)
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


@contextmanager
def _transaction(registry_path: Path) -> Iterator[RegistryState]:
    """Прочитать → изменить → записать. При исключении файл не меняется."""
    with _LOCK:
        state = load_state(registry_path)
        yield state
        save_state(registry_path, state)


def _event(state: RegistryState, action: str, version: str, actor: str, detail: str = "") -> None:
    state.history.append(RegistryEvent(at=_now(), action=action, version=version, actor=actor, detail=detail))


def _find(state: RegistryState, version: str) -> ModelEntry:
    for e in state.entries:
        if e.version == version:
            return e
    raise RegistryError(f"нет версии {version} в реестре")


def _champion(state: RegistryState, name: ModelName) -> ModelEntry | None:
    for e in state.entries:
        if e.name == name and e.status == ModelStatus.CHAMPION:
            return e
    return None


def _version_number(name: str, version: str) -> int | None:
    m = re.fullmatch(rf"{re.escape(name)}-(\d+)", version)
    return int(m.group(1)) if m else None


def next_model_version(registry_path: Path, models_root: Path, name: ModelName) -> str:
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


def register(registry_path: Path, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry:
    manifest = read_model_manifest(package_dir)
    with _transaction(registry_path) as state:
        if any(e.version == manifest.version for e in state.entries):
            raise RegistryError(f"версия {manifest.version} уже зарегистрирована")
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
    registry_path: Path, version: str, decision_config_version: str, *, actor: str = "system"
) -> ModelEntry:
    with _transaction(registry_path) as state:
        entry = _find(state, version)
        entry.decision_config_version = decision_config_version
        _event(state, "attach_config", version, actor, decision_config_version)
    return entry


def _sort_key(e: ModelEntry) -> tuple:
    return (e.registered_at, _version_number(e.name.value, e.version) or 0)


def list_models(registry_path: Path, name: ModelName | None = None) -> list[ModelEntry]:
    entries = load_state(registry_path).entries
    if name is not None:
        entries = [e for e in entries if e.name == ModelName(name)]
    return sorted(entries, key=_sort_key, reverse=True)


def get_entry(registry_path: Path, version: str) -> ModelEntry:
    return _find(load_state(registry_path), version)


def champion(registry_path: Path, name: ModelName) -> ModelEntry | None:
    """Текущая версия модели (CHAMPION) по имени; нет — None."""
    return _champion(load_state(registry_path), ModelName(name))


def approve(
    registry_path: Path, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = ""
) -> ModelEntry:
    with _transaction(registry_path) as state:
        entry = _find(state, version)
        if entry.status != ModelStatus.CANDIDATE:
            raise RegistryError(f"{version}: approve только из CANDIDATE, сейчас {entry.status}")
        if report.model_version != version:
            raise RegistryError(f"{version}: отчёт относится к {report.model_version}")
        failures = report.blocking_failures
        if failures and not force:
            raise RegistryError(
                f"{version}: блокирующие проверки не пройдены: {', '.join(failures)} "
                "(одобрить вопреки им можно только явным force)"
            )
        entry.status = ModelStatus.CHALLENGER
        if failures:
            entry.forced_approval = list(failures)
            detail = f"FORCED: {', '.join(failures)}" + (f"; {reason}" if reason else "")
        else:
            detail = reason
        _event(state, "approve", version, actor, detail)
    return entry


def set_active_decision_config(registry_path: Path, decision_config_version: str, *, actor: str) -> RegistryState:
    """Сделать конфигурацию решений активной без смены моделей (PUT /v1/decision-config).
    Совместимость конфигурации с CHAMPION проверяет вызывающий (check_config_models)."""
    with _transaction(registry_path) as state:
        if _champion(state, ModelName.FRAUD) is None:
            raise RegistryError("нет CHAMPION модели fraud: конфигурацию решений выпускает promote")
        prev = state.active_decision_config
        state.active_decision_config = decision_config_version
        _event(state, "set_config", decision_config_version, actor, f"from {prev}")
    return state


def promote(registry_path: Path, version: str, *, actor: str) -> ModelEntry:
    with _transaction(registry_path) as state:
        entry = _find(state, version)
        if entry.status != ModelStatus.CHALLENGER:
            raise RegistryError(f"{version}: promote только из CHALLENGER, сейчас {entry.status}")
        if entry.name == ModelName.FRAUD and not entry.decision_config_version:
            raise RegistryError(f"{version}: к модели fraud не привязана конфигурация решений")
        prev = _champion(state, entry.name)
        if prev is not None:
            prev.status = ModelStatus.RETIRED
            _event(state, "retire", prev.version, actor, f"replaced by {version}")
        entry.status = ModelStatus.CHAMPION
        if entry.name == ModelName.FRAUD:
            state.active_decision_config = entry.decision_config_version
        _event(state, "promote", version, actor, entry.decision_config_version or "")
    return entry


def _rollback_target(state: RegistryState, name: ModelName, current: ModelEntry) -> ModelEntry | None:
    """Последний по времени RETIRED этой модели, кроме версий, снятых откатом."""
    rolled_back = {
        ev.version for ev in state.history if ev.action == "retire" and ev.detail.startswith(_ROLLBACK_DETAIL)
    }
    retired_at: dict[str, int] = {}
    for i, ev in enumerate(state.history):
        if ev.action == "retire":
            retired_at[ev.version] = i
    candidates = [
        e
        for e in state.entries
        if e.name == name and e.status == ModelStatus.RETIRED and e.version != current.version
        and e.version not in rolled_back
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda e: (retired_at.get(e.version, -1), _version_number(name.value, e.version) or 0))


def rollback(registry_path: Path, name: ModelName, *, actor: str) -> ModelEntry:
    name = ModelName(name)
    with _transaction(registry_path) as state:
        current = _champion(state, name)
        if current is None:
            raise RegistryError(f"{name}: нет CHAMPION, откатывать нечего")
        target = _rollback_target(state, name, current)
        if target is None:
            raise RegistryError(f"{name}: нет прежней версии для отката")
        if name == ModelName.FRAUD and not target.decision_config_version:
            raise RegistryError(f"{target.version}: нет привязанной конфигурации решений")
        current.status = ModelStatus.RETIRED
        _event(state, "retire", current.version, actor, f"{_ROLLBACK_DETAIL} to {target.version}")
        target.status = ModelStatus.CHAMPION
        if name == ModelName.FRAUD:
            state.active_decision_config = target.decision_config_version
        _event(state, "rollback", target.version, actor, f"from {current.version}")
    return target


def active_release(registry_path: Path) -> ActiveRelease:
    state = load_state(registry_path)
    champs = {n: _champion(state, n) for n in ModelName}
    models = None
    if all(champs.values()):
        models = ModelVersions(
            fraud=champs[ModelName.FRAUD].version,  # type: ignore[union-attr]
            scam_type=champs[ModelName.SCAM_TYPE].version,  # type: ignore[union-attr]
            mule=champs[ModelName.MULE].version,  # type: ignore[union-attr]
        )
    return ActiveRelease(models=models, decision_config_version=state.active_decision_config)


def release_versions(registry_path: Path, training_run_id: str) -> ModelVersions:
    entries = [e for e in load_state(registry_path).entries if e.training_run_id == training_run_id]
    found: dict[ModelName, ModelEntry] = {}
    for e in sorted(entries, key=_sort_key):
        found[e.name] = e
    missing = [n.value for n in ModelName if n not in found]
    if missing:
        raise RegistryError(f"запуск {training_run_id}: нет моделей {', '.join(missing)}")
    return ModelVersions(
        fraud=found[ModelName.FRAUD].version,
        scam_type=found[ModelName.SCAM_TYPE].version,
        mule=found[ModelName.MULE].version,
    )
