"""Model registry: versions, statuses CANDIDATE → CHALLENGER → CHAMPION → RETIRED, rollback.

Owns ``data/registry/registry.json`` (ti.contracts.RegistryState). Does not modify or copy
model packages: stores the package path relative to the data root.
Every action is written to RegistryState.history with the actor.

A release is the three models of one training run (training_run_id) plus the decision configuration
bound to its fraud model. promote and rollback change the release as a whole, in one
transaction: all three CHAMPIONs and active_decision_config change together. Transactions
are protected against threads and other processes (fcntl.flock on ``registry.json.lock``).

Where the registry lives is decided by the assembly layer: every function takes
``registry_path`` — a path to ``registry.json`` (a file, as before) or a
``ti.contracts.RegistryStore``
(``ti.storage``: files or Postgres); transactions — ``RegistryStore.transaction``.

Imports only ti.contracts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ti.contracts import ActiveRelease, ModelEntry, ModelName, ModelVersions, RegistryState, TrainingReport


from ti.registry import _store
from ti.registry._store import Registry, RegistryError, champion, save_state

__all__ = [
    "Registry", "RegistryError", "load_state", "next_model_version", "register", "attach_decision_config", "list_models",
    "get_entry", "approve", "promote", "rollback", "active_release", "release_versions", "champion", "save_state",
    "set_active_decision_config",
]


def load_state(registry_path: Registry) -> RegistryState:
    """Read the registry; no file → empty RegistryState. Checks schema_version."""
    return _store.load_state(registry_path)


def next_model_version(registry_path: Registry, models_root: Path, name: ModelName) -> str:
    """Next version ``<name>-<NNNN>``: greater than any in the registry and in ``models_root``."""
    return _store.next_model_version(registry_path, models_root, name)


def register(registry_path: Registry, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry:
    """Register a trained package as CANDIDATE (reads the package manifest).
    Registering the same version again → RegistryError."""
    return _store.register(registry_path, package_dir, data_root=data_root, actor=actor)


def attach_decision_config(
    registry_path: Registry, version: str, decision_config_version: str, *, actor: str = "system"
) -> ModelEntry:
    """Bind a draft of thresholds to a model version (released together with it)."""
    return _store.attach_decision_config(registry_path, version, decision_config_version, actor=actor)


def list_models(registry_path: Registry, name: ModelName | None = None) -> list[ModelEntry]:
    """All versions (or those of one model), newest first."""
    return _store.list_models(registry_path, name)


def get_entry(registry_path: Registry, version: str) -> ModelEntry:
    """Entry by version; missing → RegistryError."""
    return _store.get_entry(registry_path, version)


def approve(
    registry_path: Registry, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = ""
) -> ModelEntry:
    """CANDIDATE → CHALLENGER. Refused (RegistryError) if report.model_version != version or
    report.blocking_failures is not empty. ``force=True`` approves despite blocking failures:
    their list is written to ModelEntry.forced_approval, and history gets an approve event with
    detail ``FORCED: ...`` (and ``reason``)."""
    return _store.approve(registry_path, version, report, actor=actor, force=force, reason=reason)


def set_active_decision_config(registry_path: Registry, decision_config_version: str, *, actor: str,
                               detail: str = "") -> RegistryState:
    """Active decision configuration = ``decision_config_version`` (models do not change);
    a set_config event in history (detail ``from <previous>[; detail]``). No CHAMPION fraud model →
    RegistryError."""
    return _store.set_active_decision_config(registry_path, decision_config_version, actor=actor, detail=detail)


def promote(
    registry_path: Registry, version: str, *, actor: str, check: Callable[[ActiveRelease], None] | None = None
) -> ModelEntry:
    """Release ``version`` (the three models of its training run) CHALLENGER → CHAMPION as a whole;
    previous CHAMPIONs → RETIRED; active_decision_config = the release's fraud model configuration.
    Not all release models approved, fraud has no configuration, no training_run_id → RegistryError.
    Release already active → no changes. ``check(new release)`` is called before writing:
    an exception from it cancels the operation (the registry is unchanged)."""
    return _store.promote(registry_path, version, actor=actor, check=check)


def rollback(
    registry_path: Registry, name: ModelName, *, actor: str, check: Callable[[ActiveRelease], None] | None = None
) -> ModelEntry:
    """Roll back the whole release: current CHAMPIONs → RETIRED, the last retired release
    (three models of one run, not retired by a rollback) → CHAMPION together with its fraud
    configuration.
    Returns the new CHAMPION of model ``name``; nothing to roll back to → RegistryError.
    ``check`` — as in :func:`promote`."""
    return _store.rollback(registry_path, name, actor=actor, check=check)


def active_release(registry_path: Registry) -> ActiveRelease:
    """The CHAMPION of each model and the active decision configuration."""
    return _store.active_release(registry_path)


def release_versions(registry_path: Registry, training_run_id: str) -> ModelVersions:
    """Versions of the three models of one training run; any missing → RegistryError."""
    return _store.release_versions(registry_path, training_run_id)
