"""Реестр моделей: версии, статусы CANDIDATE → CHALLENGER → CHAMPION → RETIRED, откат.

Владеет ``data/registry/registry.json`` (ti.contracts.RegistryState). Пакеты моделей
не меняет и не копирует: хранит путь к пакету относительно корня данных.
Каждое действие пишется в RegistryState.history с actor.

Модель и её черновик порогов выпускаются вместе: promote модели fraud делает
active_decision_config = entry.decision_config_version. rollback возвращает
предыдущую пару «модель + конфигурация».

Импортирует только ti.contracts.
"""

from __future__ import annotations

from pathlib import Path

from ti.contracts import ActiveRelease, ModelEntry, ModelName, ModelVersions, RegistryState, TrainingReport


from ti.registry import _store
from ti.registry._store import RegistryError, champion, save_state

__all__ = [
    "RegistryError", "load_state", "next_model_version", "register", "attach_decision_config", "list_models",
    "get_entry", "approve", "promote", "rollback", "active_release", "release_versions", "champion", "save_state",
    "set_active_decision_config",
]


def load_state(registry_path: Path) -> RegistryState:
    """Прочитать реестр; файла нет → пустой RegistryState. Проверяет schema_version."""
    return _store.load_state(registry_path)


def next_model_version(registry_path: Path, models_root: Path, name: ModelName) -> str:
    """Следующая версия ``<name>-<NNNN>``: больше любой в реестре и в ``models_root``."""
    return _store.next_model_version(registry_path, models_root, name)


def register(registry_path: Path, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry:
    """Зарегистрировать обученный пакет как CANDIDATE (читает manifest пакета).
    Повторная регистрация той же версии → RegistryError."""
    return _store.register(registry_path, package_dir, data_root=data_root, actor=actor)


def attach_decision_config(
    registry_path: Path, version: str, decision_config_version: str, *, actor: str = "system"
) -> ModelEntry:
    """Привязать черновик порогов к версии модели (выпускается вместе с ней)."""
    return _store.attach_decision_config(registry_path, version, decision_config_version, actor=actor)


def list_models(registry_path: Path, name: ModelName | None = None) -> list[ModelEntry]:
    """Все версии (или одной модели), новые первыми."""
    return _store.list_models(registry_path, name)


def get_entry(registry_path: Path, version: str) -> ModelEntry:
    """Запись по версии; нет → RegistryError."""
    return _store.get_entry(registry_path, version)


def approve(
    registry_path: Path, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = ""
) -> ModelEntry:
    """CANDIDATE → CHALLENGER. Отказ (RegistryError), если report.model_version != version или
    report.blocking_failures не пуст. ``force=True`` одобряет вопреки блокирующим провалам:
    их список пишется в ModelEntry.forced_approval, а в history — событие approve с detail
    ``FORCED: ...`` (и ``reason``)."""
    return _store.approve(registry_path, version, report, actor=actor, force=force, reason=reason)


def set_active_decision_config(registry_path: Path, decision_config_version: str, *, actor: str) -> RegistryState:
    """Активная конфигурация решений = ``decision_config_version`` (модели не меняются);
    событие set_config в history. Нет CHAMPION модели fraud → RegistryError."""
    return _store.set_active_decision_config(registry_path, decision_config_version, actor=actor)


def promote(registry_path: Path, version: str, *, actor: str) -> ModelEntry:
    """CHALLENGER → CHAMPION; прежний CHAMPION этой модели → RETIRED. Для fraud также
    active_decision_config = decision_config_version записи (нет привязки → RegistryError)."""
    return _store.promote(registry_path, version, actor=actor)


def rollback(registry_path: Path, name: ModelName, *, actor: str) -> ModelEntry:
    """Текущий CHAMPION → RETIRED, последний RETIRED этой модели → CHAMPION (и его конфигурация
    для fraud). Возвращает новый CHAMPION; некуда откатываться → RegistryError."""
    return _store.rollback(registry_path, name, actor=actor)


def active_release(registry_path: Path) -> ActiveRelease:
    """CHAMPION каждой модели и активная конфигурация решений."""
    return _store.active_release(registry_path)


def release_versions(registry_path: Path, training_run_id: str) -> ModelVersions:
    """Версии трёх моделей одного запуска обучения; не хватает какой-то → RegistryError."""
    return _store.release_versions(registry_path, training_run_id)
