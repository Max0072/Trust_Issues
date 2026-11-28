"""Реестр моделей: версии, статусы CANDIDATE → CHALLENGER → CHAMPION → RETIRED, откат.

Владеет ``data/registry/registry.json`` (ti.contracts.RegistryState). Пакеты моделей
не меняет и не копирует: хранит путь к пакету относительно корня данных.
Каждое действие пишется в RegistryState.history с actor.

Выпуск — три модели одного запуска обучения (training_run_id) и конфигурация решений,
привязанная к его модели fraud. promote и rollback меняют выпуск целиком, одной
транзакцией: все три CHAMPION и active_decision_config меняются вместе. Транзакции
защищены от потоков и от других процессов (fcntl.flock на ``registry.json.lock``).

Где лежит реестр, решает слой сборки: каждая функция принимает ``registry_path`` — путь к
``registry.json`` (файл, как раньше) или хранилище ``ti.contracts.RegistryStore``
(``ti.storage``: файлы или Postgres); транзакции — ``RegistryStore.transaction``.

Импортирует только ti.contracts.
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
    """Прочитать реестр; файла нет → пустой RegistryState. Проверяет schema_version."""
    return _store.load_state(registry_path)


def next_model_version(registry_path: Registry, models_root: Path, name: ModelName) -> str:
    """Следующая версия ``<name>-<NNNN>``: больше любой в реестре и в ``models_root``."""
    return _store.next_model_version(registry_path, models_root, name)


def register(registry_path: Registry, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry:
    """Зарегистрировать обученный пакет как CANDIDATE (читает manifest пакета).
    Повторная регистрация той же версии → RegistryError."""
    return _store.register(registry_path, package_dir, data_root=data_root, actor=actor)


def attach_decision_config(
    registry_path: Registry, version: str, decision_config_version: str, *, actor: str = "system"
) -> ModelEntry:
    """Привязать черновик порогов к версии модели (выпускается вместе с ней)."""
    return _store.attach_decision_config(registry_path, version, decision_config_version, actor=actor)


def list_models(registry_path: Registry, name: ModelName | None = None) -> list[ModelEntry]:
    """Все версии (или одной модели), новые первыми."""
    return _store.list_models(registry_path, name)


def get_entry(registry_path: Registry, version: str) -> ModelEntry:
    """Запись по версии; нет → RegistryError."""
    return _store.get_entry(registry_path, version)


def approve(
    registry_path: Registry, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = ""
) -> ModelEntry:
    """CANDIDATE → CHALLENGER. Отказ (RegistryError), если report.model_version != version или
    report.blocking_failures не пуст. ``force=True`` одобряет вопреки блокирующим провалам:
    их список пишется в ModelEntry.forced_approval, а в history — событие approve с detail
    ``FORCED: ...`` (и ``reason``)."""
    return _store.approve(registry_path, version, report, actor=actor, force=force, reason=reason)


def set_active_decision_config(registry_path: Registry, decision_config_version: str, *, actor: str,
                               detail: str = "") -> RegistryState:
    """Активная конфигурация решений = ``decision_config_version`` (модели не меняются);
    событие set_config в history (detail ``from <прежняя>[; detail]``). Нет CHAMPION модели fraud → RegistryError."""
    return _store.set_active_decision_config(registry_path, decision_config_version, actor=actor, detail=detail)


def promote(
    registry_path: Registry, version: str, *, actor: str, check: Callable[[ActiveRelease], None] | None = None
) -> ModelEntry:
    """Выпуск ``version`` (три модели её запуска обучения) CHALLENGER → CHAMPION целиком;
    прежние CHAMPION → RETIRED; active_decision_config = конфигурация модели fraud выпуска.
    Не все модели выпуска одобрены, нет конфигурации у fraud, нет training_run_id → RegistryError.
    Выпуск уже действует → без изменений. ``check(новый выпуск)`` вызывается до записи:
    исключение из него отменяет операцию (реестр не меняется)."""
    return _store.promote(registry_path, version, actor=actor, check=check)


def rollback(
    registry_path: Registry, name: ModelName, *, actor: str, check: Callable[[ActiveRelease], None] | None = None
) -> ModelEntry:
    """Откат выпуска целиком: текущие CHAMPION → RETIRED, последний снятый выпуск (три модели
    одного запуска, не снятые откатом) → CHAMPION вместе с конфигурацией его fraud.
    Возвращает новый CHAMPION модели ``name``; некуда откатываться → RegistryError.
    ``check`` — как в :func:`promote`."""
    return _store.rollback(registry_path, name, actor=actor, check=check)


def active_release(registry_path: Registry) -> ActiveRelease:
    """CHAMPION каждой модели и активная конфигурация решений."""
    return _store.active_release(registry_path)


def release_versions(registry_path: Registry, training_run_id: str) -> ModelVersions:
    """Версии трёх моделей одного запуска обучения; не хватает какой-то → RegistryError."""
    return _store.release_versions(registry_path, training_run_id)
