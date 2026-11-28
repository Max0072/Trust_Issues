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


class RegistryError(Exception):
    """Недопустимый переход статуса, неизвестная версия или блокирующие проверки не пройдены."""


def load_state(registry_path: Path) -> RegistryState:
    """Прочитать реестр; файла нет → пустой RegistryState. Проверяет schema_version."""
    raise NotImplementedError


def next_model_version(registry_path: Path, models_root: Path, name: ModelName) -> str:
    """Следующая версия ``<name>-<NNNN>``: больше любой в реестре и в ``models_root``."""
    raise NotImplementedError


def register(registry_path: Path, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry:
    """Зарегистрировать обученный пакет как CANDIDATE (читает manifest пакета).
    Повторная регистрация той же версии → RegistryError."""
    raise NotImplementedError


def attach_decision_config(
    registry_path: Path, version: str, decision_config_version: str, *, actor: str = "system"
) -> ModelEntry:
    """Привязать черновик порогов к версии модели (выпускается вместе с ней)."""
    raise NotImplementedError


def list_models(registry_path: Path, name: ModelName | None = None) -> list[ModelEntry]:
    """Все версии (или одной модели), новые первыми."""
    raise NotImplementedError


def get_entry(registry_path: Path, version: str) -> ModelEntry:
    """Запись по версии; нет → RegistryError."""
    raise NotImplementedError


def approve(registry_path: Path, version: str, report: TrainingReport, *, actor: str) -> ModelEntry:
    """CANDIDATE → CHALLENGER. Отказ (RegistryError), если report.blocking_failures не пуст
    или report.model_version != version."""
    raise NotImplementedError


def promote(registry_path: Path, version: str, *, actor: str) -> ModelEntry:
    """CHALLENGER → CHAMPION; прежний CHAMPION этой модели → RETIRED. Для fraud также
    active_decision_config = decision_config_version записи (нет привязки → RegistryError)."""
    raise NotImplementedError


def rollback(registry_path: Path, name: ModelName, *, actor: str) -> ModelEntry:
    """Текущий CHAMPION → RETIRED, последний RETIRED этой модели → CHAMPION (и его конфигурация
    для fraud). Возвращает новый CHAMPION; некуда откатываться → RegistryError."""
    raise NotImplementedError


def active_release(registry_path: Path) -> ActiveRelease:
    """CHAMPION каждой модели и активная конфигурация решений."""
    raise NotImplementedError


def release_versions(registry_path: Path, training_run_id: str) -> ModelVersions:
    """Версии трёх моделей одного запуска обучения; не хватает какой-то → RegistryError."""
    raise NotImplementedError
