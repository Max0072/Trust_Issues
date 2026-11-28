"""Версии схем артефактов и проверка совместимости.

Версия схемы — строка ``MAJOR.MINOR``. В рамках MAJOR поля только добавляются.
Читатель принимает артефакт, если MAJOR совпадает и MINOR артефакта не больше
MINOR читателя. Иначе — :class:`ContractMismatch`, а не тихий расчёт.
"""

from __future__ import annotations

from typing import Any


class ContractMismatch(Exception):
    """Артефакт несовместим с читателем: версия схемы, feature_set_version или версии моделей."""


DATASET_SCHEMA_VERSION = "1.0"
FEATURE_TABLE_SCHEMA_VERSION = "1.0"
MODEL_PACKAGE_SCHEMA_VERSION = "1.1"  # 1.1: ControlCaseResult.threshold
DECISION_CONFIG_SCHEMA_VERSION = "1.1"  # 1.1: ThresholdFitReport.warnings, ThresholdFitSegment.unreachable_budgets
DECISION_LOG_SCHEMA_VERSION = "1.3"  # 1.1: Decision.degraded; 1.2: request без открытого IBAN (LoggedPaymentRequest); 1.3: Decision.applied_action
LABELS_SCHEMA_VERSION = "1.0"
# Служебные файлы (не артефакты границы, но тоже версионируются).
CONTROL_CASES_SCHEMA_VERSION = "1.1"  # 1.1: ControlCase.request — LoggedPaymentRequest (хеш IBAN)
REGISTRY_SCHEMA_VERSION = "1.1"  # 1.1: ModelEntry.forced_approval
TRAINING_RUN_SCHEMA_VERSION = "1.1"  # 1.1: TrainingRun.warnings, timings_s

ARTIFACT_SCHEMA_VERSIONS: dict[str, str] = {
    "dataset": DATASET_SCHEMA_VERSION,
    "feature_table": FEATURE_TABLE_SCHEMA_VERSION,
    "model_package": MODEL_PACKAGE_SCHEMA_VERSION,
    "decision_config": DECISION_CONFIG_SCHEMA_VERSION,
    "decision_log": DECISION_LOG_SCHEMA_VERSION,
    "labels": LABELS_SCHEMA_VERSION,
}


def _parse(version: str, artifact: str) -> tuple[int, int]:
    try:
        major, minor = version.split(".")
        return int(major), int(minor)
    except (AttributeError, ValueError) as exc:
        raise ContractMismatch(f"{artifact}: некорректная schema_version {version!r}") from exc


def check_schema_version(found: Any, supported: str, artifact: str) -> None:
    """Проверить, что ``found`` совместима с ``supported``. Бросает ContractMismatch."""
    if found is None:
        raise ContractMismatch(f"{artifact}: нет schema_version")
    f_major, f_minor = _parse(str(found), artifact)
    s_major, s_minor = _parse(supported, artifact)
    if f_major != s_major:
        raise ContractMismatch(
            f"{artifact}: schema_version {found} несовместима с {supported} (другой MAJOR)"
        )
    if f_minor > s_minor:
        raise ContractMismatch(
            f"{artifact}: schema_version {found} новее поддерживаемой {supported}"
        )


def check_feature_set_version(found: str, expected: str, where: str) -> None:
    """Пакет модели и таблица признаков должны называть одну и ту же feature_set_version."""
    if found != expected:
        raise ContractMismatch(
            f"{where}: feature_set_version {found!r} не совпадает с ожидаемой {expected!r}"
        )
