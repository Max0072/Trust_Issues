"""Версии схем артефактов и проверка совместимости.

Версия схемы — строка ``MAJOR.MINOR``. В рамках MAJOR поля только добавляются.
Читатель принимает артефакт, если MAJOR совпадает и MINOR артефакта не больше
MINOR читателя. Иначе — :class:`ContractMismatch`, а не тихий расчёт.
"""

from __future__ import annotations

from typing import Any


class ContractMismatch(Exception):
    """Артефакт несовместим с читателем: версия схемы, feature_set_version или версии моделей."""


# 1.1: payees/payments.supplier_id_hash, supplier_name_hash, transactions.supplier_name_hash (необязательные);
#      payments.device_id/session_id и payees.bank_bic стали необязательными
# 1.2: DatasetManifest.purpose (TRAINING | SERVING; нет поля — TRAINING)
# 1.3: допустимо пусто: transactions.counterparty_iban(_hash)/counterparty_name/payment_type, accounts.iban(_hash);
#      AccountType.CARD (выписки без реквизитов контрагента и карточные счета без IBAN, песочница BoC)
# 1.4: допустимо пусто: transactions.balance_after (остаток не выводится корректно, песочница BoC)
# 1.5: DatasetManifest.content_sha256 (повторный commit того же содержимого — та же версия)
DATASET_SCHEMA_VERSION = "1.5"
FEATURE_TABLE_SCHEMA_VERSION = "1.0"
# 1.1: ControlCaseResult.threshold; 2.0: оценка — сырая вероятность CatBoost (в пакете нет отдельного
#      файла пост-обработки и поля её метода в manifest), report.reliability_curve/reliability_error;
# 2.1: ControlCaseResult.decision_config_version
MODEL_PACKAGE_SCHEMA_VERSION = "2.1"
DECISION_CONFIG_SCHEMA_VERSION = "1.2"  # 1.1: ThresholdFitReport.warnings, ThresholdFitSegment.unreachable_budgets
# 1.2: DecisionConfig.threshold_fit (ThresholdFitPolicy), ThresholdFitSegment.payments/threshold_source/fitted_on/levels/budget,
#      Budgets.expected_unreported_fraud_share/_source
# 1.1: Decision.degraded; 1.2: request без открытого IBAN (LoggedPaymentRequest); 1.3: Decision.applied_action;
# 1.5: Decision.degraded удалён; 1.4: request.supplier_tin/vat/reg_no (в журнале — None) и supplier_id_hash/supplier_name_hash
# 1.6: ReasonCode.UNUSUAL_COMBINATION (общая причина, когда конкретной нет)
DECISION_LOG_SCHEMA_VERSION = "1.6"
LABELS_SCHEMA_VERSION = "1.0"
# Служебные файлы (не артефакты границы, но тоже версионируются).
# 1.1: ControlCase.request — LoggedPaymentRequest (хеш IBAN); 1.2: реквизиты поставщика в запросе
CONTROL_CASES_SCHEMA_VERSION = "1.2"
REGISTRY_SCHEMA_VERSION = "1.1"  # 1.1: ModelEntry.forced_approval
TRAINING_RUN_SCHEMA_VERSION = "1.3"  # 1.1: TrainingRun.warnings, timings_s; 1.2: progress, failed_step; 1.3: owner, heartbeat_at
DATASET_COMMIT_SCHEMA_VERSION = "1.0"  # состояние фиксации загрузки (DatasetCommitState)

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
        raise ContractMismatch(f"{artifact}: invalid schema_version {version!r}") from exc


def check_schema_version(found: Any, supported: str, artifact: str) -> None:
    """Проверить, что ``found`` совместима с ``supported``. Бросает ContractMismatch."""
    if found is None:
        raise ContractMismatch(f"{artifact}: no schema_version")
    f_major, f_minor = _parse(str(found), artifact)
    s_major, s_minor = _parse(supported, artifact)
    if f_major != s_major:
        raise ContractMismatch(
            f"{artifact}: schema_version {found} is incompatible with {supported} (different MAJOR)"
        )
    if f_minor > s_minor:
        raise ContractMismatch(
            f"{artifact}: schema_version {found} is newer than supported {supported}"
        )


def check_feature_set_version(found: str, expected: str, where: str) -> None:
    """Пакет модели и таблица признаков должны называть одну и ту же feature_set_version."""
    if found != expected:
        raise ContractMismatch(
            f"{where}: feature_set_version {found!r} does not match expected {expected!r}"
        )
