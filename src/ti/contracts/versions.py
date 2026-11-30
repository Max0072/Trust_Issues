"""Artifact schema versions and compatibility checks.

A schema version is a ``MAJOR.MINOR`` string. Within a MAJOR, fields are only added.
A reader accepts an artifact if the MAJOR matches and the artifact's MINOR is not greater
than the reader's MINOR. Otherwise it raises :class:`ContractMismatch` rather than computing silently.
"""

from __future__ import annotations

from typing import Any


class ContractMismatch(Exception):
    """The artifact is incompatible with the reader: schema version, feature_set_version or model versions."""


# 1.1: payees/payments.supplier_id_hash, supplier_name_hash, transactions.supplier_name_hash (optional);
#      payments.device_id/session_id and payees.bank_bic became optional
# 1.2: DatasetManifest.purpose (TRAINING | SERVING; no field means TRAINING)
# 1.3: may be empty: transactions.counterparty_iban(_hash)/counterparty_name/payment_type, accounts.iban(_hash);
#      AccountType.CARD (statements without counterparty details and card accounts without IBAN, BoC sandbox)
# 1.4: may be empty: transactions.balance_after (the balance cannot be derived correctly, BoC sandbox)
# 1.5: DatasetManifest.content_sha256 (a repeated commit of the same content gives the same version)
DATASET_SCHEMA_VERSION = "1.5"
FEATURE_TABLE_SCHEMA_VERSION = "1.0"
# 1.1: ControlCaseResult.threshold; 2.0: the score is the raw CatBoost probability (the package has no separate
#      post-processing file and no field for its method in the manifest), report.reliability_curve/reliability_error;
# 2.1: ControlCaseResult.decision_config_version
MODEL_PACKAGE_SCHEMA_VERSION = "2.1"
DECISION_CONFIG_SCHEMA_VERSION = "1.2"  # 1.1: ThresholdFitReport.warnings, ThresholdFitSegment.unreachable_budgets
# 1.2: DecisionConfig.threshold_fit (ThresholdFitPolicy), ThresholdFitSegment.payments/threshold_source/fitted_on/levels/budget,
#      Budgets.expected_unreported_fraud_share/_source
# 1.1: Decision.degraded; 1.2: request without a plain IBAN (LoggedPaymentRequest); 1.3: Decision.applied_action;
# 1.5: Decision.degraded removed; 1.4: request.supplier_tin/vat/reg_no (None in the log) and supplier_id_hash/supplier_name_hash
# 1.6: ReasonCode.UNUSUAL_COMBINATION (a general reason when there is no specific one)
DECISION_LOG_SCHEMA_VERSION = "1.6"
LABELS_SCHEMA_VERSION = "1.0"
# Service files (not boundary artifacts, but versioned too).
# 1.1: ControlCase.request is a LoggedPaymentRequest (IBAN hash); 1.2: supplier details in the request
CONTROL_CASES_SCHEMA_VERSION = "1.2"
REGISTRY_SCHEMA_VERSION = "1.1"  # 1.1: ModelEntry.forced_approval
TRAINING_RUN_SCHEMA_VERSION = "1.3"  # 1.1: TrainingRun.warnings, timings_s; 1.2: progress, failed_step; 1.3: owner, heartbeat_at
DATASET_COMMIT_SCHEMA_VERSION = "1.0"  # upload commit state (DatasetCommitState)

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
    """Check that ``found`` is compatible with ``supported``. Raises ContractMismatch."""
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
    """The model package and the feature table must name the same feature_set_version."""
    if found != expected:
        raise ContractMismatch(
            f"{where}: feature_set_version {found!r} does not match expected {expected!r}"
        )
