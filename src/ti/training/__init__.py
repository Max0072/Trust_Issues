"""Training of the three models (order 3 → 1 → 2), automatic checks, report.

Input: feature tables (artifact 2). Output: model packages (artifact 3) in the given
folder: ``model.cbm`` (CatBoost), ``manifest.json`` (ModelPackageManifest), ``report.json``
(TrainingReport). A model's score is CatBoost's raw probability (Logloss → sigmoid, MultiClass →
softmax): decisions depend only on the order of scores (thresholds from budgets); there is no
separate probability post-processing step.
The call order and mule_score substitution are performed by the assembly layer:

1. train_mule(account table) and mule_oof_scores(account table) → scored account table;
2. features.attach_mule_scores(payment table, scored table) → payment table with mule;
3. train_fraud(payment table with mule);
4. train_scam_type(the same table).

Common rules: CatBoost; categorical features are the table manifest's ``categorical_features``,
null → ti.contracts.CAT_MISSING; missing numbers are NaN; example weight 1; classes are not
balanced; time-based split (as_of) into train/valid/test by params.split_fractions;
labels younger than labels_cutoff − maturation_days are excluded; model 3 is split by account
(group_overlap is a blocking check), its target 1 is mule snapshots no earlier than
label_event_time (earlier ones excluded); valid is for early stopping. A table with
point_in_time_violations > 0 → ContractMismatch ("feature from the future" — the run stops).

Checks in report.checks (blocking=True means it cannot be approved): log_loss_not_worse and
pr_auc_not_worse (against ``champion_package_dir``, if given), future_feature, group_overlap
(model 3); dominant_feature (blocking=False), leakage_without_feature for payee_mule_score,
sender_mule_score, bank_fraud_score (model 1; blocking=False). The "predicted vs. actual" curve
and ECE on test are written to report.reliability_curve / reliability_error for reference.

Training progress: the optional ``progress`` (ti.contracts.FitProgressCallback) receives CatBoost
iterations "N of M" (phases ``fit``, ``oof k/n``, ``without:<feature>``); the module itself writes
nothing.

Imports only ti.contracts.
"""

from __future__ import annotations

from pathlib import Path

from ti.contracts import FeatureTableManifest, FitProgressCallback, ModelName, ModelPackageManifest, TrainingParams
from ti.training._core import train_package as _train_package
from ti.training._data import TrainingDataError
from ti.training._oof import mule_oof as _mule_oof
from ti.training._score import evaluate_scores

__all__ = [
    "TrainingDataError", "evaluate_scores", "mule_oof_scores", "train_fraud", "train_mule", "train_scam_type",
]


def train_mule(
    account_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    """Model 3 (mule, BINARY): target MULE=1 (snapshots with as_of ≥ label_event_time), NOT_MULE=0
    from column ``label``; unlabelled rows and mule snapshots before activity starts are not used.
    Writes the package to ``package_dir``; ``version`` is "mule-NNNN" (issued by the registry)."""
    return _train_package(
        account_table_dir, package_dir, name=ModelName.MULE, version=version, training_run_id=training_run_id,
        params=params, champion_package_dir=champion_package_dir, progress=progress,
    )


def mule_oof_scores(
    account_table_dir: Path,
    out_root: Path,
    *,
    params: TrainingParams | None = None,
    progress: FitProgressCallback | None = None,
) -> FeatureTableManifest:
    """Time-based out-of-fold mule_score for every row of the account table.

    The period is split into ``params.oof_folds`` + 1 parts by as_of; part k is scored by
    model 3 trained only on parts < k (raw probability). The first part is NaN.
    Writes the account table with an extra column ``mule_score`` (extra_columns) to
    ``<out_root>/<ft_NNNN>/``; derived_from = the source table.
    """
    return _mule_oof(account_table_dir, out_root, params, progress)


def train_fraud(
    payment_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    """Model 1 (fraud, BINARY): FRAUD=1 (and PROBABLE_FRAUD with params.include_probable_fraud),
    HONEST=0, other labels are not used. The table must have mule_scores_from
    (after attach_mule_scores), otherwise ContractMismatch."""
    return _train_package(
        payment_table_dir, package_dir, name=ModelName.FRAUD, version=version, training_run_id=training_run_id,
        params=params, champion_package_dir=champion_package_dir, progress=progress,
    )


def train_scam_type(
    payment_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    """Model 2 (scam_type, MULTICLASS): only rows with label=FRAUD and a set scam_type;
    classes = all ScamType values (manifest classes in ScamType order). A class absent from
    train → CatBoost gives it probability 0 (it is never top_class), noted in the report; the
    expected CatBoost message about this is not printed to stderr."""
    return _train_package(
        payment_table_dir, package_dir, name=ModelName.SCAM_TYPE, version=version,
        training_run_id=training_run_id, params=params, champion_package_dir=champion_package_dir, progress=progress,
    )
