"""Point-in-time features (DuckDB over the dataset version's Parquet) and online snapshots.

Owns: ``data/features/``. Feature definitions follow the registry ti.contracts.PAYMENT_FEATURES /
ACCOUNT_FEATURES (names, types, order); the meaning of each feature is in FeatureSpec.description
and docs/spec/models-and-features.md. The same code computes the offline table and the online
snapshot.

Rules:

* only rows with ``known_at <= as_of`` are used (for a payment, as_of = requested_at);
  violations are counted in FeatureTableManifest.point_in_time_violations (must be 0);
* a feature missing from the data → NaN (bool/number) or null (category), not 0 and not a stub;
* the current payment is not part of its own history (except *_24h "including the current one");
* payee_mule_score / sender_mule_score in build_feature_table are NaN: attach_mule_scores fills
  them in.

Imports only ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ti.contracts import (
    FeatureTableManifest,
    OnlineStore,
    SubjectType,
)
from ti.features import offline as _offline
from ti.features import online as _online
from ti.features.offline import mule_grid_moment
from ti.features.online import RECORD_IMMEDIATELY, InMemoryOnlineStore, empty_online_store


def build_feature_table(
    dataset_dir: Path,
    subject: SubjectType,
    out_root: Path,
    *,
    as_of: datetime | None = None,
    with_labels: bool = True,
) -> FeatureTableManifest:
    """Compute a feature table (artifact 2) and write it to ``<out_root>/<ft_NNNN>/``.

    PAYMENT: one row per payment from ``payments`` (as_of = requested_at). Columns:
    PAYMENT_KEY_COLUMNS, fact_columns() (PaymentFacts facts at payment time),
    feature_names(PAYMENT), PAYMENT_LABEL_COLUMNS (if with_labels).

    ACCOUNT: BoC accounts only. With ``as_of=None``: snapshots at 00:00 UTC of every day of the
    period for every account open by that moment (one grid for all accounts); with a given
    ``as_of``: one row per account at that moment (for online scoring by model 3 the assembly
    layer passes ``mule_grid_moment(t)``: online and offline scores use the same grid).
    point_in_time_violations is the number of rows from a sample of moments whose features change
    when recomputed only from rows with known_at <= as_of (offline.count_pit_violations).
    Columns: ACCOUNT_KEY_COLUMNS, feature_names(ACCOUNT), ACCOUNT_LABEL_COLUMNS (if with_labels),
    ACCOUNT_SIGNAL_COLUMNS (extra_columns: the complaint counter reported_fraud_count — not a
    model feature, only for mule.build_alerts).

    Labels: the row per subject in effect at labels_cutoff (= the dataset's period.to)
    (ti.contracts.effective_labels). For an account, the derived label MULE (label_derived=True)
    is a payment with FRAUD to it or FRAUD_OTHER from it; among direct and derived labels the row
    with the latest known_at is in effect (a direct MULE stays direct). label_known_at is the
    moment from which this label has been in effect continuously up to labels_cutoff.

    Writes via ti.contracts.write_feature_table; feature_set_version = FEATURE_SET_VERSION.
    """
    return _offline.build_feature_table(dataset_dir, subject, out_root, as_of=as_of, with_labels=with_labels)


def attach_mule_scores(
    payment_table_dir: Path,
    scored_account_table_dir: Path,
    out_root: Path,
) -> FeatureTableManifest:
    """Fill model 3's mule_score into the payment feature table; write a new table.

    ``scored_account_table_dir`` is an account table with a ``mule_score`` column
    (training.mule_oof_scores for training, mule.score_accounts for serving).
    payee_mule_score = maximum mule_score of account ``payee_account_id`` over snapshots
    with as_of in (payment.as_of - 24 h, payment.as_of]; sender_mule_score is the same for
    ``debtor_account_id``. No snapshot → NaN. Online, InMemoryOnlineStore applies the same rule
    to the score history (load_mule_scores(scores, as_of)). Result: the same schema, derived_from
    and mule_scores_from filled in, a new feature_table_id.
    """
    return _offline.attach_mule_scores(payment_table_dir, scored_account_table_dir, out_root)


def build_online_store(
    dataset_dir: Path,
    *,
    iban_hash_key: bytes,
    as_of: datetime | None = None,
) -> OnlineStore:
    """Build an online store from a dataset version at ``as_of`` (None: end of data).

    The request session is taken from PaymentRequest.session; the device from devices by
    (request.device_id, customer_id); no record → device features are NaN, snapshot.missing is
    non-empty.
    """
    return _online.build_online_store(dataset_dir, iban_hash_key=iban_hash_key, as_of=as_of)


__all__ = [
    "build_feature_table",
    "attach_mule_scores",
    "build_online_store",
    "empty_online_store",
    "mule_grid_moment",
    "InMemoryOnlineStore",
    "RECORD_IMMEDIATELY",
]
