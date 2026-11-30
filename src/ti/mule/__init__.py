"""Scoring of BoC accounts with model 3 and alerts for the analyst.

Input: the account feature table (artifact 2) and a loaded model 3 (ti.contracts.ModelRunner;
the assembly layer passes the result of models.load_model). Output: the scored account table
(artifact 2 with a mule_score column) and MuleAlert in ``data/mule/alerts.jsonl``.
Does not restrict accounts itself: only a recommendation (the analyst decides).

Imports only ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

from ti.contracts import (
    AccountAction,
    AccountPolicy,
    FeatureTableManifest,
    LabelRow,
    ModelRunner,
    MuleAlert,
)
from ti.mule import _impl
from ti.mule._impl import last_dismissal


def score_accounts(account_table_dir: Path, model: ModelRunner, out_root: Path) -> FeatureTableManifest:
    """Add ``mule_score`` (model.predict_frame → probability) to the account table and write the
    new table to ``<out_root>/<ft_NNNN>/`` (extra_columns=["mule_score"],
    derived_from, mule_scores_from=model.version). Accounts with an effective MULE label get 1.0.
    The table's and the model's feature_set_version must match (ContractMismatch)."""
    return _impl.score_accounts(account_table_dir, model, out_root)


def latest_scores(scored_table_dir: Path) -> dict[str, float]:
    """account_id → mule_score of the latest snapshot (for OnlineStore.load_mule_scores)."""
    return _impl.latest_scores(scored_table_dir)


def recommend_action(mule_score: float, policy: AccountPolicy) -> AccountAction | None:
    """The first AccountPolicy.thresholds step with mule_score >= min; below all → None."""
    return _impl.recommend_action(mule_score, policy)


def build_alerts(
    scored_table_dir: Path,
    policy: AccountPolicy,
    *,
    model: ModelRunner,
    existing: Sequence[MuleAlert] = (),
    labels: Sequence[LabelRow] = (),
    now: datetime | None = None,
) -> list[MuleAlert]:
    """New alerts from the latest snapshot of each account.

    An alert is created at recommend_action >= HOLD_INBOUND (MONITOR: no alert), at most
    policy.alerts_per_day (by descending mule_score), without duplicating an account's open alerts.
    A dismissed alert (DISMISSED or a NOT_MULE label) suppresses repeats for
    policy.dismissed_suppress_days unless there is a new complaint. reasons: model.predict on the
    row; linked_victims: payments labelled FRAUD to this account (from labels).
    """
    return _impl.build_alerts(scored_table_dir, policy, model=model, existing=existing, labels=labels, now=now)


def read_alerts(path: Path) -> list[MuleAlert]:
    """Read alerts.jsonl (no file → [])."""
    return _impl.read_alerts(path)


def append_alerts(path: Path, alerts: Sequence[MuleAlert]) -> int:
    """Append alerts to alerts.jsonl. Returns the number written."""
    return _impl.append_alerts(path, alerts)
