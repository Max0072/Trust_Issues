"""Account scoring with model 3, the AccountAction ladder, alerts with repeat suppression."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from ti.contracts import (
    AS_OF_COLUMN,
    AccountAction,
    AccountLabel,
    AccountPolicy,
    ContractMismatch,
    FeatureTableManifest,
    FeatureVector,
    LabelRow,
    ModelRunner,
    MULE_SCORE_COLUMN,
    MuleAlert,
    MuleAlertStatus,
    SubjectType,
    categorical_feature_names,
    effective_labels,
    paths,
    read_feature_table,
    write_feature_table,
)

# Account table columns whose growth after the analyst's dismissal lifts the suppression
# ("until there is a new complaint or a shared device", models-and-features.md).
# reported_fraud_count is a service column (ACCOUNT_SIGNAL_COLUMNS), not a model feature;
# shared_device_clients is a feature.
_REOPEN_FEATURES = ("reported_fraud_count", "shared_device_clients")


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_accounts(account_table_dir: Path, model: ModelRunner, out_root: Path) -> FeatureTableManifest:
    manifest, df = read_feature_table(account_table_dir, expected_feature_set_version=model.feature_set_version)
    if manifest.subject != SubjectType.ACCOUNT:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: an account table is required")
    missing = [f for f in model.features if f not in df.columns]
    if missing:
        raise ContractMismatch(f"{model.version}: table {manifest.feature_table_id} lacks features {missing}")

    extra = [c for c in manifest.extra_columns if c != MULE_SCORE_COLUMN]
    data = df.drop(columns=[MULE_SCORE_COLUMN], errors="ignore")
    if len(data):
        pred = model.predict_frame(data[list(model.features)])
        score = pd.Series(pred["probability"].to_numpy(dtype="float64"), index=data.index)
    else:
        score = pd.Series([], dtype="float64")
    if "label" in data.columns:
        score = score.where(data["label"].astype("object") != AccountLabel.MULE.value, 1.0)
    data = data.copy()
    data[MULE_SCORE_COLUMN] = score.astype("float64").to_numpy()

    out_root = Path(out_root)
    table_id = paths.next_id(out_root, "ft_")
    new = manifest.model_copy(
        update={
            "feature_table_id": table_id,
            "created_at": datetime.now(timezone.utc),
            "extra_columns": [*extra, MULE_SCORE_COLUMN],
            "rows": len(data),
            "derived_from": manifest.feature_table_id,
            "mule_scores_from": model.version,
        }
    )
    write_feature_table(out_root / table_id, data[new.columns].reset_index(drop=True), new)
    return new


def _latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    as_of = pd.to_datetime(df[AS_OF_COLUMN], utc=True)
    return df.assign(_as_of=as_of).sort_values(["account_id", "_as_of"]).groupby("account_id").tail(1)


def _read_scored(scored_table_dir: Path) -> tuple[FeatureTableManifest, pd.DataFrame]:
    manifest, df = read_feature_table(scored_table_dir)
    if MULE_SCORE_COLUMN not in df.columns:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: no column {MULE_SCORE_COLUMN}")
    return manifest, df


def latest_scores(scored_table_dir: Path) -> dict[str, float]:
    _, df = _read_scored(scored_table_dir)
    last = _latest_rows(df)
    return {str(a): float(s) for a, s in zip(last["account_id"], last[MULE_SCORE_COLUMN]) if not pd.isna(s)}


def recommend_action(mule_score: float, policy: AccountPolicy) -> AccountAction | None:
    if mule_score is None or (isinstance(mule_score, float) and math.isnan(mule_score)):
        return None
    for t in sorted(policy.thresholds, key=lambda t: t.min, reverse=True):
        if mule_score >= t.min:
            return t.action
    return None


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------


_CATEGORICAL = set(categorical_feature_names(SubjectType.ACCOUNT))


def _vector(row: pd.Series, features: Sequence[str]) -> FeatureVector:
    """Table row → FeatureVector: category is str | None, the rest float (NaN = missing)."""
    out: FeatureVector = {}
    for f in features:
        v: Any = row.get(f)
        missing = v is None or (not isinstance(v, str) and bool(pd.isna(v)))
        if f in _CATEGORICAL:
            out[f] = None if missing else str(v)
        else:
            out[f] = float("nan") if missing else float(v)
    return out


def _alert_id(account_id: str, now: datetime) -> str:
    return "ma_" + hashlib.sha256(f"{account_id}|{now.isoformat()}".encode()).hexdigest()[:16]


def _value_at(history: pd.DataFrame, feature: str, at: datetime) -> float | None:
    """Feature value in the latest snapshot no later than ``at``."""
    if feature not in history.columns:
        return None
    before = history[history["_as_of"] <= at]
    if before.empty:
        return None
    v = before.iloc[-1][feature]
    return None if pd.isna(v) else float(v)


def _reopened(history: pd.DataFrame, latest: pd.Series, dismissed_at: datetime) -> bool:
    """A new complaint or a shared device appeared after the dismissal (the feature grew)."""
    for f in _REOPEN_FEATURES:
        if f not in latest.index or pd.isna(latest[f]):
            continue
        before = _value_at(history, f, dismissed_at)
        if before is None:
            before = 0.0
        if float(latest[f]) > before:
            return True
    return False


def last_dismissal(
    account_id: str, existing: Sequence[MuleAlert], labels: dict, now: datetime
) -> datetime | None:
    """When the account was last dismissed: a DISMISSED alert (by created_at) or a NOT_MULE label (known_at)."""
    times = [a.created_at for a in existing if a.account_id == account_id and a.status == MuleAlertStatus.DISMISSED]
    lab = labels.get((SubjectType.ACCOUNT, account_id))
    if lab is not None and lab.label == AccountLabel.NOT_MULE:
        times.append(lab.known_at)
    times = [t for t in times if t <= now]
    return max(times) if times else None


def build_alerts(
    scored_table_dir: Path,
    policy: AccountPolicy,
    *,
    model: ModelRunner,
    existing: Sequence[MuleAlert] = (),
    labels: Sequence[LabelRow] = (),
    now: datetime | None = None,
) -> list[MuleAlert]:
    now = _now(now)
    _, df = _read_scored(scored_table_dir)
    if df.empty:
        return []
    df = df.assign(_as_of=pd.to_datetime(df[AS_OF_COLUMN], utc=True)).sort_values(["account_id", "_as_of"])
    df = df[df["_as_of"] <= now]
    eff = effective_labels(labels, cutoff=now)
    open_accounts = {a.account_id for a in existing if a.status in (MuleAlertStatus.OPEN, MuleAlertStatus.CONFIRMED)}
    suppress = timedelta(days=policy.dismissed_suppress_days)

    candidates: list[tuple[float, str, AccountAction, pd.Series]] = []
    for account_id, hist in df.groupby("account_id", sort=False):
        account_id = str(account_id)
        latest = hist.iloc[-1]
        score = latest[MULE_SCORE_COLUMN]
        if pd.isna(score):
            continue
        action = recommend_action(float(score), policy)
        if action is None or not action.at_least(AccountAction.HOLD_INBOUND):
            continue  # MONITOR: observation without an alert
        if account_id in open_accounts:
            continue
        lab = eff.get((SubjectType.ACCOUNT, account_id))
        if lab is not None and lab.label == AccountLabel.MULE:
            continue  # already confirmed: the analyst has decided
        dismissed_at = last_dismissal(account_id, existing, eff, now)
        if dismissed_at is not None and now - dismissed_at < suppress and not _reopened(hist, latest, dismissed_at):
            continue  # after a dismissal: no higher than MONITOR
        candidates.append((float(score), account_id, action, latest))

    today = now.date()
    used_today = sum(1 for a in existing if a.created_at.astimezone(timezone.utc).date() == today)
    limit = max(int(math.floor(policy.alerts_per_day + 1e-9)) - used_today, 0)
    candidates.sort(key=lambda c: (-c[0], c[1]))

    alerts: list[MuleAlert] = []
    for score, account_id, action, latest in candidates[:limit]:
        prediction = model.predict(_vector(latest, model.features))
        alerts.append(
            MuleAlert(
                alert_id=_alert_id(account_id, now),
                account_id=account_id,
                created_at=now,
                mule_score=score,
                reasons=list(prediction.reasons),
                linked_victims=[],
                recommended_action=action,
                status=MuleAlertStatus.OPEN,
                model_version=model.version,
            )
        )
    return alerts


def read_alerts(path: Path) -> list[MuleAlert]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[MuleAlert] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(MuleAlert.model_validate(json.loads(line)))
    return out


def append_alerts(path: Path, alerts: Sequence[MuleAlert]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for a in alerts:
            fh.write(a.model_dump_json(by_alias=True) + "\n")
    return len(alerts)
