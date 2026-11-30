"""Training sample preparation: targets per the "Labelling" section, CatBoost input, time split."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from ti.contracts import (
    AS_OF_COLUMN,
    CAT_MISSING,
    AccountLabel,
    ContractMismatch,
    FeatureTableManifest,
    ModelName,
    PaymentLabel,
    ScamType,
    SubjectType,
    TrainingParams,
)

SPLITS = ("train", "valid", "test")


class TrainingDataError(ValueError):
    """Not enough data to train (no labels, a single class in train, etc.)."""


SUBJECT_BY_MODEL: dict[ModelName, SubjectType] = {
    ModelName.MULE: SubjectType.ACCOUNT,
    ModelName.FRAUD: SubjectType.PAYMENT,
    ModelName.SCAM_TYPE: SubjectType.PAYMENT,
}

SCAM_CLASSES: list[str] = [s.value for s in ScamType]


def check_table(manifest: FeatureTableManifest, name: ModelName) -> None:
    """Common table checks before training. Violations → ContractMismatch."""
    subject = SUBJECT_BY_MODEL[name]
    if manifest.subject != subject:
        raise ContractMismatch(
            f"feature_table {manifest.feature_table_id}: subject {manifest.subject}, model {name} requires {subject}"
        )
    if manifest.point_in_time_violations > 0:
        raise ContractMismatch(
            f"feature_table {manifest.feature_table_id}: point_in_time_violations="
            f"{manifest.point_in_time_violations} (feature from the future) — training stopped"
        )
    if "label" not in manifest.label_columns:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: no label column — table without labels")
    if name == ModelName.SCAM_TYPE and "scam_type" not in manifest.label_columns:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: no scam_type column")
    if name == ModelName.FRAUD and manifest.mule_scores_from is None:
        raise ContractMismatch(
            f"feature_table {manifest.feature_table_id}: no mule_scores_from — "
            "model 1 trains only on a table after attach_mule_scores"
        )


def _str_col(s: pd.Series) -> pd.Series:
    o = s.astype(object)
    return o.where(o.notna(), None)


def select_rows(
    df: pd.DataFrame, manifest: FeatureTableManifest, name: ModelName, params: TrainingParams
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Rows that go into training, and the target.

    Model 3: MULE=1 (snapshots with as_of ≥ label_event_time; earlier mule snapshots excluded),
    NOT_MULE=0. Model 1: FRAUD=1 (PROBABLE_FRAUD=1 with include_probable_fraud),
    HONEST=0. Model 2: FRAUD with a set scam_type, target = scam_type (string).
    For payments, rows with as_of > labels_cutoff − maturation_days are excluded (label not mature).
    Returns (rows, target, notes for the report).
    """
    notes: list[str] = []
    label = _str_col(df["label"])
    keep = label.notna()

    if manifest.labels_cutoff is not None and "label_known_at" in df.columns:
        known = pd.to_datetime(df["label_known_at"], utc=True)
        late = keep & known.notna() & (known > pd.Timestamp(manifest.labels_cutoff))
        if late.any():
            notes.append(f"excluded {int(late.sum())} labels with label_known_at after labels_cutoff")
            keep &= ~late

    if name == ModelName.MULE:
        keep &= label.isin([AccountLabel.MULE.value, AccountLabel.NOT_MULE.value])
        keep, mule_notes = _mule_time_target(df, label, keep)
        notes += mule_notes
        target = (label[keep] == AccountLabel.MULE.value).astype(int)
    else:
        if manifest.labels_cutoff is None:
            raise TrainingDataError(f"feature_table {manifest.feature_table_id}: labels_cutoff not set")
        mature_until = pd.Timestamp(manifest.labels_cutoff) - timedelta(days=params.maturation_days)
        as_of = pd.to_datetime(df[AS_OF_COLUMN], utc=True)
        young = keep & (as_of > mature_until)
        if young.any():
            notes.append(
                f"excluded {int(young.sum())} rows younger than the maturity window ({params.maturation_days} days)"
            )
        keep &= ~young
        if name == ModelName.FRAUD:
            positive = [PaymentLabel.FRAUD.value]
            if params.include_probable_fraud:
                positive.append(PaymentLabel.PROBABLE_FRAUD.value)
            keep &= label.isin([*positive, PaymentLabel.HONEST.value])
            target = label[keep].isin(positive).astype(int)
        else:
            scam = _str_col(df["scam_type"])
            keep &= (label == PaymentLabel.FRAUD.value) & scam.isin(SCAM_CLASSES)
            target = scam[keep].astype(str)

    rows = df.loc[keep]
    return rows, target.loc[rows.index], notes


def _mule_time_target(df: pd.DataFrame, label: pd.Series, keep: pd.Series) -> tuple[pd.Series, list[str]]:
    """Time-aware model 3 target: a mule account snapshot with as_of ≥ label_event_time → 1; earlier
    snapshots of that account are excluded (before activity starts the account is not yet a mule,
    but not "clean" either). label_event_time empty → all mule snapshots = 1 (as before), the
    number of such accounts goes to the notes."""
    notes: list[str] = []
    is_mule = keep & (label == AccountLabel.MULE.value)
    if not is_mule.any():
        return keep, notes
    accounts = df[GROUP_COLUMN].astype(str) if GROUP_COLUMN in df.columns else pd.Series(df.index.astype(str), index=df.index)
    if "label_event_time" in df.columns:
        event = pd.to_datetime(df["label_event_time"], utc=True)
        as_of = pd.to_datetime(df[AS_OF_COLUMN], utc=True)
        early = is_mule & event.notna() & (as_of < event)
        if early.any():
            lost = set(accounts[early]) - set(accounts[is_mule & ~early])
            notes.append(
                f"model 3: excluded {int(early.sum())} snapshots of {accounts[early].nunique()} mule accounts "
                f"before label_event_time (start of activity)"
                + (f"; {len(lost)} accounts have no snapshots left" if lost else "")
            )
            keep = keep & ~early
        no_event = is_mule & event.isna()
    else:
        no_event = is_mule
    if no_event.any():
        notes.append(
            f"model 3: {accounts[no_event].nunique()} mule accounts have no label_event_time — "
            "target 1 on all their snapshots"
        )
    return keep, notes


def holdout_weights(rows: pd.DataFrame, params: TrainingParams) -> tuple[np.ndarray | None, list[str]]:
    """Sample weights of model 1 from the holdout mark (payments.holdout, written by export-serving).

    A holdout payment was let through regardless of the score, so its label is not shaped by the service's
    own decisions: it gets weight min(1 / holdout_share, holdout_weight_cap); every other row 1. None —
    no ``holdout`` column, no holdout row or weighting off (cap 0): training is unchanged.
    """
    if params.holdout_weight_cap <= 0 or "holdout" not in rows.columns:
        return None, []
    hold = rows["holdout"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    if not hold.any():
        return None, []
    share = pd.to_numeric(rows.get("holdout_share", pd.Series(np.nan, index=rows.index)), errors="coerce")
    share = share.to_numpy(dtype=float)
    ok = hold & np.isfinite(share) & (share > 0)
    w = np.ones(len(rows), dtype=float)
    w[ok] = np.minimum(1.0 / share[ok], params.holdout_weight_cap)
    notes = [f"holdout rows weighted: {int(ok.sum())} rows, weight {w[ok].min():.1f}–{w[ok].max():.1f} "
             f"(1 / holdout_share, cap {params.holdout_weight_cap:g}); metrics are unweighted"]
    if (hold & ~ok).any():
        notes.append(f"{int((hold & ~ok).sum())} holdout rows without holdout_share keep weight 1")
    return w, notes


def group_overlap(rows: pd.DataFrame, parts: dict[str, np.ndarray], group_col: str) -> int:
    """Number of groups (``group_col`` values) whose rows landed in more than one split part."""
    if group_col not in rows.columns:
        return 0
    col = rows[group_col]
    seen: dict[str, int] = {}
    for idx in parts.values():
        for g in set(col.iloc[idx].dropna().astype(str)):
            seen[g] = seen.get(g, 0) + 1
    return sum(1 for v in seen.values() if v > 1)


def model_input(
    df: pd.DataFrame, features: list[str], categorical: list[str], missing: str = CAT_MISSING
) -> pd.DataFrame:
    """CatBoost input: categoricals are strings (null → CAT_MISSING), the rest float64 (missing NaN).

    Missing column → NaN / CAT_MISSING.
    """
    cats = set(categorical)
    cols: dict[str, pd.Series] = {}
    for f in features:
        if f in df.columns:
            s = df[f]
            if f in cats:
                o = s.astype(object)
                cols[f] = o.where(o.notna(), missing).astype(str)
            else:
                cols[f] = pd.to_numeric(s, errors="coerce").astype("float64")
        else:
            cols[f] = pd.Series(missing if f in cats else np.nan, index=df.index, dtype=object if f in cats else "float64")
    return pd.DataFrame(cols, index=df.index, columns=features)


@dataclass
class TimeSplit:
    parts: dict[str, np.ndarray]
    """Split name → positional indices in the time-sorted sample."""
    notes: list[str] = field(default_factory=list)


def _cut_positions(times: np.ndarray, fractions: list[float], snap: bool) -> list[int]:
    n = len(times)
    total = sum(fractions)
    cum = np.cumsum(fractions)[:-1] / total if total > 0 else np.zeros(len(fractions) - 1)
    targets = [int(round(c * n)) for c in cum]
    if not snap:
        return targets
    # Boundaries only where the moment changes: rows with the same as_of never land in different splits.
    boundaries = np.concatenate([[0], np.flatnonzero(times[1:] != times[:-1]) + 1, [n]])
    return [int(boundaries[np.argmin(np.abs(boundaries - t))]) for t in targets]


def time_order(df: pd.DataFrame, key_columns: list[str]) -> pd.DataFrame:
    """Sort by as_of (stable), then by keys — a deterministic order."""
    keys = [AS_OF_COLUMN, *[k for k in key_columns if k != AS_OF_COLUMN and k in df.columns]]
    return df.sort_values(keys, kind="mergesort", na_position="last")


def split_by_time(times: pd.Series, fractions: list[float], names: list[str] | None = None) -> TimeSplit:
    """Split the time-sorted sample into parts by the ``fractions`` shares.

    First, boundaries are placed only between distinct as_of moments; if some part with a non-zero
    share turns out empty that way (few distinct moments), they are placed by row position.
    """
    names = names or list(SPLITS[: len(fractions)])
    t = pd.to_datetime(times, utc=True).to_numpy()
    n = len(t)
    notes: list[str] = []

    def build(cuts: list[int]) -> dict[str, np.ndarray]:
        edges = [0, *cuts, n]
        return {nm: np.arange(edges[i], edges[i + 1]) for i, nm in enumerate(names)}

    parts = build(_cut_positions(t, fractions, snap=True))
    wanted = [nm for nm, fr in zip(names, fractions) if fr > 0]
    if n >= len(wanted) and any(len(parts[nm]) == 0 for nm in wanted):
        cuts = _cut_positions(t, fractions, snap=False)
        # every part with a non-zero share gets at least one row
        edges = [0, *cuts, n]
        for i in range(1, len(edges) - 1):
            lo = edges[i - 1] + (1 if fractions[i - 1] > 0 else 0)
            edges[i] = max(edges[i], lo)
        for i in range(len(edges) - 2, 0, -1):
            hi = edges[i + 1] - (1 if fractions[i] > 0 else 0)
            edges[i] = min(edges[i], hi)
        parts = build(edges[1:-1])
        notes.append("too few distinct as_of moments: split boundaries drawn by row position")
    return TimeSplit(parts=parts, notes=notes)


GROUP_COLUMN = "account_id"
"""Model 3 split group: all snapshots of one account go to one part (one label per account)."""


def group_time_split(
    rows: pd.DataFrame,
    fractions: list[float],
    names: list[str] | None = None,
    *,
    target: pd.Series | None = None,
    group_col: str = GROUP_COLUMN,
) -> TimeSplit:
    """Time-aware group (account) split: accounts are ordered by the moment their label became
    known (``label_known_at``, or the last as_of if absent), then by id; part boundaries fall
    between accounts, closest to the ``fractions`` shares by row count. Late labels go to
    valid/test, so test consists of accounts train has not seen.

    ``rows`` are sorted by time; parts are positions in ``rows`` (time order is preserved).
    With ``target``: if train has a single class, the train boundary moves over the next accounts
    up to the first account of another class (the rest is split among the other parts in the same
    proportion).
    """
    names = names or list(SPLITS[: len(fractions)])
    n = len(rows)
    notes: list[str] = []
    groups = rows[group_col].astype(str).to_numpy()
    as_of = pd.to_datetime(rows[AS_OF_COLUMN], utc=True)
    if "label_known_at" in rows.columns:
        known = pd.to_datetime(rows["label_known_at"], utc=True).fillna(as_of)
    else:
        known = as_of
    info = (
        pd.DataFrame({"g": groups, "k": known.to_numpy(), "n": 1})
        .groupby("g", sort=False)
        .agg(k=("k", "max"), n=("n", "sum"))
        .reset_index()
        .sort_values(["k", "g"], kind="mergesort")
        .reset_index(drop=True)
    )
    n_groups = len(info)
    cum = np.concatenate([[0], np.cumsum(info["n"].to_numpy())])
    total = sum(fractions)
    fr_cum = np.cumsum(fractions)[:-1] / total if total > 0 else np.zeros(len(fractions) - 1)
    cuts = [int(np.argmin(np.abs(cum - c * n))) for c in fr_cum]  # in accounts
    # every part with a non-zero share gets at least one account (if there are enough)
    if n_groups >= sum(1 for f in fractions if f > 0):
        edges = [0, *cuts, n_groups]
        for i in range(1, len(edges) - 1):
            edges[i] = max(edges[i], edges[i - 1] + (1 if fractions[i - 1] > 0 else 0))
        for i in range(len(edges) - 2, 0, -1):
            edges[i] = min(edges[i], edges[i + 1] - (1 if fractions[i] > 0 else 0))
        cuts = edges[1:-1]
    if target is not None and cuts:
        y_by_group = pd.Series(target.to_numpy(), index=groups).astype(str).groupby(level=0).first()
        ys = y_by_group.reindex(info["g"]).to_numpy()
        if len(set(ys[: cuts[0]])) < 2 and len(set(ys)) >= 2:
            first_other = int(np.flatnonzero(ys != ys[0])[0])
            new_train = first_other + 1
            rest_fr = fractions[1:]
            rest = n_groups - new_train
            rest_total = sum(rest_fr)
            inner = np.cumsum(rest_fr)[:-1] / rest_total if rest_total > 0 else np.zeros(len(rest_fr) - 1)
            notes.append(f"train had a single class by proportions: train boundary moved from {cuts[0]} to {new_train} accounts")
            cuts = [new_train, *[new_train + int(round(c * rest)) for c in inner]]
    order = {g: i for i, g in enumerate(info["g"])}
    rank = np.array([order[g] for g in groups], dtype=int)
    edges = [0, *cuts, n_groups]
    parts = {
        nm: np.flatnonzero((rank >= edges[i]) & (rank < edges[i + 1])) for i, nm in enumerate(names)
    }
    notes.append(f"split by account ({group_col}) on label time: {n_groups} accounts")
    return TimeSplit(parts=parts, notes=notes)
