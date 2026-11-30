"""Offline feature tables (artifact 2) for a dataset version."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from ti.contracts import (
    ACCOUNT_LABEL_COLUMNS,
    FEATURE_SET_VERSION,
    MULE_SCORE_COLUMN,
    PAYMENT_LABEL_COLUMNS,
    ContractMismatch,
    FeatureTableManifest,
    SubjectType,
    categorical_feature_names,
    fact_columns,
    feature_names,
    paths,
    read_dataset_manifest,
    read_feature_table,
    write_feature_table,
)
from ti.contracts import ACCOUNT_KEY_COLUMNS, ACCOUNT_SIGNAL_COLUMNS, PAYMENT_KEY_COLUMNS, PAYMENT_WEIGHT_COLUMNS
from ti.features import sql as S
from ti.features.engine import (
    Flags,
    account_columns,
    compute_account_frame,
    compute_out_all,
    compute_payment_frame,
    payment_columns,
    register_all,
)
from ti.features.frames import connect, filter_known, load_entities, to_utc

FAR_FUTURE = datetime(9999, 1, 1, tzinfo=timezone.utc)

PIT_CHECK_MOMENTS = 16
"""How many as_of moments (spread evenly over the table) are recomputed on data filtered by
``filter_known(t)``, for the point_in_time_violations counter."""


def mule_grid_moment(t: datetime) -> datetime:
    """Moment of the account snapshot grid (midnight UTC), the latest one not after ``t``.

    Account snapshots for training (``as_of=None``) and for online scoring by model 3 are built
    on this grid: the assembly layer computes the account table at ``mule_grid_moment(as_of)``.
    """
    t = to_utc(t)
    return datetime(t.year, t.month, t.day, tzinfo=timezone.utc)


def _ts_literal(t: datetime) -> str:
    return f"TIMESTAMPTZ '{to_utc(t).isoformat()}'"


def _midnights(start: datetime | None, end: datetime | None) -> list[datetime]:
    if start is None or end is None:
        return []
    start, end = to_utc(start), to_utc(end)
    m = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    if m < start:
        m += timedelta(days=1)
    out = []
    while m <= end:
        out.append(m)
        m += timedelta(days=1)
    return out


def _payment_labels(con, cutoff: datetime) -> pd.DataFrame:
    df = con.execute(
        f"SELECT payment_id, r.l AS label, r.s AS scam_type, r.k AS label_known_at FROM ({S.payment_labels_sql()})",
        {"cutoff": cutoff},
    ).df()
    return df


def _account_labels(con, cutoff: datetime) -> pd.DataFrame:
    return con.execute(S.account_labels_sql(), {"cutoff": cutoff}).df()


def _with_holdout(df: pd.DataFrame, payments: pa.Table | None) -> pd.DataFrame:
    """payments.holdout / holdout_share (written by ``ti datasets export-serving``) → service columns of the
    payment table (PAYMENT_WEIGHT_COLUMNS, extra_columns). No column or no value set — the table is unchanged."""
    if payments is None or "holdout" not in payments.column_names:
        return df
    if payments.column("holdout").null_count == payments.num_rows:
        return df
    cols = ["payment_id", *[c for c in PAYMENT_WEIGHT_COLUMNS if c in payments.column_names]]
    h = payments.select(cols).to_pandas().drop_duplicates("payment_id", keep="last")
    out = df.merge(h, on="payment_id", how="left")
    out["holdout"] = out["holdout"].astype("boolean").fillna(False).astype(bool)
    out["holdout_share"] = pd.to_numeric(out.get("holdout_share"), errors="coerce").astype("float64")
    return out


def _obj(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), None)


def _utc_series(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, utc=True)
    return s.astype("datetime64[us, UTC]")


def compute_table(
    dataset_dir: Path,
    subject: SubjectType,
    *,
    as_of: datetime | None = None,
    with_labels: bool = True,
) -> tuple[pd.DataFrame, list[str], datetime | None, str]:
    """Compute the feature table in memory.

    Returns (data, label columns, labels_cutoff, dataset_id, point_in_time_violations)."""
    manifest = read_dataset_manifest(dataset_dir)
    tables, present = load_entities(Path(dataset_dir))
    flags = Flags.from_present(present)
    con = connect()
    try:
        register_all(con, tables)
        con.register("out_all", compute_out_all(con))
        cutoff = to_utc(manifest.period.to) if manifest.period.to is not None else None
        violations = 0
        label_cutoff = cutoff or FAR_FUTURE

        if subject == SubjectType.PAYMENT:
            filt = f"requested_at <= {_ts_literal(as_of)}" if as_of is not None else ""
            df = compute_payment_frame(con, S.payment_query_from_payments_sql(filt), flags)
            df = df[payment_columns()]
            violations = count_pit_violations(con, tables, flags, subject, df)
            label_cols = list(PAYMENT_LABEL_COLUMNS) if with_labels else []
            if with_labels:
                lab = _payment_labels(con, label_cutoff)
                df = df.merge(lab, on="payment_id", how="left")
                df["label"] = _obj(df["label"])
                df["scam_type"] = _obj(df["scam_type"])
                df["label_known_at"] = _utc_series(df["label_known_at"])
                df = _with_holdout(df, tables.get("payments"))
        elif subject == SubjectType.ACCOUNT:
            if as_of is not None:
                qa = (
                    f"SELECT DISTINCT account_id, customer_id, {_ts_literal(as_of)} AS t FROM accounts "
                    f"WHERE event_time <= {_ts_literal(as_of)}"
                )
            else:
                snaps = pa.table(
                    {"t": pa.array(_midnights(manifest.period.from_, manifest.period.to), pa.timestamp("us", tz="UTC"))}
                )
                con.register("snaps", snaps)
                qa = S.account_snapshots_sql()
            df = compute_account_frame(con, qa, flags)
            df = df[account_columns()]
            violations = count_pit_violations(con, tables, flags, subject, df)
            label_cols = list(ACCOUNT_LABEL_COLUMNS) if with_labels else []
            if with_labels:
                lab = _account_labels(con, label_cutoff)
                df = df.merge(lab, on="account_id", how="left")
                df["label"] = _obj(df["label"])
                df["label_derived"] = df["label_derived"].fillna(False).astype(bool)
                df["label_event_time"] = _utc_series(df["label_event_time"])
                df["label_known_at"] = _utc_series(df["label_known_at"])
        else:  # pragma: no cover
            raise ValueError(f"unknown subject {subject}")
    finally:
        con.close()
    df["as_of"] = _utc_series(df["as_of"])
    df = df.reset_index(drop=True)
    return df, label_cols, (cutoff if with_labels else None), manifest.dataset_id, violations


def _same(a: object, b: object) -> bool:
    a_na = a is None or (isinstance(a, float) and math.isnan(a)) or a is pd.NA or a is pd.NaT
    b_na = b is None or (isinstance(b, float) and math.isnan(b)) or b is pd.NA or b is pd.NaT
    if a_na or b_na:
        return a_na and b_na
    if isinstance(a, (int, float, np.floating, np.integer)) and isinstance(b, (int, float, np.floating, np.integer)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def _pit_moments(times: pd.Series) -> list[pd.Timestamp]:
    moments = sorted(pd.to_datetime(times, utc=True).dropna().unique())
    if len(moments) <= PIT_CHECK_MOMENTS:
        return [pd.Timestamp(m) for m in moments]
    idx = sorted({int(round(i)) for i in np.linspace(0, len(moments) - 1, PIT_CHECK_MOMENTS)})
    return [pd.Timestamp(moments[i]) for i in idx]


def count_pit_violations(
    con, tables: dict[str, pa.Table], flags: Flags, subject: SubjectType, df: pd.DataFrame
) -> int:
    """Rows whose features change when recomputed only from data with known_at <= as_of.

    For a sample of moments (:data:`PIT_CHECK_MOMENTS`), table rows with that as_of are recomputed
    on entities filtered by ``filter_known(as_of)`` (the online store is built the same way);
    a mismatch in at least one feature or fact = a violation. ``con`` is a connection with the full
    entities (the q / qa queries are taken from it).
    """
    key = "payment_id" if subject == SubjectType.PAYMENT else "account_id"
    cols = (
        [*fact_columns(), *feature_names(subject)] if subject == SubjectType.PAYMENT
        else [*feature_names(subject), *ACCOUNT_SIGNAL_COLUMNS]
    )
    violations = 0
    for m in _pit_moments(df["as_of"]):
        rows = df[pd.to_datetime(df["as_of"], utc=True) == m]
        t = m.to_pydatetime()
        if subject == SubjectType.PAYMENT:
            q = con.sql(
                f"SELECT * FROM ({S.payment_query_from_payments_sql()}) WHERE t = {_ts_literal(t)}"
            ).to_arrow_table()
        else:
            q = pa.table(
                {
                    "account_id": pa.array(rows["account_id"].tolist(), pa.string()),
                    "customer_id": pa.array(rows["customer_id"].tolist(), pa.string()),
                    "t": pa.array([t] * len(rows), pa.timestamp("us", tz="UTC")),
                }
            )
        c2 = connect()
        try:
            register_all(c2, {name: filter_known(tab, t, name) for name, tab in tables.items()})
            c2.register("out_all", compute_out_all(c2))
            if subject == SubjectType.PAYMENT:
                again = compute_payment_frame(c2, q, flags)
            else:
                again = compute_account_frame(c2, q, flags)
        finally:
            c2.close()
        again = again.drop_duplicates(key).set_index(key)
        violations += int(_differs(rows, again, key, cols).sum())
    return violations


def _same_float(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """:func:`_same` for two float64 columns: both NaN — equal; one NaN — not; otherwise
    ``math.isclose`` with rel_tol = abs_tol = 1e-9 (equal values — yes, infinity vs a value not
    equal to it — no)."""
    na_a, na_b = np.isnan(a), np.isnan(b)
    with np.errstate(invalid="ignore", over="ignore"):
        close = np.abs(a - b) <= np.maximum(1e-9 * np.maximum(np.abs(a), np.abs(b)), 1e-9)
        eq = a == b
    finite = np.isfinite(a) & np.isfinite(b)
    return (na_a & na_b) | (~na_a & ~na_b & (eq | (finite & close)))


def _differs(rows: pd.DataFrame, again: pd.DataFrame, key: str, cols: list[str]) -> np.ndarray:
    """Rows of ``rows`` that have no ``again`` row with the same key, or where at least one column
    of ``cols`` does not match by :func:`_same`. float64 columns are compared vectorized, the rest
    with the same ``_same`` per value (no row-by-row pandas iteration: it took almost all of the
    check's time)."""
    keys = rows[key].to_numpy()
    missing = ~pd.Index(keys).isin(again.index)
    other = again.reindex(keys)
    bad = missing.copy()
    for c in cols:
        a, b = rows[c], other[c]
        if a.dtype == np.float64 and b.dtype == np.float64:
            same = _same_float(a.to_numpy(), b.to_numpy())
        else:
            same = np.fromiter((_same(x, y) for x, y in zip(a.tolist(), b.tolist())), dtype=bool, count=len(a))
        bad |= ~same
    return bad


def build_feature_table(
    dataset_dir: Path,
    subject: SubjectType,
    out_root: Path,
    *,
    as_of: datetime | None = None,
    with_labels: bool = True,
) -> FeatureTableManifest:
    subject = SubjectType(subject)
    df, label_cols, cutoff, dataset_id, violations = compute_table(
        dataset_dir, subject, as_of=as_of, with_labels=with_labels
    )
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ft_id = paths.next_id(out_root, "ft_")
    is_payment = subject == SubjectType.PAYMENT
    manifest = FeatureTableManifest(
        feature_table_id=ft_id,
        subject=subject,
        feature_set_version=FEATURE_SET_VERSION,
        dataset_id=dataset_id,
        created_at=datetime.now(timezone.utc),
        key_columns=list(PAYMENT_KEY_COLUMNS if is_payment else ACCOUNT_KEY_COLUMNS),
        fact_columns=fact_columns() if is_payment else [],
        feature_columns=feature_names(subject),
        categorical_features=categorical_feature_names(subject),
        label_columns=label_cols,
        extra_columns=([c for c in PAYMENT_WEIGHT_COLUMNS if c in df.columns] if is_payment
                       else list(ACCOUNT_SIGNAL_COLUMNS)),
        rows=len(df),
        as_of_from=df["as_of"].min().to_pydatetime() if len(df) else None,
        as_of_to=df["as_of"].max().to_pydatetime() if len(df) else None,
        labels_cutoff=cutoff,
        point_in_time_violations=violations,
    )
    df = df[manifest.columns]
    write_feature_table(out_root / ft_id, df, manifest)
    return manifest


def attach_mule_scores(
    payment_table_dir: Path,
    scored_account_table_dir: Path,
    out_root: Path,
) -> FeatureTableManifest:
    pm, pdf = read_feature_table(payment_table_dir, FEATURE_SET_VERSION)
    sm, sdf = read_feature_table(scored_account_table_dir, FEATURE_SET_VERSION)
    if pm.subject != SubjectType.PAYMENT:
        raise ContractMismatch(f"{pm.feature_table_id}: expected a payment table, got {pm.subject}")
    if sm.subject != SubjectType.ACCOUNT or MULE_SCORE_COLUMN not in sdf.columns:
        raise ContractMismatch(f"{sm.feature_table_id}: expected a scored account table with column {MULE_SCORE_COLUMN}")

    con = connect()
    try:
        con.register("ptab", pdf[["payment_id", "payee_account_id", "debtor_account_id", "as_of"]])
        con.register("stab", sdf[["account_id", "as_of", MULE_SCORE_COLUMN]])
        scores = con.sql(S.attach_mule_sql()).df()
    finally:
        con.close()
    scores = scores.set_index("payment_id")
    out = pdf.copy()
    payee = out["payment_id"].map(scores["payee_mule_score"]).astype("float64")
    sender = out["payment_id"].map(scores["sender_mule_score"]).astype("float64")
    out["payee_mule_score"] = payee.to_numpy()
    out["sender_mule_score"] = sender.to_numpy()
    if "fact_payee_mule_score" in out.columns:
        out["fact_payee_mule_score"] = payee.to_numpy(dtype=np.float64)

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ft_id = paths.next_id(out_root, "ft_")
    manifest = pm.model_copy(
        update={
            "feature_table_id": ft_id,
            "created_at": datetime.now(timezone.utc),
            "derived_from": pm.feature_table_id,
            "mule_scores_from": sm.feature_table_id,
            "rows": len(out),
        }
    )
    write_feature_table(out_root / ft_id, out[manifest.columns], manifest)
    return manifest


__all__ = ["build_feature_table", "attach_mule_scores", "compute_table", "mule_grid_moment", "count_pit_violations"]
