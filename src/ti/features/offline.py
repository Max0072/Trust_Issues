"""Офлайн-таблицы признаков (артефакт 2) по версии датасета."""

from __future__ import annotations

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
from ti.contracts import ACCOUNT_KEY_COLUMNS, PAYMENT_KEY_COLUMNS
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
from ti.features.frames import connect, load_entities, to_utc

FAR_FUTURE = datetime(9999, 1, 1, tzinfo=timezone.utc)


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
    """Посчитать таблицу признаков в памяти. Возвращает (данные, колонки меток, labels_cutoff, dataset_id)."""
    manifest = read_dataset_manifest(dataset_dir)
    tables, present = load_entities(Path(dataset_dir))
    flags = Flags.from_present(present)
    con = connect()
    try:
        register_all(con, tables)
        con.register("out_all", compute_out_all(con))
        cutoff = to_utc(manifest.period.to) if manifest.period.to is not None else None
        label_cutoff = cutoff or FAR_FUTURE

        if subject == SubjectType.PAYMENT:
            filt = f"requested_at <= {_ts_literal(as_of)}" if as_of is not None else ""
            df = compute_payment_frame(con, S.payment_query_from_payments_sql(filt), flags)
            df = df[payment_columns()]
            label_cols = list(PAYMENT_LABEL_COLUMNS) if with_labels else []
            if with_labels:
                lab = _payment_labels(con, label_cutoff)
                df = df.merge(lab, on="payment_id", how="left")
                df["label"] = _obj(df["label"])
                df["scam_type"] = _obj(df["scam_type"])
                df["label_known_at"] = _utc_series(df["label_known_at"])
        elif subject == SubjectType.ACCOUNT:
            if as_of is not None:
                qa = (
                    f"SELECT account_id, customer_id, {_ts_literal(as_of)} AS t FROM accounts "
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
            label_cols = list(ACCOUNT_LABEL_COLUMNS) if with_labels else []
            if with_labels:
                lab = _account_labels(con, label_cutoff)
                df = df.merge(lab, on="account_id", how="left")
                df["label"] = _obj(df["label"])
                df["label_derived"] = df["label_derived"].fillna(False).astype(bool)
                df["label_event_time"] = _utc_series(df["label_event_time"])
                df["label_known_at"] = _utc_series(df["label_known_at"])
        else:  # pragma: no cover
            raise ValueError(f"неизвестный subject {subject}")
    finally:
        con.close()
    df["as_of"] = _utc_series(df["as_of"])
    df = df.reset_index(drop=True)
    return df, label_cols, (cutoff if with_labels else None), manifest.dataset_id


def build_feature_table(
    dataset_dir: Path,
    subject: SubjectType,
    out_root: Path,
    *,
    as_of: datetime | None = None,
    with_labels: bool = True,
) -> FeatureTableManifest:
    subject = SubjectType(subject)
    df, label_cols, cutoff, dataset_id = compute_table(dataset_dir, subject, as_of=as_of, with_labels=with_labels)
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
        rows=len(df),
        as_of_from=df["as_of"].min().to_pydatetime() if len(df) else None,
        as_of_to=df["as_of"].max().to_pydatetime() if len(df) else None,
        labels_cutoff=cutoff,
        point_in_time_violations=0,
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
        raise ContractMismatch(f"{pm.feature_table_id}: ожидалась таблица платежей, получено {pm.subject}")
    if sm.subject != SubjectType.ACCOUNT or MULE_SCORE_COLUMN not in sdf.columns:
        raise ContractMismatch(f"{sm.feature_table_id}: ожидалась оценённая таблица счетов с колонкой {MULE_SCORE_COLUMN}")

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


__all__ = ["build_feature_table", "attach_mule_scores", "compute_table"]
