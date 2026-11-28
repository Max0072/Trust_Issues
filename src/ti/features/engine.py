"""Исполнение SQL-определений: один и тот же код для офлайн-таблицы и онлайн-снимка."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa

from ti.contracts import (
    ACCOUNT_KEY_COLUMNS,
    ACCOUNT_SIGNAL_COLUMNS,
    PAYMENT_KEY_COLUMNS,
    FeatureKind,
    FeatureVector,
    PaymentFacts,
    SubjectType,
    fact_columns,
    feature_names,
    feature_spec,
)
from ti.features import sql as S
from ti.features.frames import FEATURE_ENTITIES

FLAG_COLUMNS = ("_has_customer", "_has_account", "_has_device", "_has_session")


@dataclass(frozen=True)
class Flags:
    """Есть ли в данных необязательные колонки, от которых зависят признаки."""

    has_remittance: bool = True
    has_trusted_contact: bool = True
    has_tx_remittance: bool = True

    @classmethod
    def from_present(cls, present: Mapping[str, set[str]]) -> "Flags":
        def has(entity: str, col: str) -> bool:
            cols = present.get(entity)
            # Пустая/отсутствующая сущность: колонку считаем присланной (нечего терять).
            return True if not cols else col in cols

        return cls(
            has_remittance=has("payments", "remittance_info"),
            has_trusted_contact=has("customers", "trusted_contact_id"),
            has_tx_remittance=has("transactions", "remittance_info"),
        )


def register_all(con: duckdb.DuckDBPyConnection, tables: Mapping[str, pa.Table]) -> None:
    for name in FEATURE_ENTITIES:
        con.register(name, tables[name])


def compute_out_all(con: duckdb.DuckDBPyConnection) -> pa.Table:
    """out_all по зарегистрированным сущностям."""
    return con.sql(S.out_all_sql()).to_arrow_table()


def compute_payment_frame(
    con: duckdb.DuckDBPyConnection, q: pa.Table | str, flags: Flags
) -> pd.DataFrame:
    """Признаки и факты платежей. ``q`` — таблица запросов или SQL, дающий её."""
    if isinstance(q, str):
        con.execute(f"CREATE OR REPLACE TEMP VIEW q AS {q}")
    else:
        con.register("q", q)
    df = con.execute(
        S.payment_features_sql(has_remittance=flags.has_remittance, has_trusted_contact=flags.has_trusted_contact)
    ).df()
    return normalize_payment_frame(df)


def compute_payment_records(con: duckdb.DuckDBPyConnection, q: pa.Table, flags: Flags) -> list[dict[str, Any]]:
    """То же, что compute_payment_frame, но строками Python (онлайн: без накладных расходов pandas)."""
    con.register("q", q)
    cur = con.execute(
        S.payment_features_sql(has_remittance=flags.has_remittance, has_trusted_contact=flags.has_trusted_contact)
    )
    names = [d[0] for d in cur.description]
    return [dict(zip(names, values)) for values in cur.fetchall()]


def compute_account_frame(con: duckdb.DuckDBPyConnection, qa: pa.Table | str, flags: Flags) -> pd.DataFrame:
    if isinstance(qa, str):
        con.execute(f"CREATE OR REPLACE TEMP VIEW qa AS {qa}")
    else:
        con.register("qa", qa)
    df = con.execute(S.account_features_sql(has_tx_remittance=flags.has_tx_remittance)).df()
    for c in ACCOUNT_SIGNAL_COLUMNS:  # служебные числовые колонки (не признаки модели)
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return normalize_feature_columns(df, SubjectType.ACCOUNT)


# ---------------------------------------------------------------------------
# Типы колонок
# ---------------------------------------------------------------------------


def _as_object_str(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), None)


def normalize_feature_columns(df: pd.DataFrame, subject: SubjectType) -> pd.DataFrame:
    for name in feature_names(subject):
        spec = feature_spec(subject, name)
        if spec.kind == FeatureKind.CATEGORY:
            df[name] = _as_object_str(df[name])
        else:
            df[name] = pd.to_numeric(df[name], errors="coerce").astype("float64")
    for key in (ACCOUNT_KEY_COLUMNS if subject == SubjectType.ACCOUNT else PAYMENT_KEY_COLUMNS):
        if key != "as_of" and key in df.columns:
            df[key] = _as_object_str(df[key])
    return df


_BOOL_FACTS = (
    "fact_is_own_account",
    "fact_payee_is_internal",
    "fact_payee_on_watchlist",
    "fact_payee_established",
    "fact_has_trusted_contact",
)


def normalize_payment_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_feature_columns(df, SubjectType.PAYMENT)
    for c in _BOOL_FACTS:
        df[c] = df[c].fillna(False).astype(bool)
    cd = df["fact_payee_country_differs"]
    df["fact_payee_country_differs"] = cd.astype(object).where(cd.notna(), None)
    df["fact_payee_mule_score"] = pd.to_numeric(df["fact_payee_mule_score"], errors="coerce").astype("float64")
    df["fact_amount_eur"] = df["fact_amount_eur"].astype("float64")
    for c in ("fact_customer_type", "fact_protection_mode", "fact_payee_institution_type", "fact_payee_account_id"):
        df[c] = _as_object_str(df[c])
    return df


def payment_columns() -> list[str]:
    return [*PAYMENT_KEY_COLUMNS, *fact_columns(), *feature_names(SubjectType.PAYMENT)]


def account_columns() -> list[str]:
    return [*ACCOUNT_KEY_COLUMNS, *feature_names(SubjectType.ACCOUNT), *ACCOUNT_SIGNAL_COLUMNS]


# ---------------------------------------------------------------------------
# Строка таблицы → FeatureVector / PaymentFacts
# ---------------------------------------------------------------------------


def _clean_number(v: Any) -> float:
    if v is None:
        return math.nan
    try:
        f = float(v)
    except (TypeError, ValueError):
        return math.nan
    return f


def _clean_category(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
        return None
    return str(v)


def row_to_vector(row: Mapping[str, Any], subject: SubjectType) -> FeatureVector:
    out: FeatureVector = {}
    for name in feature_names(subject):
        if feature_spec(subject, name).kind == FeatureKind.CATEGORY:
            out[name] = _clean_category(row[name])
        else:
            out[name] = _clean_number(row[name])
    return out


def row_to_facts(row: Mapping[str, Any]) -> PaymentFacts:
    def clean(v: Any) -> Any:
        if v is None or v is pd.NA:
            return None
        if isinstance(v, float) and math.isnan(v):
            return None
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.floating):
            return float(v)
        return v

    return PaymentFacts.model_validate(
        {name: clean(row["fact_" + name]) for name in PaymentFacts.model_fields}
    )

