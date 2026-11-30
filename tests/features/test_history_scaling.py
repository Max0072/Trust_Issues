"""Payment history without a quadratic join: a mass payee under the memory limit and a
bit-for-bit match with the previous formula (``payment_features_sql(reference=True)``)."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from ti.features import sql as S
from ti.features.engine import Flags, compute_out_all, normalize_payment_frame, register_all
from ti.features.frames import (
    FEATURE_ENTITIES,
    MEMORY_LIMIT_ENV,
    TEMP_DIR_ENV,
    complete_entity,
    connect,
    empty_entity,
    load_entities,
    memory_limit,
)

from .conftest import DATASET

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
MASS_IBAN = "IBAN_TAX"


def _table(entity: str, rows: list[dict]) -> pa.Table:
    if not rows:
        return complete_entity(empty_entity(entity), entity)
    types = {f.name: f.type for f in empty_entity(entity).schema}
    keys = sorted({k for r in rows for k in r})
    return complete_entity(pa.table({k: pa.array([r.get(k) for r in rows], types[k]) for k in keys}), entity)


def _entities(
    *,
    n: int,
    customers: int,
    step_s: int = 600,
    lag: Callable[[int, random.Random], int] = lambda j, rnd: 0,
    other_ibans: int = 0,
    own_pair: bool = False,
    seed: int = 7,
) -> dict[str, pa.Table]:
    """n payments to MASS_IBAN (and, if other_ibans > 0, interleaved with other IBANs) from `customers`
    customers, one every step_s seconds; ``lag(j)`` is how many seconds known_at is later than requested_at
    (negative means earlier, which also happens for orders)."""
    rnd = random.Random(seed)
    old = T0 - timedelta(days=400)
    cust = [dict(customer_id=f"c{i}", customer_type="SME", residency_country=rnd.choice(["CY", "GR"]),
                 event_time=old, known_at=old) for i in range(customers)]
    acc = [dict(account_id=f"a{i}", customer_id=f"c{i}", iban_hash=f"OWN{i}", currency="EUR",
                account_type="CURRENT", event_time=old, known_at=old) for i in range(customers)]
    payees = []
    if own_pair:  # IBAN_1 becomes an own account of c0 mid-period
        mid = T0 + timedelta(seconds=step_s * n // 2)
        acc.append(dict(account_id="a_own", customer_id="c0", iban_hash="IBAN_1", currency="EUR",
                        account_type="SAVINGS", event_time=mid, known_at=mid))
    for i in range(customers):
        payees.append(dict(payee_id=f"p{i}", customer_id=f"c{i}", iban_hash=MASS_IBAN, supplier_id_hash="SUP_TAX",
                           institution_type="BANK", event_time=old, known_at=old))
    pays, txs = [], []
    for j in range(n):
        t = T0 + timedelta(seconds=j * step_s)
        c = j % customers
        iban = MASS_IBAN if other_ibans == 0 or rnd.random() < 0.5 else f"IBAN_{rnd.randrange(other_ibans)}"
        pays.append(dict(
            payment_id=f"pm{j:06d}", customer_id=f"c{c}", debtor_account_id=f"a{c}",
            amount=100.0 + j % 17, currency="EUR", amount_eur=100.0 + (j * 37) % 1000 / 7,
            creditor_iban_hash=iban, creditor_country=rnd.choice(["CY", "GR", "DE"]),
            payment_type="SEPA", channel="APP", requested_at=t, event_time=t,
            known_at=t + timedelta(seconds=lag(j, rnd)),
            outcome="EXECUTED" if rnd.random() < 0.9 else None,
            supplier_id_hash="SUP_TAX" if iban == MASS_IBAN and rnd.random() < 0.7 else None,
            supplier_name_hash=rnd.choice([None, "N_TAX"]) if iban == MASS_IBAN else rnd.choice([None, "N_X"]),
        ))
        if other_ibans and rnd.random() < 0.3:  # a transaction without an order, known with a delay
            tt = t + timedelta(seconds=step_s // 3)
            txs.append(dict(
                transaction_id=f"tx{j:06d}", account_id=f"a{c}", direction="DEBIT", amount=50.0,
                amount_eur=round(rnd.uniform(1, 900), 2), currency="EUR",
                counterparty_iban_hash=rnd.choice([MASS_IBAN, None, f"IBAN_{rnd.randrange(other_ibans)}"]),
                counterparty_country=rnd.choice(["CY", None]), payment_type="SEPA",
                category=rnd.choice([None, "SUPPLIER"]), balance_after=round(rnd.uniform(-50, 5000), 2),
                supplier_name_hash=rnd.choice([None, "N_TAX"]),
                event_time=tt, known_at=tt + timedelta(seconds=max(0, lag(j, rnd))),
            ))
    tables = {name: _table(name, []) for name in FEATURE_ENTITIES}
    tables.update(customers=_table("customers", cust), accounts=_table("accounts", acc),
                  payees=_table("payees", payees), payments=_table("payments", pays),
                  transactions=_table("transactions", txs))
    return tables


def _features(
    con: duckdb.DuckDBPyConnection, tables: dict[str, pa.Table], *, reference: bool, flags: Flags = Flags()
) -> pd.DataFrame:
    register_all(con, tables)
    con.register("out_all", compute_out_all(con))
    con.execute(f"CREATE OR REPLACE TEMP VIEW q AS {S.payment_query_from_payments_sql()}")
    sql = S.payment_features_sql(has_remittance=flags.has_remittance, has_trusted_contact=flags.has_trusted_contact,
                                 reference=reference)
    return normalize_payment_frame(con.execute(sql).df()).set_index("payment_id").sort_index()


def _assert_identical(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert list(a.index) == list(b.index) and list(a.columns) == list(b.columns)
    for col in a.columns:
        x, y = a[col], b[col]
        if x.dtype.kind == "f":
            xv, yv = x.to_numpy(), y.to_numpy()
            # Money sums/means depend on the float summation order: tolerance rtol 1e-9.
            # Integer values (counters, flags) are compared exactly.
            integral = (np.mod(xv, 1) == 0) | (np.mod(yv, 1) == 0)
            close = np.isclose(xv, yv, rtol=1e-9, atol=0.0)
            same = np.where(integral, xv == yv, close) | (np.isnan(xv) & np.isnan(yv))
        else:
            same = np.array([(p == q) or (pd.isna(p) and pd.isna(q)) for p, q in zip(x, y)], dtype=bool)
        assert same.all(), f"{col}: {[(a.index[i], x.iloc[i], y.iloc[i]) for i in np.where(~same)[0][:3]]}"


def _ambiguous_count(con: duckdb.DuckDBPyConnection) -> int:
    """How many payments went into the join (CTE amb): checks that both branches run."""
    sql = S.payment_features_sql(has_remittance=True, has_trusted_contact=True)
    head = sql.split("qh AS")[0].rstrip().rstrip(",")
    return int(con.execute(f"{head} SELECT count(*) FROM amb").fetchone()[0])


def test_mass_payee_30000_payments_under_1gb(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """One customer, one payee, 30,000 payments; a few payments become known later (the join branch)."""
    monkeypatch.setenv(MEMORY_LIMIT_ENV, "1GB")
    monkeypatch.setenv(TEMP_DIR_ENV, str(tmp_path / "spill"))
    n, step = 30_000, 600
    tables = _entities(n=n, customers=1, step_s=step, lag=lambda j, rnd: 3600 if j % 1000 == 7 else 0)
    con = connect()
    try:
        plain = duckdb.connect(":memory:")
        plain.execute("SET memory_limit = '1GB'")
        # fetchall: DuckDB 2.0 treats the result as unconsumed after fetchone() and blocks further work
        assert con.execute("SELECT current_setting('memory_limit')").fetchall() == \
            plain.execute("SELECT current_setting('memory_limit')").fetchall()
        plain.close()
        df = _features(con, tables, reference=False)
        assert 0 < _ambiguous_count(con) < n
    finally:
        con.close()
    assert len(df) == n
    last = df.loc[f"pm{n - 1:06d}"]
    in_180d = 180 * 86400 // step - 1  # (t − 180 d, t): payments j' ∈ (n − 1 − 25 920, n − 1)
    assert last["n_payments_180d"] == in_180d
    assert last["payee_prior_payments_60d"] == 60 * 86400 // step - 1
    assert last["n_payees_180d"] == 1.0
    executed = sum(1 for p in tables["payments"].column("outcome").to_pylist()[: n - 1] if p == "EXECUTED")
    assert last["supplier_prior_payments_count"] == executed
    assert last["supplier_distinct_ibans_count"] == 1.0
    assert last["iban_new_for_known_supplier"] == 0.0
    # the payment right after the late pm001007 (known an hour later): the late one is not visible yet
    assert df.loc["pm001008", "n_payments_180d"] == 1007.0  # pm000000..pm001006
    assert df.loc["pm001013", "n_payments_180d"] == 1013.0  # an hour later it is visible


@pytest.mark.parametrize(
    "case",
    [
        dict(n=900, customers=3, other_ibans=4),
        dict(n=900, customers=3, other_ibans=4, own_pair=True),
        dict(n=900, customers=3, other_ibans=4, lag=lambda j, rnd: rnd.choice([0, 0, 0, 1800, 7200, 86400 * 3])),
        dict(n=900, customers=2, other_ibans=3, own_pair=True, step_s=3600,
             lag=lambda j, rnd: rnd.choice([0, 0, 0, 0, -1200, 900, 86400 * 200])),
    ],
    ids=["prompt", "own_pair", "late_known", "mixed"],
)
def test_matches_reference_formula_on_small_sample(case: dict) -> None:
    tables = _entities(**case)
    con = connect()
    try:
        new = _features(con, tables, reference=False)
        ref = _features(con, tables, reference=True)
    finally:
        con.close()
    _assert_identical(ref, new)


def test_matches_reference_formula_on_fixture() -> None:
    tables, present = load_entities(DATASET)
    flags = Flags.from_present(present)
    con = connect()
    try:
        new = _features(con, tables, reference=False, flags=flags)
        ref = _features(con, tables, reference=True, flags=flags)
    finally:
        con.close()
    _assert_identical(ref, new)


def test_connect_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(TEMP_DIR_ENV, str(tmp_path / "spill"))
    monkeypatch.setenv(MEMORY_LIMIT_ENV, "50%")
    assert memory_limit() is not None and memory_limit().endswith("MiB")
    monkeypatch.delenv(MEMORY_LIMIT_ENV)
    assert memory_limit() is not None and memory_limit().endswith("MiB")  # 60% of the machine's memory
    monkeypatch.setenv(MEMORY_LIMIT_ENV, "512MB")
    con = connect()
    try:
        temp_dir, order = con.execute(
            "SELECT current_setting('temp_directory'), current_setting('preserve_insertion_order')"
        ).fetchone()
    finally:
        con.close()
    assert Path(temp_dir).parent == tmp_path / "spill"
    assert order is False
    with pytest.raises(ValueError):
        monkeypatch.setenv(MEMORY_LIMIT_ENV, "150%")
        memory_limit()
