"""Online snapshot in Python (ti.features.point) = the same snapshot via SQL (ti.features.sql).

SQL is the only definition of the features (the offline table is computed from it); the fast Python
snapshot computation must give the same result on the same cut. Compared are the feature vector,
the facts and the snapshot's service flags: numbers with tolerance rtol 1e-9 (float summation order),
counters, flags and categories exactly. Online ↔ offline table parity is in test_online.py
(test_parity_with_feature_table) and here in test_all_payments_python_matches_offline_table.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pytest

from ti.contracts import (
    Action,
    Decision,
    DecisionMode,
    FeatureKind,
    LabelRow,
    PaymentAction,
    PaymentRequest,
    SubjectType,
    arrow_schema,
    feature_names,
    feature_spec,
    read_control_cases,
)
from ti.features import InMemoryOnlineStore, build_online_store, point
from ti.features import sql as S
from ti.features.engine import register_all, row_to_facts, row_to_vector
from ti.features.frames import FEATURE_ENTITIES, complete_entity, connect, empty_entity
from ti.features.offline import compute_table

from .conftest import DATASET, IBAN_KEY, all_payment_ids, request_from_upload

PAYMENT_FEATURES = feature_names(SubjectType.PAYMENT)
FLOAT_FACTS = {"amount_eur", "payee_mule_score"}
# Numeric counter features and codes: exact equality; tolerance only for amounts, shares and intervals.
EXACT_NUMBERS = {
    "payee_prior_payments_60d", "payee_boc_senders_7d", "payee_boc_senders_30d", "payee_new_senders_48h",
    "supplier_prior_payments_count", "supplier_distinct_ibans_count", "age", "income_band",
    "n_payees_180d", "n_payments_180d", "out_count_30d", "new_payees_30d", "count_to_new_payees_24h",
    "session_duration_s",
}
FLAGS = ("payee_account_id", "_has_customer", "_has_account", "_has_device", "_has_session")


def _close(a: Any, b: Any) -> bool:
    a_nan = a is None or (isinstance(a, float) and math.isnan(a))
    b_nan = b is None or (isinstance(b, float) and math.isnan(b))
    if a_nan or b_nan:
        return a_nan and b_nan
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def _exact(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def diff_rows(py: dict, sql: dict) -> dict[str, tuple[Any, Any]]:
    """Snapshot differences: features (row_to_vector), facts (row_to_facts), service fields."""
    out: dict[str, tuple[Any, Any]] = {}
    vp, vs = row_to_vector(py, SubjectType.PAYMENT), row_to_vector(sql, SubjectType.PAYMENT)
    assert list(vp) == list(vs) == PAYMENT_FEATURES
    for name in PAYMENT_FEATURES:
        numeric = feature_spec(SubjectType.PAYMENT, name).kind == FeatureKind.NUMBER
        ok = _close(vp[name], vs[name]) if numeric and name not in EXACT_NUMBERS else _exact(vp[name], vs[name])
        if not ok:
            out[name] = (vp[name], vs[name])
    fp = row_to_facts(py).model_dump(mode="python")
    fs = row_to_facts(sql).model_dump(mode="python")
    for name in fs:
        ok = _close(fp[name], fs[name]) if name in FLOAT_FACTS else fp[name] == fs[name]
        if not ok:
            out["fact_" + name] = (fp[name], fs[name])
    for name in FLAGS:
        if bool(py[name]) != bool(sql[name]) if name.startswith("_") else py[name] != sql[name]:
            out[name] = (py[name], sql[name])
    return out


def assert_same(store: InMemoryOnlineStore, req: PaymentRequest, *, allow_fallback: bool = False) -> bool:
    """Python = SQL at the ``req`` cut; True means computed by Python (False means Unsupported, if allowed)."""
    sql = store.snapshot_record(req, "sql")
    try:
        py = store.snapshot_record(req, "python")
    except point.Unsupported:
        if not allow_fallback:
            raise
        return False
    d = diff_rows(py, sql)
    assert d == {}, f"{req.payment_id} @ {req.requested_at}: {d}"
    return True


def _decision(payment_id: str, action: PaymentAction = PaymentAction.ALLOW) -> Decision:
    return Decision(
        decision_id=f"dec_{payment_id}",
        payment_id=payment_id,
        decision=action,
        risk_score=0.1,
        action=Action(type=action),
        model_version="test",
        mode=DecisionMode.LIVE,
    )


def _base_requests() -> list[PaymentRequest]:
    reqs = [request_from_upload(p) for p in all_payment_ids()]
    reqs += [c.request for c in read_control_cases(DATASET / "control_cases.json").cases]
    return reqs


@pytest.fixture(scope="module")
def store() -> InMemoryOnlineStore:
    s = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    assert isinstance(s, InMemoryOnlineStore)
    return s


# ---------------------------------------------------------------------------


def test_snapshot_uses_python_on_fixture(store: InMemoryOnlineStore) -> None:
    """Fixture snapshots are computed by Python, not SQL (otherwise online ↔ offline parity would test SQL)."""
    before = store.sql_fallbacks
    for req in _base_requests():
        store.snapshot(req)
    assert store.sql_fallbacks == before
    assert store.snapshot_engine == "auto"


def test_all_payments_python_matches_offline_table(store: InMemoryOnlineStore) -> None:
    """All fixture payments: Python snapshot = offline feature table row (all features and facts)."""
    df, *_ = compute_table(DATASET, SubjectType.PAYMENT)
    offline = df.set_index("payment_id")
    for pid in all_payment_ids():
        py = store.snapshot_record(request_from_upload(pid), "python")
        off = offline.loc[pid].to_dict()
        off = {k: (None if (v is pd.NA or (not isinstance(v, str) and pd.isna(v))) else v) for k, v in off.items()}
        off.update({k: py[k] for k in FLAGS})  # the table has no service columns
        assert diff_rows(py, off) == {}, pid


@pytest.mark.parametrize("shift", [
    timedelta(0), timedelta(microseconds=-1), timedelta(microseconds=1), timedelta(hours=-1), timedelta(hours=1),
    timedelta(hours=24), timedelta(hours=48, microseconds=1), timedelta(days=3), timedelta(days=7),
    timedelta(days=8), timedelta(days=30), timedelta(days=31), timedelta(days=61), timedelta(days=181),
    timedelta(days=-2), timedelta(days=-40),
])
def test_python_matches_sql_shifted(store: InMemoryOnlineStore, shift: timedelta) -> None:
    """Every payment and control case at a shifted time (window edges 24 h / 48 h / 7 / 30 / 60 / 180 days)."""
    for req in _base_requests():
        r = req.model_copy(update={"payment_id": f"{req.payment_id}_s", "requested_at": req.requested_at + shift})
        assert_same(store, r)


def test_python_matches_sql_variations(store: InMemoryOnlineStore) -> None:
    """Permutations of payees and accounts, unknown customer / device, remittance texts, suppliers."""
    reqs = _base_requests()
    ibans = sorted({r.creditor_iban for r in reqs if r.creditor_iban})
    accounts = sorted({(r.customer_id, r.debtor_account_id) for r in reqs})
    n = 0
    for i, req in enumerate(reqs):
        variants = [
            {"device_id": "dev_unknown"},
            {"customer_id": "cust_nobody", "debtor_account_id": "acc_nobody"},
            {"debtor_account_id": "acc_nobody"},
            {"remittance_info": None}, {"remittance_info": "   "}, {"remittance_info": "Safe Account transfer"},
            {"remittance_info": "Инвестиции BTC"}, {"remittance_info": "εγγύηση πληρωμής"},
            {"supplier_tin": "CY10000001X", "creditor_name": "Acme Ltd"},
            {"supplier_vat": "CY99999999L"}, {"creditor_name": "Other Name"},
            {"currency": "USD", "amount": 1234.0}, {"amount": 5000.0}, {"amount": 0.0},
            {"session": req.session.model_copy(update={"limit_changed_in_session": True, "ip_country": "NG"})},
        ]
        variants += [{"creditor_iban": iban} for iban in ibans[i % 3::3]]
        variants += [{"customer_id": c, "debtor_account_id": a} for c, a in accounts[i % 4::4]]
        for k, upd in enumerate(variants):
            r = req.model_copy(update={"payment_id": f"{req.payment_id}_v{k}", **upd})
            assert_same(store, r)
            n += 1
    assert n > 500


def test_unsupported_remittance_falls_back_to_sql(store: InMemoryOnlineStore) -> None:
    """lower in DuckDB (utf8proc) and in Python differ (İ, final Σ): such a snapshot goes through SQL."""
    req = request_from_upload("pmt_0030")
    for text in ("İNVEST", "ΑΣΦΑΛΗΣ ΛΟΓΑΡΙΑΣΜΟΣ"):
        r = req.model_copy(update={"payment_id": "fallback_" + text[:3], "remittance_info": text})
        with pytest.raises(point.Unsupported):
            store.snapshot_record(r, "python")
        before = store.sql_fallbacks
        snap = store.snapshot(r)
        assert store.sql_fallbacks == before + 1
        assert snap.features["remittance_keywords"] == store.snapshot_record(r, "sql")["remittance_keywords"]


def test_replay_with_history_updates() -> None:
    """A series of decisions on a store at mid-period: after each record (ALLOW / WARN at once,
    HOLD / CHALLENGE after execution, some cancelled), labels and scores, Python = SQL, including
    at times before already recorded payments. Payments repeat: customer history grows."""
    reqs = sorted(_base_requests(), key=lambda r: r.requested_at)
    mid = reqs[len(reqs) // 2].requested_at
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY, as_of=mid)
    actions = [PaymentAction.ALLOW, PaymentAction.WARN, PaymentAction.HOLD, PaymentAction.ALLOW,
               PaymentAction.CHALLENGE, PaymentAction.ALLOW, PaymentAction.COOLING_OFF]
    held: list[tuple[str, datetime]] = []
    done: list[PaymentRequest] = []
    k = 0
    for rnd in range(4):
        for req in reqs:
            k += 1
            t = mid + timedelta(hours=7 * k + rnd)
            iban = reqs[(k * 5) % len(reqs)].creditor_iban if k % 3 == 0 else req.creditor_iban
            r = req.model_copy(update={"payment_id": f"rp{rnd}_{k}", "requested_at": t, "creditor_iban": iban,
                                       "amount": float(req.amount) * (1 + (k % 5) / 10)})
            assert_same(store, r)
            a = actions[k % len(actions)]
            store.record_decision(r, _decision(r.payment_id, a))
            if a in (PaymentAction.HOLD, PaymentAction.CHALLENGE, PaymentAction.COOLING_OFF):
                held.append((r.payment_id, t))
            if k % 4 == 0 and held:
                pid, ht = held.pop(0)
                store.confirm_execution(pid, ht + timedelta(hours=3))
            if k % 9 == 0 and done:
                store.cancel_payment(done[-1].payment_id)
            if k % 11 == 0 and held:
                store.cancel_payment(held.pop()[0])
            if k % 13 == 0:
                snap = store.snapshot(r)
                if snap.facts.payee_account_id:
                    store.add_labels([LabelRow(
                        subject_type=SubjectType.ACCOUNT, subject_id=snap.facts.payee_account_id, label="MULE",
                        event_time=t - timedelta(days=1), known_at=t + timedelta(hours=2), source="AML")])
                store.load_mule_scores({req.debtor_account_id: 0.3}, as_of=t)
            done.append(r)
            if k % 10 == 0:  # a time before the latest records: they are not visible
                for old in done[-5:]:
                    assert_same(store, old.model_copy(update={"payment_id": old.payment_id + "_early",
                                                              "requested_at": old.requested_at - timedelta(minutes=30)}))
    assert store.sql_fallbacks == 0


def test_concurrent_snapshots_match_sequential() -> None:
    """The service answers from several threads: snapshots and decision writes from 8 threads (including
    via the SQL path on the shared DuckDB connection) do not fail and give the same vectors as one by one."""
    from concurrent.futures import ThreadPoolExecutor

    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    reqs = _base_requests()
    expected = {r.payment_id: row_to_vector(store.snapshot_record(r, "sql"), SubjectType.PAYMENT) for r in reqs}

    def work(i: int) -> list[tuple[str, dict]]:
        out = []
        for r in reqs[i % 3::3]:
            engine = "sql" if i % 2 else "python"
            out.append((r.payment_id, row_to_vector(store.snapshot_record(r, engine), SubjectType.PAYMENT)))
            store.record_decision(r.model_copy(update={"payment_id": f"thr{i}_{r.payment_id}",
                                                       "requested_at": r.requested_at + timedelta(days=400)}),
                                  _decision(f"thr{i}_{r.payment_id}"))  # history after all times
        return out

    with ThreadPoolExecutor(8) as pool:
        results = [x for part in pool.map(work, range(16)) for x in part]
    assert len(results) == sum(len(reqs[i % 3::3]) for i in range(16))
    for pid, vec in results:
        exp = expected[pid]
        bad = {k for k, v in vec.items()
               if not (_close(v, exp[k]) if isinstance(v, float) and isinstance(exp[k], float) else v == exp[k])}
        assert bad == set(), pid
    assert store.sql_fallbacks == 0


@pytest.mark.parametrize("outcome", [None, "EXECUTED", "REJECTED", "CANCELLED_BY_CUSTOMER", "PENDING"])
def test_payment_out_row_matches_out_all_sql(outcome: str | None) -> None:
    """History row of a recorded decision (point.payment_out_row) = out_all_sql for this payment order."""
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    con = connect(threads=1)
    try:
        for req in _base_requests():
            t = req.requested_at.astimezone(timezone.utc)
            iban, country, bank = store._payee(req)
            amount_eur, _ = store._to_eur(req.amount, req.currency)
            p = store._payment_dict(req, iban, country, bank, amount_eur, t, t + timedelta(hours=1), store._supplier(req))
            p["outcome"] = outcome
            tables = {name: complete_entity(empty_entity(name), name) for name in FEATURE_ENTITIES}
            tables["payments"] = complete_entity(pa.Table.from_pylist([p], schema=arrow_schema("payments", stored=True)),
                                                 "payments")
            tables["accounts"] = store._tables["accounts"].select(customer_id=[req.customer_id])
            tables["payees"] = store._tables["payees"].select(customer_id=[req.customer_id])
            register_all(con, tables)
            expected = con.sql(S.out_all_sql()).to_arrow_table().to_pylist()
            got = pa.Table.from_pylist(point.payment_out_row(p), schema=store._out_all.schema).to_pylist()
            assert got == expected, req.payment_id
    finally:
        con.close()


def test_duckdb_semantics_used_by_point() -> None:
    """SQL rules that point re-implements by hand: does DuckDB execute them the same way."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    trim_tab, rnd_pos, rnd_neg, null_max = con.execute(
        "SELECT trim(E'\\t x \\n'), round(2.5::DOUBLE), round(-2.5::DOUBLE), "
        "max(struct_pack(a := x)).a FROM (VALUES (1), (NULL)) v(x)"
    ).fetchone()
    assert trim_tab == "\t x \n" and point._blank("  ") and not point._blank("\t")
    assert (rnd_pos, rnd_neg) == (point._sql_round(2.5), point._sql_round(-2.5)) == (3, -3)
    assert null_max is None and point._struct_key((None,)) > point._struct_key((10**9,))
    ts = datetime(2026, 1, 1, 0, 0, 0, 123457, tzinfo=timezone.utc)
    assert con.execute("SELECT epoch(?::TIMESTAMPTZ)", [ts]).fetchone()[0] == point._epoch(ts)
    for text in ("Safe Account", "ИНВЕСТИЦИИ", "εγγύηση", "Tax refund", "", None, "hello"):
        sql_group = con.execute(f"SELECT {S.remittance_group_sql('x')} FROM (SELECT ?::VARCHAR AS x)",
                                [text]).fetchone()[0]
        assert point.remittance_group(text) == sql_group, text
    con.close()
