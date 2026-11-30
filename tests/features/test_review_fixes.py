"""Regressions from the features review (findings #3–#6): scenarios from the review report."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

from ti.contracts import (
    FEATURE_SET_VERSION,
    MULE_SCORE_COLUMN,
    Action,
    Decision,
    DecisionMode,
    LabelRow,
    PaymentAction,
    SubjectType,
    fact_columns,
    feature_names,
    read_control_cases,
    read_feature_table,
    read_feature_table_manifest,
    write_feature_table,
)
from ti.features import attach_mule_scores, build_feature_table, build_online_store, mule_grid_moment
from ti.features.offline import compute_table, count_pit_violations

from .conftest import DATASET, IBAN_KEY, request_from_upload, same_value


def _decision(payment_id: str, action: PaymentAction) -> Decision:
    return Decision(
        decision_id=f"dec_{payment_id}",
        payment_id=payment_id,
        decision=action,
        risk_score=0.9,
        action=Action(type=action),
        model_version="test",
        mode=DecisionMode.LIVE,
    )


# ---------------------------------------------------------------------------
# #3: payee/sender_mule_score follow one rule online and offline
# ---------------------------------------------------------------------------


def _score(account_id: str, as_of: pd.Timestamp) -> float:
    h = hashlib.sha256(f"{account_id}|{as_of.isoformat()}".encode()).digest()
    return round(h[0] / 255.0, 6)


@pytest.fixture(scope="module")
def scored_tables(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """An account table on the snapshot grid + mule_score (one per snapshot) and payments involving the mule."""
    root = tmp_path_factory.mktemp("mule")
    am = build_feature_table(DATASET, SubjectType.ACCOUNT, root)
    manifest, acc = read_feature_table(root / am.feature_table_id, FEATURE_SET_VERSION)
    acc[MULE_SCORE_COLUMN] = [_score(a, t) for a, t in zip(acc["account_id"], acc["as_of"])]
    sm = manifest.model_copy(update={"feature_table_id": "ft_0900", "extra_columns": [MULE_SCORE_COLUMN]})
    write_feature_table(root / "ft_0900", acc[sm.columns], sm)
    pm = build_feature_table(DATASET, SubjectType.PAYMENT, root)
    out = attach_mule_scores(root / pm.feature_table_id, root / "ft_0900", root)
    _, pay = read_feature_table(root / out.feature_table_id)
    return root, acc, pay.set_index("payment_id")


def test_mule_score_parity_online_offline(scored_tables: tuple[Path, pd.DataFrame, pd.DataFrame]) -> None:
    """A store with score history gives the same payee/sender_mule_score as attach_mule_scores."""
    _, acc, pay = scored_tables
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    for as_of, part in acc.groupby("as_of"):
        store.load_mule_scores(dict(zip(part["account_id"], part[MULE_SCORE_COLUMN])), as_of=as_of.to_pydatetime())
    mismatches = []
    for payment_id, row in pay.iterrows():
        snap = store.snapshot(request_from_upload(payment_id))
        for f in ("payee_mule_score", "sender_mule_score"):
            if not same_value(snap.features[f], row[f]):
                mismatches.append((payment_id, f, snap.features[f], row[f]))
        if not same_value(snap.facts.payee_mule_score, row["fact_payee_mule_score"]):
            mismatches.append((payment_id, "fact_payee_mule_score", snap.facts.payee_mule_score, row["fact_payee_mule_score"]))
    assert not mismatches


def test_mule_score_parity_pipeline_style(scored_tables: tuple[Path, pd.DataFrame, pd.DataFrame]) -> None:
    """As the assembly layer does: the store at the payment moment, scores of one snapshot at mule_grid_moment(t)."""
    _, acc, pay = scored_tables
    for payment_id, row in pay.iterrows():
        req = request_from_upload(payment_id)
        grid = mule_grid_moment(req.requested_at)
        store = build_online_store(DATASET, iban_hash_key=IBAN_KEY, as_of=req.requested_at)
        part = acc[acc["as_of"] == pd.Timestamp(grid)]
        store.load_mule_scores(dict(zip(part["account_id"], part[MULE_SCORE_COLUMN])), as_of=grid)
        snap = store.snapshot(req)
        assert same_value(snap.features["payee_mule_score"], row["payee_mule_score"]), payment_id
        assert same_value(snap.features["sender_mule_score"], row["sender_mule_score"]), payment_id


def test_offline_mule_score_present_when_account_scored(
    scored_tables: tuple[Path, pd.DataFrame, pd.DataFrame],
) -> None:
    """Review scenario: every account snapshot has a score → offline is not NaN (was: payee 1.0, sender 0.86)."""
    _, _, pay = scored_tables
    internal = pay["payee_account_id"].notna()
    assert internal.any()
    assert pay.loc[internal, "payee_mule_score"].notna().all()
    assert pay.loc[~internal, "payee_mule_score"].isna().all()
    assert pay["sender_mule_score"].notna().all()


def test_online_stale_score_not_used() -> None:
    """A score is visible only for 24 h after its snapshot, as offline (it used to be taken forever)."""
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    req = read_control_cases(DATASET / "control_cases.json").cases[0].request  # Maria → student
    grid = mule_grid_moment(req.requested_at)
    store.load_mule_scores({"acc_student_mule": 0.4}, as_of=grid - timedelta(days=1))
    store.load_mule_scores({"acc_student_mule": 0.9}, as_of=grid)
    assert store.snapshot(req).features["payee_mule_score"] == pytest.approx(0.9)
    later = req.model_copy(update={"payment_id": "cc_later", "requested_at": grid + timedelta(days=1, hours=1)})
    assert math.isnan(store.snapshot(later).features["payee_mule_score"])
    earlier = req.model_copy(update={"payment_id": "cc_earlier", "requested_at": grid - timedelta(hours=1)})
    assert store.snapshot(earlier).features["payee_mule_score"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# #4: a stopped payment does not enter history until execution is confirmed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", [PaymentAction.CHALLENGE, PaymentAction.COOLING_OFF, PaymentAction.HOLD])
def test_stopped_payment_not_in_history(action: PaymentAction) -> None:
    """Maria pays a mule → HOLD; an hour later MULE on the account; after 2 h a repeat for 800 EUR."""
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = read_control_cases(DATASET / "control_cases.json").cases[0].request
    t = first.requested_at
    before = store.snapshot(first)
    store.record_decision(first, _decision(first.payment_id, action))
    store.add_labels(
        [
            LabelRow(
                subject_type=SubjectType.ACCOUNT, subject_id="acc_student_mule", label="MULE",
                event_time=t, known_at=t + timedelta(hours=1), source="AML",
            )
        ]
    )
    repeat = first.model_copy(update={"payment_id": "cc_repeat", "requested_at": t + timedelta(hours=2), "amount": 800.0})
    snap = store.snapshot(repeat)
    assert snap.features["payee_is_new"] == 1.0
    assert snap.features["payee_prior_payments_60d"] == 0.0
    assert snap.features["n_payments_180d"] == before.features["n_payments_180d"]
    assert snap.facts.payee_on_watchlist and not snap.facts.payee_established
    assert store.pending_payments() == [first.payment_id]

    # Execution confirmed: the payment enters history.
    assert store.confirm_execution(first.payment_id)
    assert not store.confirm_execution(first.payment_id)
    after = store.snapshot(repeat.model_copy(update={"payment_id": "cc_repeat2"}))
    assert after.features["payee_is_new"] == 0.0 and after.features["payee_prior_payments_60d"] == 1.0


@pytest.mark.parametrize("action", [PaymentAction.ALLOW, PaymentAction.WARN])
def test_allowed_payment_recorded_at_once(action: PaymentAction) -> None:
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = read_control_cases(DATASET / "control_cases.json").cases[0].request
    store.record_decision(first, _decision(first.payment_id, action))
    repeat = first.model_copy(update={"payment_id": "cc_repeat", "requested_at": first.requested_at + timedelta(hours=2)})
    snap = store.snapshot(repeat)
    assert snap.features["payee_is_new"] == 0.0 and snap.features["payee_prior_payments_60d"] == 1.0
    assert store.pending_payments() == []


# ---------------------------------------------------------------------------
# #5: payees/accounts from the future do not change history; the violation counter is real
# ---------------------------------------------------------------------------


MARIA_UTILITY_PAYEE = "pay_maria_util0"
LATE_KNOWN = pd.Timestamp("2026-11-26 12:00", tz="UTC")


def _late_own_payee(df: pd.DataFrame) -> pd.DataFrame:
    """A late payees row: the IBAN of Maria's utility is marked as an own account (known_at after all payments)."""
    row = df[df.payee_id == MARIA_UTILITY_PAYEE].iloc[0].copy()
    row["payee_id"] = "pay_maria_util0_own"
    row["is_own_account"] = True
    row["institution_type"] = "CRYPTO_VASP"
    row["event_time"] = LATE_KNOWN
    row["known_at"] = LATE_KNOWN
    return pd.concat([df, row.to_frame().T], ignore_index=True).astype(df.dtypes.to_dict())


def test_late_payee_row_does_not_change_history(dataset_copy: Callable[..., Path], tmp_path: Path) -> None:
    base, *_ = compute_table(DATASET, SubjectType.PAYMENT)
    ds = dataset_copy({"payees": _late_own_payee})
    m = build_feature_table(ds, SubjectType.PAYMENT, tmp_path / "ft")
    _, late = read_feature_table(tmp_path / "ft" / m.feature_table_id)
    base, late = base.set_index("payment_id"), late.set_index("payment_id")
    cols = [*fact_columns(), *feature_names(SubjectType.PAYMENT)]
    diffs = {
        (pid, c): (base.loc[pid, c], late.loc[pid, c])
        for pid in base.index
        for c in cols
        if base.loc[pid, "as_of"] < LATE_KNOWN and not same_value(base.loc[pid, c], late.loc[pid, c])
    }
    assert not diffs  # was: pmt_0033 n_payments_180d 6→4, n_payees_180d 3→2, out_count_30d 3→2
    assert m.point_in_time_violations == 0


def test_late_payee_row_does_not_change_account_snapshots(dataset_copy: Callable[..., Path], tmp_path: Path) -> None:
    """A snapshot of Maria's account an hour after her payment to the utility (tx_0010, 2026-11-03 11:00)."""
    ds = dataset_copy({"payees": _late_own_payee})
    early = datetime(2026, 11, 3, 12, tzinfo=timezone.utc)
    a = build_feature_table(DATASET, SubjectType.ACCOUNT, tmp_path / "a", as_of=early)
    b = build_feature_table(ds, SubjectType.ACCOUNT, tmp_path / "b", as_of=early)
    _, da = read_feature_table(tmp_path / "a" / a.feature_table_id)
    _, db = read_feature_table(tmp_path / "b" / b.feature_table_id)
    da, db = da.set_index("account_id"), db.set_index("account_id")
    for c in feature_names(SubjectType.ACCOUNT):
        for acc_id in da.index:
            assert same_value(da.loc[acc_id, c], db.loc[acc_id, c]), (acc_id, c)


def test_pit_counter_counts(tmp_path: Path) -> None:
    """The counter counts mismatches against a recomputation on filter_known(as_of) rather than writing a constant 0."""
    from ti.features.engine import Flags, compute_out_all, register_all
    from ti.features.frames import connect, load_entities

    df, *_rest, violations = compute_table(DATASET, SubjectType.PAYMENT)
    assert violations == 0
    tables, present = load_entities(DATASET)
    con = connect()
    try:
        register_all(con, tables)
        con.register("out_all", compute_out_all(con))
        tampered = df.copy()
        first = tampered["as_of"] == tampered["as_of"].min()  # the first moment is always in the sample
        tampered.loc[first, "n_payments_180d"] = tampered.loc[first, "n_payments_180d"] + 1
        n = count_pit_violations(con, tables, Flags.from_present(present), SubjectType.PAYMENT, tampered)
    finally:
        con.close()
    assert n == int(first.sum()) >= 1
    m = build_feature_table(DATASET, SubjectType.ACCOUNT, tmp_path)
    assert read_feature_table_manifest(tmp_path / m.feature_table_id).point_in_time_violations == 0


# ---------------------------------------------------------------------------
# #6: a late derived MULE beats an earlier direct NOT_MULE
# ---------------------------------------------------------------------------


def _fraud_to(account_id: str, *, known_at: str) -> dict[str, Callable[[pd.DataFrame], pd.DataFrame]]:
    accounts = pd.read_parquet(DATASET / "accounts.parquet").set_index("account_id")
    target_hash = accounts.loc[account_id, "iban_hash"]

    def payments(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.loc[df.payment_id == "pmt_0017", "creditor_iban_hash"] = target_hash  # 2026-11-01
        return df

    def labels(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        row = df.iloc[0].copy()
        row["subject_type"], row["subject_id"], row["label"] = "PAYMENT", "pmt_0017", "FRAUD"
        row["scam_type"], row["source"] = "SAFE_ACCOUNT", "ANALYST"
        row["event_time"] = pd.Timestamp("2026-11-01 12:00", tz="UTC")
        row["known_at"] = pd.Timestamp(known_at, tz="UTC")
        df = df[~((df.subject_type == "PAYMENT") & (df.subject_id == "pmt_0017"))]
        return pd.concat([df, row.to_frame().T], ignore_index=True).astype(df.dtypes.to_dict())

    return {"payments": payments, "labels": labels}


def _account_label(ds: Path, out: Path, account_id: str) -> pd.Series:
    m = build_feature_table(ds, SubjectType.ACCOUNT, out, as_of=datetime(2026, 11, 26, tzinfo=timezone.utc))
    _, df = read_feature_table(out / m.feature_table_id)
    return df.set_index("account_id").loc[account_id]


def test_later_derived_mule_beats_earlier_not_mule(dataset_copy: Callable[..., Path], tmp_path: Path) -> None:
    """acc_r06: NOT_MULE as of 2026-10-21; FRAUD on a payment to it confirmed 2026-11-10 → MULE."""
    ds = dataset_copy(_fraud_to("acc_r06", known_at="2026-11-10 12:00"))
    s = _account_label(ds, tmp_path / "ft", "acc_r06")
    assert s["label"] == "MULE" and s["label_derived"]
    assert s["label_known_at"] == pd.Timestamp("2026-11-10 12:00", tz="UTC")


def test_later_direct_label_beats_earlier_derived(dataset_copy: Callable[..., Path], tmp_path: Path) -> None:
    """FRAUD known before the direct NOT_MULE (2026-10-21) → NOT_MULE applies."""
    ds = dataset_copy(_fraud_to("acc_r06", known_at="2026-10-20 12:00"))
    s = _account_label(ds, tmp_path / "ft", "acc_r06")
    assert s["label"] == "NOT_MULE" and not s["label_derived"]
    assert s["label_known_at"] == pd.Timestamp("2026-10-21 10:00", tz="UTC")
