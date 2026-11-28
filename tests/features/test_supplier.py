"""Признаки поставщика (модель 1): привычный поставщик, новый IBAN, known_at, онлайн = офлайн."""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import pytest

from ti.contracts import (
    Action,
    Decision,
    DecisionMode,
    FEATURE_SET_VERSION,
    PaymentAction,
    PaymentRequest,
    ReasonCode,
    REASON_CATALOG,
    SubjectType,
    feature_spec,
    read_control_cases,
)
from ti.features import InMemoryOnlineStore, build_online_store
from ti.features.offline import compute_table

from .conftest import DATASET, IBAN_KEY, all_payment_ids, request_from_upload, same_value, ts

SUPPLIER_FEATURES = (
    "supplier_known",
    "supplier_prior_payments_count",
    "supplier_days_since_first_payment",
    "supplier_distinct_ibans_count",
    "iban_new_for_known_supplier",
    "supplier_iban_changed_days_ago",
)
NEW_IBAN = "CY91005001280000000000000999"  # ни разу не встречался в образце


@pytest.fixture(scope="module")
def offline() -> pd.DataFrame:
    df, *_ = compute_table(DATASET, SubjectType.PAYMENT)
    return df.set_index("payment_id")


@pytest.fixture(scope="module")
def store() -> InMemoryOnlineStore:
    s = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    assert isinstance(s, InMemoryOnlineStore)
    return s


def _cases() -> dict[str, PaymentRequest]:
    return {c.case_id: c.request for c in read_control_cases(DATASET / "control_cases.json").cases}


def _decision(payment_id: str, action: PaymentAction = PaymentAction.ALLOW) -> Decision:
    return Decision(decision_id=f"dec_{payment_id}", payment_id=payment_id, decision=action, risk_score=0.1,
                    action=Action(type=action), model_version="test", mode=DecisionMode.LIVE)


def _features(ds: Path) -> pd.DataFrame:
    df, *_ = compute_table(ds, SubjectType.PAYMENT)
    return df.set_index("payment_id")


def test_registry_and_reason() -> None:
    assert FEATURE_SET_VERSION == "fs-1.1"
    spec = feature_spec(SubjectType.PAYMENT, "iban_new_for_known_supplier")
    assert spec.reason_code == ReasonCode.SUPPLIER_IBAN_CHANGED and spec.kind.value == "bool"
    assert REASON_CATALOG[ReasonCode.SUPPLIER_IBAN_CHANGED].fallback_ru


def test_offline_values(offline: pd.DataFrame) -> None:
    # pmt_0030: Андреас → Olive Supplies (TIN в справочнике), до него 4 проводки этому поставщику
    usual = offline.loc["pmt_0030"]
    assert usual["supplier_known"] == 1.0 and usual["supplier_prior_payments_count"] == 4.0
    assert usual["supplier_distinct_ibans_count"] == 1.0 and usual["iban_new_for_known_supplier"] == 0.0
    assert math.isnan(usual["supplier_iban_changed_days_ago"])
    assert usual["supplier_days_since_first_payment"] == pytest.approx(70.0)
    # pmt_0032: тот же поставщик (TIN в поручении), новый IBAN
    new = offline.loc["pmt_0032"]
    assert new["supplier_known"] == 1.0 and new["iban_new_for_known_supplier"] == 1.0
    assert new["supplier_prior_payments_count"] == 5.0 and new["supplier_distinct_ibans_count"] == 1.0
    assert new["payee_is_new"] == 1.0
    # Неизвестный поставщик: 0, а не NaN (ключ есть, истории нет); дней с первого платежа — NaN
    first = offline.loc["pmt_0001"]
    assert first["supplier_known"] == 0.0 and first["supplier_prior_payments_count"] == 0.0
    assert first["iban_new_for_known_supplier"] == 0.0 and math.isnan(first["supplier_days_since_first_payment"])


@pytest.mark.parametrize("payment_id", all_payment_ids())
def test_online_matches_offline(store: InMemoryOnlineStore, offline: pd.DataFrame, payment_id: str) -> None:
    snap = store.snapshot(request_from_upload(payment_id))
    row = offline.loc[payment_id]
    assert {f: (snap.features[f], row[f]) for f in SUPPLIER_FEATURES if not same_value(snap.features[f], row[f])} == {}


def test_online_as_of_matches_offline(offline: pd.DataFrame) -> None:
    """Хранилище на момент платежа с новым IBAN даёт те же признаки, что офлайн-строка."""
    req = request_from_upload("pmt_0032")
    early = build_online_store(DATASET, iban_hash_key=IBAN_KEY, as_of=req.requested_at)
    snap = early.snapshot(req)
    assert all(same_value(snap.features[f], offline.loc["pmt_0032", f]) for f in SUPPLIER_FEATURES)


def test_control_cases(store: InMemoryOnlineStore) -> None:
    cases = _cases()
    # Реквизитов в запросе нет: поставщик узнан по TIN из справочника (свой IBAN) и по имени (новый IBAN)
    usual = store.snapshot(cases["andreas_usual_supplier"]).features
    assert usual["supplier_known"] == 1.0 and usual["iban_new_for_known_supplier"] == 0.0
    new = store.snapshot(cases["andreas_new_iban"]).features
    assert new["supplier_known"] == 1.0 and new["iban_new_for_known_supplier"] == 1.0
    # у Olive к этому моменту два IBAN: старый и исполненный pmt_0032
    assert new["supplier_distinct_ibans_count"] == 2.0
    # самый новый из прошлых IBAN — первый платёж pmt_0032 (12.11 09:00)
    since_change = cases["andreas_new_iban"].requested_at - ts("2026-11-12T09:00:00Z")
    assert new["supplier_iban_changed_days_ago"] == pytest.approx(since_change.total_seconds() / 86400)


def test_name_fallback_and_normalization(store: InMemoryOnlineStore) -> None:
    """Nicosia Logistics без реквизитов: ключ — имя без правовой формы, регистра и пробелов."""
    base = request_from_upload("pmt_0031")
    req = base.model_copy(update={"payment_id": "t_nicosia", "creditor_iban": NEW_IBAN,
                                  "creditor_name": "NICOSIA  logistics LTD."})
    f = store.snapshot(req).features
    assert f["supplier_known"] == 1.0 and f["iban_new_for_known_supplier"] == 1.0
    assert f["supplier_prior_payments_count"] == 4.0


def test_vat_with_spaces_matches(store: InMemoryOnlineStore) -> None:
    """VAT в справочнике записан с пробелами; в запросе — слитно и другим именем: тот же поставщик."""
    base = request_from_upload("pmt_0031")
    req = base.model_copy(update={"payment_id": "t_vat", "creditor_iban": NEW_IBAN,
                                  "creditor_name": "LP Packaging Cyprus", "supplier_vat": "cy10047733k"})
    f = store.snapshot(req).features
    assert f["supplier_known"] == 1.0 and f["iban_new_for_known_supplier"] == 1.0


def test_other_tin_same_name_is_other_supplier(store: InMemoryOnlineStore) -> None:
    """Реквизиты есть у обеих сторон и различаются — это другой поставщик, имя не спасает."""
    base = request_from_upload("pmt_0030")
    req = base.model_copy(update={"payment_id": "t_tin", "creditor_iban": NEW_IBAN, "supplier_tin": "CY99999999Z"})
    f = store.snapshot(req).features
    assert f["supplier_known"] == 0.0 and f["iban_new_for_known_supplier"] == 0.0


def test_no_supplier_key_is_nan(store: InMemoryOnlineStore) -> None:
    """Ни реквизитов, ни имени (одна правовая форма), получателя нет в справочнике → NaN, не 0."""
    base = request_from_upload("pmt_0030")
    req = base.model_copy(update={"payment_id": "t_nokey", "creditor_iban": NEW_IBAN, "creditor_name": "Ltd"})
    f = store.snapshot(req).features
    assert all(math.isnan(f[name]) for name in SUPPLIER_FEATURES)


def test_late_known_payment_not_counted(dataset_copy: Callable[..., Path], offline: pd.DataFrame) -> None:
    """pmt_0030 стал известен позже pmt_0032 — в его признаки не входит (known_at)."""
    def late(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[df["payment_id"] == "pmt_0030", "known_at"] = ts("2026-11-20T00:00:00Z")
        return df

    ds = dataset_copy({"payments": late})
    row = _features(ds).loc["pmt_0032"]
    assert row["supplier_prior_payments_count"] == offline.loc["pmt_0032", "supplier_prior_payments_count"] - 1
    req = request_from_upload("pmt_0032")
    snap = build_online_store(ds, iban_hash_key=IBAN_KEY, as_of=req.requested_at).snapshot(req)
    assert all(same_value(snap.features[f], row[f]) for f in SUPPLIER_FEATURES)


def test_only_executed_payments_count(dataset_copy: Callable[..., Path], offline: pd.DataFrame) -> None:
    """IBAN привычен только после исполненного платежа: HELD-поручение не считается."""
    def held(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[df["payment_id"] == "pmt_0032", "outcome"] = "HELD"
        return df

    ds = dataset_copy({"payments": held})
    feats = _features(ds)
    assert feats.loc["pmt_0032", "supplier_known"] == 1.0  # сам платёж по-прежнему считается
    store = build_online_store(ds, iban_hash_key=IBAN_KEY)
    f = store.snapshot(_cases()["andreas_new_iban"]).features
    assert f["supplier_distinct_ibans_count"] == 1.0 and math.isnan(f["supplier_iban_changed_days_ago"])
    # Тот же IBAN, что у удержанного pmt_0032, всё ещё новый для поставщика
    again = request_from_upload("pmt_0032").model_copy(
        update={"payment_id": "t_again", "requested_at": _cases()["andreas_new_iban"].requested_at})
    assert store.snapshot(again).features["iban_new_for_known_supplier"] == 1.0


def test_online_history_after_decisions() -> None:
    """ALLOW сразу делает IBAN привычным; CHALLENGE — только после confirm_execution."""
    store = build_online_store(DATASET, iban_hash_key=IBAN_KEY)
    first = _cases()["andreas_new_iban"]
    assert store.snapshot(first).features["iban_new_for_known_supplier"] == 1.0

    held = first.model_copy(update={"payment_id": "t_held"})
    store.record_decision(held, _decision("t_held", PaymentAction.CHALLENGE))
    later = first.model_copy(update={"payment_id": "t_later", "requested_at": first.requested_at + timedelta(hours=1)})
    assert store.snapshot(later).features["iban_new_for_known_supplier"] == 1.0
    store.confirm_execution("t_held", executed_at=first.requested_at + timedelta(minutes=30))
    f = store.snapshot(later).features
    assert f["iban_new_for_known_supplier"] == 0.0 and f["supplier_distinct_ibans_count"] == 3.0
    assert f["supplier_iban_changed_days_ago"] == pytest.approx(1 / 24)


def test_b2b_payments_without_device_and_session(dataset_copy: Callable[..., Path]) -> None:
    """B2B: в payments нет device_id и session_id — признаки устройства и сессии NaN, остальное считается."""
    ds = dataset_copy({"payments": lambda df: df.drop(columns=["device_id", "session_id"])})
    feats = _features(ds)
    for f in ("device_age_hours", "device_is_trusted", "minutes_since_login", "on_active_call", "payee_added_in_session"):
        assert feats[f].map(lambda v: isinstance(v, float) and math.isnan(v)).all(), f
    assert feats["device_platform"].isna().all()
    assert feats.loc["pmt_0032", "iban_new_for_known_supplier"] == 1.0
