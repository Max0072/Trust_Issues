from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier, Pool

from ti import models
from ti.contracts import (
    CAT_MISSING,
    REASON_CATALOG,
    CalibrationMethod,
    Calibrator,
    ContractMismatch,
    ModelName,
    ModelRunner,
    ModelTask,
    PlattParams,
    ReasonCode,
    SubjectType,
    read_calibrator,
    read_feature_table,
    write_calibrator,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "data"
PKG = FIXTURES / "models"
FT_ACCOUNTS = FIXTURES / "features" / "ft_0002"
FT_PAYMENTS = FIXTURES / "features" / "ft_0004"


def _vector(row: pd.Series, features: list[str]) -> dict:
    out = {}
    for f in features:
        v = row[f]
        if isinstance(v, str):
            out[f] = v
        elif v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
            out[f] = None if not isinstance(v, float) else float("nan")
        else:
            out[f] = float(v)
    return out


def _copy_pkg(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(PKG / name, dst)
    return dst


def _edit_json(path: Path, **update: object) -> None:
    raw = json.loads(path.read_text())
    raw.update(update)
    path.write_text(json.dumps(raw))


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,task,n_classes", [("fraud-0001", ModelTask.BINARY, 2), ("scam_type-0001", ModelTask.MULTICLASS, 6),
                            ("mule-0001", ModelTask.BINARY, 2)]
)
def test_load_fixture_packages(name: str, task: ModelTask, n_classes: int) -> None:
    r = models.load_model(PKG / name)
    assert isinstance(r, ModelRunner) and isinstance(r, models.CatBoostModelRunner)
    assert r.version == name and r.task == task and len(r.classes) == n_classes
    assert r.feature_set_version == "fs-1.0" and r.features


def test_feature_set_version_mismatch() -> None:
    with pytest.raises(ContractMismatch, match="feature_set_version"):
        models.load_model(PKG / "fraud-0001", expected_feature_set_version="fs-9.9")


def test_missing_file_and_schema(tmp_path: Path) -> None:
    pkg = _copy_pkg("fraud-0001", tmp_path)
    (pkg / "report.json").unlink()
    with pytest.raises(ContractMismatch, match="report.json"):
        models.load_model(pkg)
    pkg2 = _copy_pkg("mule-0001", tmp_path)
    _edit_json(pkg2 / "manifest.json", schema_version="2.0")
    with pytest.raises(ContractMismatch):
        models.load_model(pkg2)


def test_manifest_features_must_match_model(tmp_path: Path) -> None:
    pkg = _copy_pkg("mule-0001", tmp_path)
    raw = json.loads((pkg / "manifest.json").read_text())
    raw["features"] = list(reversed(raw["features"]))
    (pkg / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ContractMismatch, match="признаки"):
        models.load_model(pkg)


def test_multiclass_classes_must_match(tmp_path: Path) -> None:
    pkg = _copy_pkg("scam_type-0001", tmp_path)
    raw = json.loads((pkg / "manifest.json").read_text())
    raw["classes"] = list(reversed(raw["classes"]))
    (pkg / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ContractMismatch, match="классы"):
        models.load_model(pkg)


# ---------------------------------------------------------------------------
# predict / predict_frame
# ---------------------------------------------------------------------------


def test_predict_binary_with_calibration_and_reasons() -> None:
    r = models.load_model(PKG / "fraud-0001")
    _, df = read_feature_table(FT_PAYMENTS)
    row = df.iloc[25]
    x = _vector(row, r.features)
    pred = r.predict(x)
    assert pred.model_name == ModelName.FRAUD and pred.model_version == "fraud-0001"
    assert 0.0 <= pred.probability <= 1.0 and pred.class_probabilities is None and pred.top_class is None

    # калибровка = np.interp по кривой от сырого выхода CatBoost
    cb = CatBoostClassifier()
    cb.load_model(str(PKG / "fraud-0001" / "model.cbm"))
    frame = pd.DataFrame([{f: (CAT_MISSING if x[f] is None else x[f]) if f in r.manifest.categorical_features
                           else x[f] for f in r.features}])
    cat_idx = [i for i, f in enumerate(r.features) if f in r.manifest.categorical_features]
    raw = cb.predict_proba(Pool(frame, cat_features=cat_idx))[0, 1]
    curve = read_calibrator(PKG / "fraud-0001").isotonic["1"]
    # калиброванная P(1) ограничена сверху 1 − 1e-6 (оценка ровно 1.0 не отсекается порогом)
    assert pred.probability == pytest.approx(min(float(np.interp(raw, curve.x, curve.y)), 1 - 1e-6), abs=1e-9)

    # причины: не больше трёх, коды из справочника, по убыванию веса, веса положительные
    assert 0 < len(pred.reasons) <= 3
    weights = [rs.weight for rs in pred.reasons]
    assert weights == sorted(weights, reverse=True) and all(w >= 0 for w in weights)
    assert len({rs.code for rs in pred.reasons}) == len(pred.reasons)
    for rs in pred.reasons:
        assert rs.code in REASON_CATALOG and rs.text

    # те же причины, что по TreeSHAP напрямую
    shap = cb.get_feature_importance(Pool(frame, cat_features=cat_idx), type="ShapValues")[0, :-1]
    expected = models.contributions_to_reasons(dict(zip(r.features, shap)), SubjectType.PAYMENT, x)
    assert pred.reasons == expected


def test_predict_matches_predict_frame() -> None:
    r = models.load_model(PKG / "fraud-0001")
    _, df = read_feature_table(FT_PAYMENTS)
    df = df.set_index(pd.Index([f"i{i}" for i in range(len(df))]))
    out = r.predict_frame(df)
    assert list(out.columns) == ["probability"] and list(out.index) == list(df.index)
    for i in (0, 21, 30):
        p = r.predict(_vector(df.iloc[i], r.features)).probability
        assert out["probability"].iloc[i] == pytest.approx(p)


def test_predict_missing_features() -> None:
    r = models.load_model(PKG / "fraud-0001")
    pred = r.predict({})
    assert 0.0 <= pred.probability <= 1.0
    out = r.predict_frame(pd.DataFrame({"amount_eur_log": [1.0, np.nan], "payment_type": ["SEPA_INSTANT", None]}))
    assert len(out) == 2 and out["probability"].between(0, 1).all()
    empty = r.predict_frame(pd.DataFrame(columns=r.features))
    assert list(empty.columns) == ["probability"] and len(empty) == 0


def test_predict_bool_and_bad_values() -> None:
    r = models.load_model(PKG / "fraud-0001")
    assert 0 <= r.predict({"payee_is_new": True, "on_active_call": False}).probability <= 1
    with pytest.raises(ValueError):
        r.predict({"amount_eur_log": "много"})


def test_predict_multiclass() -> None:
    r = models.load_model(PKG / "scam_type-0001")
    _, df = read_feature_table(FT_PAYMENTS)
    pred = r.predict(_vector(df.iloc[23], r.features))
    probs = pred.class_probabilities
    assert probs is not None and list(probs) == r.classes
    assert sum(probs.values()) == pytest.approx(1.0)
    assert pred.top_class == max(probs, key=probs.get)
    assert pred.probability == pytest.approx(probs[pred.top_class])
    assert len(pred.reasons) <= 3

    out = r.predict_frame(df)
    assert list(out.columns) == [f"proba_{c}" for c in r.classes] + ["top_class"]
    np.testing.assert_allclose(out[[f"proba_{c}" for c in r.classes]].sum(axis=1), 1.0)
    assert out["top_class"].iloc[23] == pred.top_class


def test_predict_mule_reasons_are_account_codes() -> None:
    r = models.load_model(PKG / "mule-0001")
    _, df = read_feature_table(FT_ACCOUNTS)
    account_codes = {ReasonCode(c) for c in ("MANY_NEW_SENDERS_48H", "PASSTHROUGH_FLOW", "VICTIM_INFLOWS",
                                             "NEW_ACCOUNT", "REPORTED_FRAUD", "TURNOVER_KYC_MISMATCH",
                                             "SHARED_DEVICE", "MULE_NETWORK", "ACCOUNT_TAKEOVER")}
    for i in range(0, len(df), 7):
        pred = r.predict(_vector(df.iloc[i], r.features))
        assert {rs.code for rs in pred.reasons} <= account_codes


def test_platt_calibration_applied(tmp_path: Path) -> None:
    pkg = _copy_pkg("mule-0001", tmp_path)
    write_calibrator(pkg, Calibrator(method=CalibrationMethod.PLATT, platt={"1": PlattParams(a=-4.0, b=2.0)}))
    _edit_json(pkg / "manifest.json", calibration="PLATT")
    r = models.load_model(pkg)
    raw_runner = models.load_model(PKG / "mule-0001")
    _, df = read_feature_table(FT_ACCOUNTS)
    cb = CatBoostClassifier()
    cb.load_model(str(pkg / "model.cbm"))
    got = r.predict_frame(df)["probability"].to_numpy()
    x = raw_runner._frame(df)  # тот же вход CatBoost
    raw = cb.predict_proba(Pool(x, cat_features=raw_runner._cat_idx))[:, 1]
    np.testing.assert_allclose(got, 1 / (1 + np.exp(-4.0 * raw + 2.0)))


def test_multiclass_missing_class_curve_gives_zero(tmp_path: Path) -> None:
    pkg = _copy_pkg("scam_type-0001", tmp_path)
    cal = read_calibrator(pkg)
    cal.isotonic["OTHER"] = cal.isotonic["OTHER"].model_copy(update={"x": [0.0, 1.0], "y": [0.0, 0.0]})
    write_calibrator(pkg, cal)
    r = models.load_model(pkg)
    _, df = read_feature_table(FT_PAYMENTS)
    out = r.predict_frame(df)
    assert (out["proba_OTHER"] == 0).all()
    np.testing.assert_allclose(out[[f"proba_{c}" for c in r.classes]].sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# score_feature_table
# ---------------------------------------------------------------------------


def test_score_feature_table_binary_and_multiclass() -> None:
    m, df = read_feature_table(FT_PAYMENTS)
    out = models.score_feature_table(models.load_model(PKG / "fraud-0001"), FT_PAYMENTS)
    assert list(out.columns) == m.key_columns + ["probability"] and len(out) == len(df)
    assert out["payment_id"].tolist() == df["payment_id"].tolist()
    out2 = models.score_feature_table(models.load_model(PKG / "scam_type-0001"), FT_PAYMENTS)
    assert out2.columns[-1] == "top_class" and len(out2) == len(df)
    out3 = models.score_feature_table(models.load_model(PKG / "mule-0001"), FT_ACCOUNTS)
    assert list(out3.columns) == ["account_id", "customer_id", "as_of", "probability"]


def test_score_feature_table_version_mismatch(tmp_path: Path) -> None:
    dst = tmp_path / "ft"
    shutil.copytree(FT_ACCOUNTS, dst)
    _edit_json(dst / "manifest.json", feature_set_version="fs-0.9")
    with pytest.raises(ContractMismatch):
        models.score_feature_table(models.load_model(PKG / "mule-0001"), dst)


# ---------------------------------------------------------------------------
# contributions_to_reasons
# ---------------------------------------------------------------------------


def test_contributions_aggregate_by_code() -> None:
    contrib = {
        "amount_x_p95": 0.4, "amount_eur_log": 0.3,  # AMOUNT_X_P95 = 0.7
        "payee_is_new": 0.5,  # NEW_PAYEE
        "on_active_call": 0.6,  # ON_ACTIVE_CALL
        "is_round_amount": 5.0,  # без кода — отбрасывается
        "savings_moved_7d": -1.0,  # отрицательный
        "unknown_feature": 9.0,
        "remote_access_active": float("nan"),
    }
    reasons = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {"amount_x_p95": 4.0})
    assert [r.code for r in reasons] == [ReasonCode.AMOUNT_X_P95, ReasonCode.ON_ACTIVE_CALL, ReasonCode.NEW_PAYEE]
    assert reasons[0].weight == 0.7
    assert reasons[0].text == "Сумма в 4 раза больше обычной"
    assert reasons[1].text == "Перевод во время телефонного звонка"


def test_contributions_top_k_and_empty() -> None:
    contrib = {"amount_x_p95": 0.1, "payee_is_new": 0.2, "on_active_call": 0.3, "bank_fraud_score": 0.4}
    assert len(models.contributions_to_reasons(contrib, SubjectType.PAYMENT, top_k=2)) == 2
    assert models.contributions_to_reasons({"amount_x_p95": -0.5}, SubjectType.PAYMENT) == []
    assert models.contributions_to_reasons({}, SubjectType.ACCOUNT) == []
    # без значения признака — запасной текст
    r = models.contributions_to_reasons({"amount_x_p95": 1.234}, SubjectType.PAYMENT)
    assert r[0].text == "Сумма намного больше обычной для клиента" and r[0].weight == 1.23


def test_contributions_subject_registry() -> None:
    # account_age_days есть в обоих реестрах: у счёта — NEW_ACCOUNT, у платежа — без кода
    acc = models.contributions_to_reasons({"account_age_days": 1.0}, SubjectType.ACCOUNT, {"account_age_days": 9.0})
    assert acc[0].code == ReasonCode.NEW_ACCOUNT and acc[0].text == "Счёт открыт 9 дн. назад"
    assert models.contributions_to_reasons({"account_age_days": 1.0}, SubjectType.PAYMENT) == []


def test_missing_feature_value_is_not_a_reason() -> None:
    """Ревью decision №3: SHAP пропуска у on_active_call / remote_access_active (нет SDK)
    превращался в причины «звонок» и «удалённый доступ»."""
    contrib = {"on_active_call": 1.84, "remote_access_active": 0.119, "amount_x_p95": 0.178,
               "payment_type": 0.5}
    feats = {"on_active_call": float("nan"), "remote_access_active": None, "amount_x_p95": 3.0,
             "payment_type": CAT_MISSING}
    reasons = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, feats)
    assert [r.code for r in reasons] == [ReasonCode.AMOUNT_X_P95]
    assert reasons[0].text == "Сумма в 3 раза больше обычной"
    # известное значение — причина остаётся
    known = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {**feats, "on_active_call": 1.0})
    assert known[0].code == ReasonCode.ON_ACTIVE_CALL


def test_runner_ignores_unknown_features_in_reasons() -> None:
    """Пустой вектор (всё неизвестно): у образца fraud-0001 причиной выходил VULNERABILITY."""
    r = models.load_model(PKG / "fraud-0001")
    assert r.predict({}).reasons == []


def test_amount_ratio_below_one_is_not_a_reason() -> None:
    """Ревью decision №3, попутно: при amount_x_p95=0.5 текст был «Сумма в 0 раз больше обычной»."""
    reasons = models.contributions_to_reasons({"amount_x_p95": 0.4, "payee_is_new": 0.1}, SubjectType.PAYMENT,
                                              {"amount_x_p95": 0.5, "payee_is_new": 1.0})
    assert [r.code for r in reasons] == [ReasonCode.NEW_PAYEE]
    assert all("0 раз" not in r.text for r in reasons)


def test_calibrated_probability_below_one() -> None:
    """Ревью decision №2: isotonic с y_max=1.0 давал оценку ровно 1.0 (8 из 37 строк ft_0004),
    которую порог (score >= min, min <= 1.0) не может отсечь."""
    r = models.load_model(PKG / "fraud-0001")
    scored = models.score_feature_table(r, FT_PAYMENTS)
    assert scored["probability"].max() < 1.0
    assert (scored["probability"] >= 0.999).any()  # верх калибровки сохранён, только не ровно 1
