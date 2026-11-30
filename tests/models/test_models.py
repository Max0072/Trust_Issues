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
    FEATURE_SET_VERSION,
    MODEL_PACKAGE_SCHEMA_VERSION,
    ContractMismatch,
    ModelName,
    ModelRunner,
    ModelTask,
    ReasonCode,
    SubjectType,
    read_feature_table,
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
    assert r.feature_set_version == FEATURE_SET_VERSION and r.features


def test_feature_set_version_mismatch() -> None:
    with pytest.raises(ContractMismatch, match="feature_set_version"):
        models.load_model(PKG / "fraud-0001", expected_feature_set_version="fs-9.9")


def test_missing_file_and_schema(tmp_path: Path) -> None:
    pkg = _copy_pkg("fraud-0001", tmp_path)
    (pkg / "report.json").unlink()
    with pytest.raises(ContractMismatch, match="report.json"):
        models.load_model(pkg)
    pkg2 = _copy_pkg("mule-0001", tmp_path)
    _edit_json(pkg2 / "manifest.json", schema_version="3.0")
    with pytest.raises(ContractMismatch):
        models.load_model(pkg2)


def test_old_package_version_is_incompatible(tmp_path: Path) -> None:
    """A 1.x package (with separate score post-processing) is not read silently: a clear version error."""
    assert MODEL_PACKAGE_SCHEMA_VERSION.split(".")[0] == "2"
    pkg = _copy_pkg("fraud-0001", tmp_path)
    _edit_json(pkg / "manifest.json", schema_version="1.1")
    with pytest.raises(ContractMismatch, match="MAJOR"):
        models.load_model(pkg)


def test_package_needs_no_extra_files() -> None:
    for name in ("fraud-0001", "scam_type-0001", "mule-0001"):
        assert sorted(f.name for f in (PKG / name).iterdir()) == ["manifest.json", "model.cbm", "report.json"]


def test_manifest_features_must_match_model(tmp_path: Path) -> None:
    pkg = _copy_pkg("mule-0001", tmp_path)
    raw = json.loads((pkg / "manifest.json").read_text())
    raw["features"] = list(reversed(raw["features"]))
    (pkg / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ContractMismatch, match="features"):
        models.load_model(pkg)


def test_multiclass_classes_must_match(tmp_path: Path) -> None:
    pkg = _copy_pkg("scam_type-0001", tmp_path)
    raw = json.loads((pkg / "manifest.json").read_text())
    raw["classes"] = list(reversed(raw["classes"]))
    (pkg / "manifest.json").write_text(json.dumps(raw))
    with pytest.raises(ContractMismatch, match="classes"):
        models.load_model(pkg)


# ---------------------------------------------------------------------------
# predict / predict_frame
# ---------------------------------------------------------------------------


def test_predict_binary_raw_probability_and_reasons() -> None:
    r = models.load_model(PKG / "fraud-0001")
    _, df = read_feature_table(FT_PAYMENTS)
    row = df.iloc[25]
    x = _vector(row, r.features)
    pred = r.predict(x)
    assert pred.model_name == ModelName.FRAUD and pred.model_version == "fraud-0001"
    assert 0.0 <= pred.probability <= 1.0 and pred.class_probabilities is None and pred.top_class is None

    # score = raw CatBoost P(1) (sigmoid of the logit), no post-processing
    cb = CatBoostClassifier()
    cb.load_model(str(PKG / "fraud-0001" / "model.cbm"))
    frame = pd.DataFrame([{f: (CAT_MISSING if x[f] is None else x[f]) if f in r.manifest.categorical_features
                           else x[f] for f in r.features}])
    cat_idx = [i for i, f in enumerate(r.features) if f in r.manifest.categorical_features]
    raw = cb.predict_proba(Pool(frame, cat_features=cat_idx))[0, 1]
    # P(1) is capped at 1 − 1e-6 (a score of exactly 1.0 is not cut off by a threshold)
    assert pred.probability == pytest.approx(min(float(raw), 1 - 1e-6), abs=1e-9)

    # reasons: at most three, codes from the catalogue, by descending weight, weights positive
    assert 0 < len(pred.reasons) <= 3
    weights = [rs.weight for rs in pred.reasons]
    assert weights == sorted(weights, reverse=True) and all(w >= 0 for w in weights)
    assert len({rs.code for rs in pred.reasons}) == len(pred.reasons)
    for rs in pred.reasons:
        assert rs.code in REASON_CATALOG and rs.text

    # the same reasons as from TreeSHAP directly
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


@pytest.mark.parametrize("name, ft", [("fraud-0001", FT_PAYMENTS), ("scam_type-0001", FT_PAYMENTS),
                                      ("mule-0001", FT_ACCOUNTS)])
def test_predict_row_input_equals_dataframe_input(name: str, ft: Path) -> None:
    """predict builds the CatBoost input as a list, without pandas: probabilities and TreeSHAP match those from
    the previous input (a one-row DataFrame via _frame), for every row of the fixture table
    and for vectors with missing values, bool and None."""
    r = models.load_model(PKG / name)
    _, df = read_feature_table(ft)
    vectors = [_vector(df.iloc[i], r.features) for i in range(len(df))]
    vectors += [{}, {f: None for f in r.features}, {"payee_is_new": True, "on_active_call": False, "age": 40}]
    for x in vectors:
        values = {f: x.get(f) for f in r.features}
        ref = Pool(r._frame(pd.DataFrame([values], columns=r.features)), cat_features=r._cat_idx)
        new = r._pool([r._row(values)])
        np.testing.assert_array_equal(r.model.predict_proba(new), r.model.predict_proba(ref))
        np.testing.assert_array_equal(r.model.get_feature_importance(new, type="ShapValues"),
                                      r.model.get_feature_importance(ref, type="ShapValues"))
        pred = r.predict(x)
        proba = r._proba(ref)
        assert pred.probability == (float(proba[0]) if r.task == ModelTask.BINARY else float(proba[0].max()))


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
        r.predict({"amount_eur_log": "a lot"})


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
                                             "NEW_ACCOUNT", "TURNOVER_KYC_MISMATCH",
                                             "SHARED_DEVICE", "MULE_NETWORK", "ACCOUNT_TAKEOVER")}
    for i in range(0, len(df), 7):
        pred = r.predict(_vector(df.iloc[i], r.features))
        assert {rs.code for rs in pred.reasons} <= account_codes


def test_predict_frame_is_raw_proba() -> None:
    """Binary: P(1) from predict_proba; multiclass: softmax over the classes as is."""
    for name, ft in (("mule-0001", FT_ACCOUNTS), ("scam_type-0001", FT_PAYMENTS)):
        r = models.load_model(PKG / name)
        _, df = read_feature_table(ft)
        cb = CatBoostClassifier()
        cb.load_model(str(PKG / name / "model.cbm"))
        raw = cb.predict_proba(Pool(r._frame(df), cat_features=r._cat_idx))  # the same CatBoost input
        out = r.predict_frame(df)
        if r.task == ModelTask.MULTICLASS:
            np.testing.assert_allclose(out[[f"proba_{c}" for c in r.classes]].to_numpy(), raw)
        else:
            np.testing.assert_allclose(out["probability"].to_numpy(), np.clip(raw[:, 1], 0, 1 - 1e-6))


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
        "is_round_amount": 5.0,  # no code: dropped
        "savings_moved_7d": -1.0,  # negative
        "unknown_feature": 9.0,
        "remote_access_active": float("nan"),
    }
    reasons = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {"amount_x_p95": 4.0})
    assert [r.code for r in reasons] == [ReasonCode.AMOUNT_X_P95, ReasonCode.ON_ACTIVE_CALL, ReasonCode.NEW_PAYEE]
    assert reasons[0].weight == 0.7
    assert reasons[0].text == "This amount is 4 times your usual"
    assert reasons[1].text == "You're on a call while making this payment"


def test_contributions_top_k_and_empty() -> None:
    contrib = {"amount_x_p95": 0.1, "payee_is_new": 0.2, "on_active_call": 0.3, "bank_fraud_score": 0.4}
    assert len(models.contributions_to_reasons(contrib, SubjectType.PAYMENT, top_k=2)) == 2
    assert models.contributions_to_reasons({"amount_x_p95": -0.5}, SubjectType.PAYMENT) == []
    assert models.contributions_to_reasons({}, SubjectType.ACCOUNT) == []
    # no feature value: fallback text
    r = models.contributions_to_reasons({"amount_x_p95": 1.234}, SubjectType.PAYMENT)
    assert r[0].text == "This amount is much higher than you usually pay" and r[0].weight == 1.23


def test_contributions_subject_registry() -> None:
    # account_age_days is in both registries: for the account NEW_ACCOUNT, for the payment no code
    acc = models.contributions_to_reasons({"account_age_days": 1.0}, SubjectType.ACCOUNT, {"account_age_days": 9.0})
    assert acc[0].code == ReasonCode.NEW_ACCOUNT and acc[0].text == "Account opened 9 days ago"
    assert models.contributions_to_reasons({"account_age_days": 1.0}, SubjectType.PAYMENT) == []


def test_missing_feature_value_is_not_a_reason() -> None:
    """Decision review #3: SHAP of a missing on_active_call / remote_access_active (no SDK)
    turned into the reasons "call" and "remote access"."""
    contrib = {"on_active_call": 1.84, "remote_access_active": 0.119, "amount_x_p95": 0.178,
               "payment_type": 0.5}
    feats = {"on_active_call": float("nan"), "remote_access_active": None, "amount_x_p95": 3.0,
             "payment_type": CAT_MISSING}
    reasons = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, feats)
    assert [r.code for r in reasons] == [ReasonCode.AMOUNT_X_P95]
    assert reasons[0].text == "This amount is 3 times your usual"
    # a known value: the reason stays
    known = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {**feats, "on_active_call": 1.0})
    assert known[0].code == ReasonCode.ON_ACTIVE_CALL


def test_runner_ignores_unknown_features_in_reasons() -> None:
    """Empty vector (everything unknown): the fixture's fraud-0001 produced VULNERABILITY as a reason."""
    r = models.load_model(PKG / "fraud-0001")
    assert r.predict({}).reasons == []


def test_amount_ratio_below_one_is_not_a_reason() -> None:
    """Decision review #3, in passing: with amount_x_p95=0.5 the text said "This amount is 0 times your usual"."""
    reasons = models.contributions_to_reasons({"amount_x_p95": 0.4, "payee_is_new": 0.1}, SubjectType.PAYMENT,
                                              {"amount_x_p95": 0.5, "payee_is_new": 1.0})
    assert [r.code for r in reasons] == [ReasonCode.NEW_PAYEE]
    assert all("0 times" not in r.text for r in reasons)


def test_missing_payee_added_counts_for_new_payee() -> None:
    """New payee: there is no record of it, minutes_since_payee_added is empty, yet its contribution is the largest.
    The missing value is informative here and counts towards NEW_PAYEE; with payee_is_new=0 it is dropped."""
    contrib = {"minutes_since_payee_added": 0.9, "payee_is_new": 0.05}
    new = models.contributions_to_reasons(contrib, SubjectType.PAYMENT,
                                          {"minutes_since_payee_added": float("nan"), "payee_is_new": 1.0})
    assert [r.code for r in new] == [ReasonCode.NEW_PAYEE] and new[0].weight == 0.95
    old = models.contributions_to_reasons({"minutes_since_payee_added": 0.9}, SubjectType.PAYMENT,
                                          {"minutes_since_payee_added": None, "payee_is_new": 0.0})
    assert old == []


def test_amount_reason_needs_payment_history() -> None:
    """AMOUNT_X_P95 after one to three payments: there is no "usual amount", nothing to compare with."""
    contrib = {"amount_x_p95": 0.8}
    feats = {"amount_x_p95": 5.0}
    few = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {**feats, "n_payments_180d": 3.0})
    assert few == []
    unknown = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {**feats, "n_payments_180d": None})
    assert unknown == []
    many = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, {**feats, "n_payments_180d": 36.0})
    assert [r.code for r in many] == [ReasonCode.AMOUNT_X_P95]
    # no key: behaviour as before
    assert [r.code for r in models.contributions_to_reasons(contrib, SubjectType.PAYMENT, feats)] == \
        [ReasonCode.AMOUNT_X_P95]


def test_reason_shown_only_when_fact_holds() -> None:
    """Stand, "Rent" demo: SHAP of payee_institution_type=UNKNOWN and the bank code put
    CRYPTO_OR_EMI_PAYEE first for a Cypriot bank IBAN; "Rent, November" gave SUSPICIOUS_REFERENCE;
    first foreign transfer for a customer who had already paid abroad; INSTANT_PAYMENT for INTERNAL."""
    contrib = {"payee_institution_type": 1.2, "payee_bank_code": 0.5, "remittance_keywords": 0.4,
               "remittance_empty": 0.3, "payee_country_differs": 0.6, "first_foreign_180d": 0.1,
               "payment_type": 0.2, "payee_amount_growth": 0.2, "payee_boc_senders_7d": 0.2, "age": 0.3,
               "on_active_call": 0.25}
    feats = {"payee_institution_type": "UNKNOWN", "payee_bank_code": "CY:002", "remittance_keywords": "NONE",
             "remittance_empty": 0.0, "remittance_name_mismatch": float("nan"), "payee_country_differs": 1.0,
             "first_foreign_180d": 0.0, "payment_type": "INTERNAL", "payee_amount_growth": float("nan"),
             "payee_boc_senders_7d": 0.0, "payee_boc_senders_30d": 0.0, "payee_new_senders_48h": 0.0,
             "age": 41.0, "protection_mode": "STANDARD", "on_active_call": 1.0}
    reasons = models.contributions_to_reasons(contrib, SubjectType.PAYMENT, feats)
    assert [r.code for r in reasons] == [ReasonCode.ON_ACTIVE_CALL]

    true_facts = {**feats, "payee_institution_type": "CRYPTO_VASP", "remittance_keywords": "SAFE_ACCOUNT",
                  "first_foreign_180d": 1.0, "payment_type": "SEPA_INSTANT", "age": 78.0}
    codes = [r.code for r in models.contributions_to_reasons(contrib, SubjectType.PAYMENT, true_facts, top_k=10)]
    assert codes[:3] == [ReasonCode.CRYPTO_OR_EMI_PAYEE, ReasonCode.SUSPICIOUS_REFERENCE,  # 1.7, 0.7
                         ReasonCode.FIRST_FOREIGN_TRANSFER]  # 0.7: on a tie, catalogue order
    assert {ReasonCode.INSTANT_PAYMENT, ReasonCode.VULNERABILITY} <= set(codes)
    assert ReasonCode.REPEAT_GROWING_PAYEE not in codes and ReasonCode.PAYEE_MANY_SENDERS not in codes
    # EMI is also a fact; an unknown type (CAT_MISSING) is not
    emi = models.contributions_to_reasons({"payee_institution_type": 1.0}, SubjectType.PAYMENT,
                                          {"payee_institution_type": "EMI"})
    assert [r.code for r in emi] == [ReasonCode.CRYPTO_OR_EMI_PAYEE]
    assert models.contributions_to_reasons({"payee_bank_code": 1.0}, SubjectType.PAYMENT,
                                           {"payee_bank_code": "LT:10000", "payee_institution_type": CAT_MISSING}) == []


def test_many_senders_text_without_7d_count() -> None:
    r = models.contributions_to_reasons({"payee_boc_senders_30d": 1.0}, SubjectType.PAYMENT,
                                        {"payee_boc_senders_7d": 0.0, "payee_boc_senders_30d": 6.0})
    assert r[0].code == ReasonCode.PAYEE_MANY_SENDERS
    assert r[0].text == "Many different customers have paid this recipient recently"


def test_probability_below_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decision review #2: a score of exactly 1.0 is not cut off by a threshold (score >= min, min <= 1.0):
    binary P(1) is capped at 1 − 1e-6."""
    r = models.load_model(PKG / "fraud-0001")
    scored = models.score_feature_table(r, FT_PAYMENTS)
    assert scored["probability"].max() < 1.0
    n = len(scored)
    monkeypatch.setattr(r.model, "predict_proba", lambda pool: np.tile([0.0, 1.0], (n, 1)))
    assert (r.predict_frame(read_feature_table(FT_PAYMENTS)[1])["probability"] == 1 - 1e-6).all()
