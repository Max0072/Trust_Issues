"""Decision layer on the tests/fixtures samples (dc-0001, decision log, ft_0004, control cases)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ti import decision as D
from ti.contracts import (
    FEATURE_SET_VERSION,
    ChallengeAnswer,
    ConfigStatus,
    ContractMismatch,
    CustomerType,
    DecisionConfig,
    DecisionEventType,
    DecisionMode,
    DecisionRecord,
    FlowId,
    InstitutionType,
    ModelName,
    ModelVersions,
    OnlineSnapshot,
    OverrideCode,
    PaymentAction as PA,
    PaymentFacts,
    Prediction,
    ProtectionMode,
    Reason,
    ReasonCode,
    ScamTypeGuess,
    read_control_cases,
    read_decision_config,
    read_decision_log,
    read_feature_table,
    write_feature_table,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
MODELS = ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")


@pytest.fixture()
def config() -> DecisionConfig:
    cfg = read_decision_config(FIX / "config" / "decision" / "dc-0001.json", MODELS)
    return cfg.model_copy(update={"holdout_share": 0.0})


@pytest.fixture()
def log() -> list[DecisionRecord]:
    return read_decision_log(FIX / "decisions")


def snap(rec: DecisionRecord, **facts) -> OnlineSnapshot:
    return OnlineSnapshot(
        payment_id=rec.payment_id,
        feature_set_version=rec.feature_set_version,
        features=rec.features,
        facts=rec.facts.model_copy(update=facts),
    )


def fraud(p: float, version: str = "fraud-0001") -> Prediction:
    return Prediction(
        model_name=ModelName.FRAUD,
        model_version=version,
        probability=p,
        reasons=[
            Reason(code=ReasonCode.AMOUNT_X_P95, weight=0.5, text="a"),
            Reason(code=ReasonCode.NEW_PAYEE, weight=0.3, text="b"),
            Reason(code=ReasonCode.ON_ACTIVE_CALL, weight=0.1, text="c"),
        ],
    )


def scam(top: str, version: str = "scam_type-0001") -> Prediction:
    return Prediction(
        model_name=ModelName.SCAM_TYPE, model_version=version, probability=0.6,
        class_probabilities={top: 0.6, "OTHER": 0.4} if top != "OTHER" else {"OTHER": 1.0}, top_class=top,
    )


def by_pid(log: list[DecisionRecord], pid: str) -> DecisionRecord:
    return next(r for r in log if r.payment_id == pid)


# ---------------------------------------------------------------------------
# Configuration, segments, thresholds, holdout
# ---------------------------------------------------------------------------


def test_default_config_matches_fixture() -> None:
    fixture = read_decision_config(FIX / "config" / "decision" / "dc-0001.json")
    cfg = D.default_config(MODELS, version="dc-0001", created_at=fixture.created_at)
    assert cfg.status == ConfigStatus.DRAFT
    # the sample was written by an older schema MINOR (readable); compare the content
    assert cfg.model_dump(mode="json", exclude={"schema_version"}) == fixture.model_dump(
        mode="json", exclude={"schema_version"}
    )


def test_select_segment(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    facts = log[0].facts
    assert D.select_segment(config, facts).name == "retail_payment"
    enh = facts.model_copy(update={"protection_mode": ProtectionMode.ENHANCED})
    assert D.select_segment(config, enh).name == "retail_enhanced"
    for ct in (CustomerType.SME, CustomerType.CORPORATE):
        assert D.select_segment(config, facts.model_copy(update={"customer_type": ct})).name == "sme_payment"
    only_sme = config.model_copy(update={"segments": [s for s in config.segments if s.name == "sme_payment"]})
    with pytest.raises(ValueError):
        D.select_segment(only_sme, facts)


@pytest.mark.parametrize(
    "score,action",
    [(0.0, PA.ALLOW), (0.039, PA.ALLOW), (0.04, PA.WARN), (0.12, PA.CHALLENGE), (0.30, PA.CHALLENGE),
     (0.31, PA.COOLING_OFF), (0.62, PA.HOLD), (1.0, PA.HOLD)],
)
def test_threshold_action(config: DecisionConfig, score: float, action: PA) -> None:
    assert D.threshold_action(config.segments[2], score) == action


def test_is_holdout_deterministic_and_share() -> None:
    ids = [f"pmt_{i:05d}" for i in range(20000)]
    assert [D.is_holdout(i, 0.01) for i in ids[:50]] == [D.is_holdout(i, 0.01) for i in ids[:50]]
    assert not any(D.is_holdout(i, 0.0) for i in ids[:100])
    assert all(D.is_holdout(i, 1.0) for i in ids[:100])
    share = np.mean([D.is_holdout(i, 0.01) for i in ids])
    assert 0.005 < share < 0.015


# ---------------------------------------------------------------------------
# decide: replaying the sample decision log records
# ---------------------------------------------------------------------------


def test_decide_reproduces_fixture_log(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    for rec in log:
        out = D.decide(rec.request, snap(rec), rec.fraud, rec.scam_type, config, decision_id=rec.decision_id, now=NOW)
        d, e = out.decision, rec.decision
        assert d.decision == e.decision, rec.decision_id
        assert d.action == e.action, rec.decision_id
        assert d.risk_score == e.risk_score
        assert d.scam_type_guess == e.scam_type_guess
        assert d.model_version == e.model_version == "fraud-0001+scam_type-0001+mule-0001@dc-0001"
        assert out.segment == rec.segment
        assert out.threshold_action == rec.threshold_action
        assert out.applied_rules == rec.applied_rules, rec.decision_id
        assert out.decision_config_version == "dc-0001" and out.models == MODELS
        assert out.created_at == NOW and out.decision_id == rec.decision_id
        assert [r.code for r in d.reasons] == [r.code for r in e.reasons]
        # Sample dec_fixture_02 sets override=MATERIALITY_CAP although the cap did not change WARN;
        # per the contract, override is only the rule that changed the decision.
        if rec.decision_id != "dec_fixture_02":
            assert d.override == e.override, rec.decision_id
        assert out.model_dump(mode="json")["decision"]["latency_ms"] == 0


def test_own_account_skips_model(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0036")
    out = D.decide(rec.request, snap(rec), None, None, config)
    assert out.decision.decision == PA.ALLOW
    assert out.decision.override == OverrideCode.OWN_ACCOUNT
    assert out.decision.risk_score == 0.0 and out.decision.reasons == []
    assert out.decision.scam_type_guess == ScamTypeGuess.UNKNOWN
    assert out.fraud is None and not out.degraded and "degraded" not in out.decision.model_dump()
    assert out.decision_id.startswith("dec_") and len(out.decision_id) == 20


def test_missing_model_is_an_error(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    """There is no «rules only» mode: without a model score no decision is made on a third-party account,
    even if the snapshot used to be marked degraded (the flag is dropped)."""
    rec = by_pid(log, "pmt_0022")
    with pytest.raises(ValueError):
        D.decide(rec.request, snap(rec), None, None, config)
    old = snap(rec).model_dump()
    old["degraded"] = True  # an old call with the flag: accepted, the flag is dropped
    legacy = type(snap(rec)).model_validate(old)
    with pytest.raises(ValueError):
        D.decide(rec.request, legacy, None, None, config)
    wl = snap(rec, payee_on_watchlist=True)
    with pytest.raises(ValueError):
        D.decide(rec.request, wl, None, None, config)
    from ti.decision import _rules

    with pytest.raises(ValueError):
        _rules.evaluate(snap(rec).facts, None, config, rec.payment_id)


def test_missing_customer_data_flagged_in_record(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    """DecisionRecord.degraded now means «part of the customer data is missing» (snapshot.missing)."""
    rec = by_pid(log, "pmt_0022")
    part = snap(rec).model_copy(update={"missing": ["device"]})
    out = D.decide(rec.request, part, fraud(0.1), None, config)
    assert out.degraded is True and "degraded" not in out.decision.model_dump()
    assert D.decide(rec.request, snap(rec), fraud(0.1), None, config).degraded is False


def test_model_version_mismatch(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0022")
    with pytest.raises(ContractMismatch):
        D.decide(rec.request, snap(rec), fraud(0.5, "fraud-0002"), None, config)
    with pytest.raises(ContractMismatch):
        D.decide(rec.request, snap(rec), fraud(0.5), scam("INVOICE", "scam_type-0009"), config)


def test_materiality_cap_and_exceptions(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0033")  # 52 EUR, BANK, domestic
    out = D.decide(rec.request, snap(rec), fraud(0.9), None, config)
    assert out.threshold_action == PA.HOLD and out.decision.decision == PA.WARN
    assert out.decision.override == OverrideCode.MATERIALITY_CAP
    assert out.decision.risk_score == 0.9  # the score stays computed
    for facts in (
        {"payee_institution_type": InstitutionType.CRYPTO_VASP},
        {"payee_institution_type": InstitutionType.EMI},
        {"payee_country_differs": True},
        {"payee_mule_score": 0.7},
    ):
        assert D.decide(rec.request, snap(rec, **facts), fraud(0.9), None, config).decision.decision == PA.HOLD
    # SME: cap 5000
    sme = snap(rec, customer_type=CustomerType.SME, amount_eur=4999.0)
    assert D.decide(rec.request, sme, fraud(0.9), None, config).decision.decision == PA.WARN
    sme = snap(rec, customer_type=CustomerType.SME, amount_eur=5000.0)
    assert D.decide(rec.request, sme, fraud(0.9), None, config).decision.decision == PA.HOLD


def test_watchlist(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0033")
    out = D.decide(rec.request, snap(rec, payee_on_watchlist=True), fraud(0.01), None, config)
    assert out.decision.decision == PA.HOLD
    assert out.decision.override == OverrideCode.PAYEE_ON_WATCHLIST
    assert out.decision.reasons[0].code == ReasonCode.PAYEE_ON_WATCHLIST and len(out.decision.reasons) == 3
    est = snap(rec, payee_on_watchlist=True, payee_established=True, payee_is_internal=True)
    out = D.decide(rec.request, est, fraud(0.01), None, config)
    assert out.decision.decision == PA.COOLING_OFF
    assert out.decision.override == OverrideCode.WATCHLIST_ESTABLISHED_PAYEE
    # long-standing payee, but the amount is above the materiality threshold → HOLD
    big = snap(rec, payee_on_watchlist=True, payee_established=True, payee_is_internal=True, amount_eur=1500.0)
    assert D.decide(rec.request, big, fraud(0.01), None, config).decision.decision == PA.HOLD
    # the result is the maximum: the model's HOLD beats the soft rule
    big = snap(rec, payee_on_watchlist=True, payee_established=True, payee_is_internal=True,
               payee_institution_type=InstitutionType.EMI)
    assert D.decide(rec.request, big, fraud(0.9), None, config).decision.decision == PA.HOLD


def test_holdout_only_hard_rules(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    cfg = config.model_copy(update={"holdout_share": 1.0})
    rec = by_pid(log, "pmt_0026")
    out = D.decide(rec.request, snap(rec), rec.fraud, rec.scam_type, cfg)
    assert out.holdout and out.decision.decision == PA.ALLOW
    assert out.model_action == PA.HOLD and out.threshold_action == PA.HOLD
    assert out.decision.override == OverrideCode.HOLDOUT and OverrideCode.HOLDOUT in out.applied_rules
    assert out.decision.risk_score == rec.decision.risk_score  # the score is written to the log
    wl = D.decide(rec.request, snap(rec, payee_on_watchlist=True), rec.fraud, rec.scam_type, cfg)
    assert wl.decision.decision == PA.HOLD and wl.holdout


def test_shadow_mode(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0022")
    assert D.decide(rec.request, snap(rec), rec.fraud, None, config).decision.mode == DecisionMode.LIVE
    req = rec.request.model_copy(update={"mode": DecisionMode.SHADOW})
    assert D.decide(req, snap(rec), rec.fraud, None, config).decision.mode == DecisionMode.SHADOW
    shadow = config.model_copy(update={"mode": DecisionMode.SHADOW})
    req = rec.request.model_copy(update={"mode": DecisionMode.LIVE})  # the request does not lift SHADOW
    out = D.decide(req, snap(rec), rec.fraud, None, shadow)
    assert out.decision.mode == DecisionMode.SHADOW and out.decision.decision == PA.COOLING_OFF


@pytest.mark.parametrize(
    "top,flow",
    [("SAFE_ACCOUNT", FlowId.SAFE_ACCOUNT_SCAM), ("INVESTMENT", FlowId.INVESTMENT_SCAM),
     ("ROMANCE", FlowId.ROMANCE_SCAM), ("INVOICE", FlowId.INVOICE_CHANGE),
     ("PURCHASE", FlowId.GENERAL_SCAM), ("OTHER", FlowId.GENERAL_SCAM)],
)
def test_flow_by_scam_type(config: DecisionConfig, log: list[DecisionRecord], top: str, flow: FlowId) -> None:
    rec = by_pid(log, "pmt_0022")
    out = D.decide(rec.request, snap(rec), fraud(0.2), scam(top), config)
    assert out.decision.decision == PA.CHALLENGE
    assert out.decision.action.flow_id == flow and out.decision.scam_type_guess == top
    assert out.decision.action.cooling_off_hours is None


def test_flow_default_and_action_fields(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0022")
    out = D.decide(rec.request, snap(rec), fraud(0.2), None, config)
    assert out.decision.action.flow_id == FlowId.GENERAL_SCAM
    assert out.decision.scam_type_guess == ScamTypeGuess.UNKNOWN
    warn = D.decide(rec.request, snap(rec), fraud(0.05), scam("INVOICE"), config)
    assert warn.decision.decision == PA.WARN and warn.decision.action.flow_id is None
    enh = snap(rec, protection_mode=ProtectionMode.ENHANCED, has_trusted_contact=True)
    out = D.decide(rec.request, enh, fraud(0.4), None, config)
    assert out.segment == "retail_enhanced" and out.decision.decision == PA.COOLING_OFF
    assert out.decision.action.cooling_off_hours == 48 and out.decision.action.notify_trusted_contact is True
    ch = D.decide(rec.request, enh, fraud(0.2), None, config)
    assert ch.decision.action.notify_trusted_contact is False


# ---------------------------------------------------------------------------
# Customer answers
# ---------------------------------------------------------------------------


def answer(qid: str, value: str) -> ChallengeAnswer:
    return ChallengeAnswer(question_id=qid, value=value, answered_at=NOW)


def test_alarming_answer_raises_to_hold(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0022")  # COOLING_OFF, safe_account_scam
    later = NOW + timedelta(minutes=5)
    out = D.apply_challenge_answers(rec, [answer("called_by", "bank_police_support")], config, now=later)
    assert out.event_type == DecisionEventType.CHALLENGE_ANSWERED
    assert out.decision_id == rec.decision_id and out.created_at == later
    assert out.decision.decision == PA.HOLD and out.decision.override == OverrideCode.CUSTOMER_ANSWER
    assert OverrideCode.CUSTOMER_ANSWER in out.applied_rules
    assert out.decision.reasons[0].code == ReasonCode.CUSTOMER_ANSWER
    assert out.challenge_answers[0]["question_id"] == "called_by"
    assert out.decision.action.flow_id == FlowId.SAFE_ACCOUNT_SCAM
    assert rec.decision.decision == PA.COOLING_OFF  # the original record does not change


def test_calm_answers_never_lower(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0026")  # HOLD
    out = D.apply_challenge_answers(rec, [answer("called_by", "no"), answer("purpose", "family")], config, now=NOW)
    assert out.decision.decision == PA.HOLD and out.decision.override == rec.decision.override
    rec = by_pid(log, "pmt_0022")
    out = D.apply_challenge_answers(rec, [answer("helper", "relative")], config, now=NOW)
    assert out.decision.decision == PA.COOLING_OFF


def test_unknown_question_or_answer(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0022")
    with pytest.raises(ValueError):
        D.apply_challenge_answers(rec, [answer("met_payee", "yes")], config)
    with pytest.raises(ValueError):
        D.apply_challenge_answers(rec, [answer("called_by", "!bank_police_support")], config)


# ---------------------------------------------------------------------------
# Control cases
# ---------------------------------------------------------------------------


def _case_snapshot(case, facts: PaymentFacts) -> OnlineSnapshot:
    return OnlineSnapshot(payment_id=case.request.payment_id, feature_set_version=FEATURE_SET_VERSION, features={}, facts=facts)


def test_control_cases(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    cases = {c.case_id: c for c in read_control_cases(FIX / "datasets" / "ds_0001" / "control_cases.json").cases}
    base = log[0].facts
    maria = cases["maria_safe_account"]
    facts = base.model_copy(update={"amount_eur": maria.request.amount, "payee_is_internal": True,
                                    "payee_institution_type": InstitutionType.BANK})
    rec = D.decide(maria.request, _case_snapshot(maria, facts), fraud(0.5), scam("SAFE_ACCOUNT"), config)
    res = D.check_control_case(maria, rec)
    assert res.passed and res.decision == PA.COOLING_OFF and res.expect_at_least == PA.COOLING_OFF
    assert res.risk_score == 0.5 and res.threshold_action == PA.COOLING_OFF and res.segment == "retail_payment"
    assert "risk_score=0.5000" in res.detail

    low = D.decide(maria.request, _case_snapshot(maria, facts), fraud(0.2), None, config)
    res = D.check_control_case(maria, low)
    assert not res.passed and res.decision == PA.CHALLENGE and res.detail.startswith("FAIL")

    andreas = cases["andreas_usual_supplier"]
    # Andreas is RETAIL (self-employed), materiality threshold 1000 EUR
    retail = base.model_copy(update={"customer_type": CustomerType.RETAIL, "amount_eur": andreas.request.amount,
                                     "payee_established": True})
    ok = D.check_control_case(andreas, D.decide(andreas.request, _case_snapshot(andreas, retail), fraud(0.01), None,
                                                config), config)
    assert ok.passed and ok.decision == PA.ALLOW and ok.expect_at_most == PA.ALLOW and ok.segment == "retail_payment"
    assert ok.threshold == 0.04  # the first action stricter than ALLOW is WARN from 0.04
    bad = D.check_control_case(andreas, D.decide(andreas.request, _case_snapshot(andreas, retail), fraud(0.2), None,
                                                 config))
    assert not bad.passed and bad.threshold is None  # without config the threshold is not shown

    new_iban = cases["andreas_new_iban"]
    assert new_iban.request.amount >= 1000
    retail = retail.model_copy(update={"amount_eur": new_iban.request.amount, "payee_established": False})
    res = D.check_control_case(new_iban, D.decide(new_iban.request, _case_snapshot(new_iban, retail), fraud(0.15),
                                                  None, config), config)
    assert res.passed and res.decision == PA.CHALLENGE and res.threshold == 0.12
    assert "threshold >= 0.1200" in res.detail
    # Below the RETAIL materiality threshold the same case would stop at WARN
    small = retail.model_copy(update={"amount_eur": 999.0, "payee_mule_score": None, "payee_country_differs": False,
                                      "payee_institution_type": "BANK"})
    assert D.decide(new_iban.request, _case_snapshot(new_iban, small), fraud(0.9), None, config).decision.decision == PA.WARN

    andreas_rec = D.decide(andreas.request, _case_snapshot(andreas, retail), fraud(0.01), None, config)
    with pytest.raises(ValueError):
        D.check_control_case(maria, andreas_rec)


def test_log_decision(tmp_path: Path, config: DecisionConfig, log: list[DecisionRecord]) -> None:
    rec = by_pid(log, "pmt_0022")
    out = D.decide(rec.request, snap(rec), rec.fraud, rec.scam_type, config, now=NOW)
    assert D.log_decision(tmp_path, out) == 1
    back = read_decision_log(tmp_path)
    assert len(back) == 1 and back[0].decision == out.decision
    assert (tmp_path / "2026-11-27.jsonl").exists()


# ---------------------------------------------------------------------------
# Threshold fitting and simulation
# ---------------------------------------------------------------------------


def _history_table(tmp_path: Path, n: int = 2400, seed: int = 7) -> tuple[Path, pd.DataFrame]:
    """Payment table based on ft_0004: n rows, honest + fraud, in the window of the last third."""
    manifest, df = read_feature_table(FIX / "features" / "ft_0004")
    rng = np.random.default_rng(seed)
    base = df.iloc[rng.integers(0, len(df), n)].reset_index(drop=True).copy()
    base["payment_id"] = [f"h_{i:05d}" for i in range(n)]
    start = datetime(2026, 8, 1, tzinfo=timezone.utc)
    base["as_of"] = pd.to_datetime([start + timedelta(hours=float(h)) for h in rng.uniform(0, 90 * 24, n)], utc=True)
    is_fraud = rng.random(n) < 0.1
    base["label"] = np.where(is_fraud, "FRAUD", "HONEST")
    base["scam_type"] = None
    base["fact_is_own_account"] = False
    base["fact_payee_on_watchlist"] = False
    base["fact_customer_type"] = rng.choice(["RETAIL", "RETAIL", "SME"], n)
    base["fact_protection_mode"] = "STANDARD"
    base["fact_payee_institution_type"] = "BANK"
    base["fact_payee_country_differs"] = False
    base["fact_payee_mule_score"] = None
    # a third of the payments are small: the materiality cap sends them to WARN
    base["fact_amount_eur"] = np.where(rng.random(n) < 0.33, 200.0, 20000.0)
    m = manifest.model_copy(update={"feature_table_id": "ft_0100", "rows": n})
    out = tmp_path / "ft_0100"
    write_feature_table(out, base[m.columns], m)
    scores = pd.DataFrame({
        "payment_id": base["payment_id"],
        "probability": np.where(is_fraud, rng.uniform(0.3, 1.0, n), rng.beta(1, 8, n)),
    })
    return out, scores


def test_fit_thresholds_respects_budgets(tmp_path: Path, config: DecisionConfig) -> None:
    table, scores = _history_table(tmp_path)
    new_models = ModelVersions(fraud="fraud-0002", scam_type="scam_type-0002", mule="mule-0002")
    cfg = D.fit_thresholds(table, scores, config, models=new_models, version="dc-0002", now=NOW)
    assert cfg.status == ConfigStatus.DRAFT and cfg.version == "dc-0002" and cfg.based_on == "dc-0001"
    assert cfg.models == new_models and cfg.created_at == NOW
    assert cfg.fit_report is not None and cfg.fit_report.feature_table_id == "ft_0100"
    by_seg = {s.segment: s for s in cfg.fit_report.segments}
    # retail_payment is fitted on its own; sme_payment is small (≈260 payments) — thresholds of the common
    # fit over all segments; retail_enhanced is empty — the common RETAIL fit
    assert {s.segment: s.threshold_source for s in cfg.fit_report.segments} == {
        "retail_payment": "segment", "sme_payment": "all", "retail_enhanced": "customer_type"}
    for seg in cfg.segments:
        mins = {t.action: t.min for t in seg.thresholds}
        assert mins[PA.HOLD] > mins[PA.COOLING_OFF] > mins[PA.CHALLENGE] > mins[PA.WARN] > 0
        assert mins[PA.WARN] == pytest.approx(mins[PA.CHALLENGE] / 2, abs=1e-6)
        fit = by_seg[seg.name]
        if fit.threshold_source != "segment":
            continue  # the budget is met on the whole set, not necessarily on a small segment
        assert fit.challenge_or_above_share <= seg.budgets.challenge_or_above + 1e-12
        assert fit.cooling_off_or_above_share <= seg.budgets.cooling_off_or_above + 1e-12
        assert fit.hold_per_day <= seg.budgets.hold_cases_per_day + 1e-12
    # the budget is used almost entirely: the «share after rules» rule, not just a quantile
    retail = by_seg["retail_payment"]
    assert retail.honest_payments > 50
    assert retail.challenge_or_above_share > 0
    # simulate of the same configuration gives the same report
    sim = D.simulate(table, scores, cfg)
    assert [s.model_dump() for s in sim.segments] == [s.model_dump() for s in cfg.fit_report.segments]
    assert sum(s.saved_eur or 0 for s in sim.segments) > 0
    # the original configuration did not change
    assert config.version == "dc-0001" and config.segments[0].thresholds[0].min == 0.62


def test_fit_counts_final_decisions_after_rules(tmp_path: Path, config: DecisionConfig) -> None:
    """Small payments with a high score stop at WARN and do not spend the CHALLENGE budget."""
    table, scores = _history_table(tmp_path)
    cfg = D.fit_thresholds(table, scores, config, models=MODELS, version="dc-0002", now=NOW)
    _, df = read_feature_table(table)
    df = df.merge(scores, on="payment_id")
    seg = next(s for s in cfg.segments if s.name == "retail_payment")
    t_ch = next(t.min for t in seg.thresholds if t.action == PA.CHALLENGE)
    as_of = pd.to_datetime(df["as_of"], utc=True)
    window = df[(as_of >= as_of.max() - (as_of.max() - as_of.min()) / 3) & (df["label"] == "HONEST")
                & (df["fact_customer_type"] == "RETAIL")]
    raw_share = (window["probability"] >= t_ch).mean()
    assert raw_share > seg.budgets.challenge_or_above  # without the cap the budget would be exceeded
    small_above = window[(window["fact_amount_eur"] < 1000) & (window["probability"] >= t_ch)]
    assert len(small_above) > 0


def test_fit_keeps_base_thresholds_when_no_history(tmp_path: Path, config: DecisionConfig) -> None:
    empty = pd.DataFrame({"payment_id": pd.Series([], dtype=str), "probability": pd.Series([], dtype=float)})
    cfg = D.fit_thresholds(FIX / "features" / "ft_0004", empty, config, models=MODELS, version="dc-0002", now=NOW)
    keep = (PA.HOLD, PA.COOLING_OFF, PA.CHALLENGE)
    for new, old in zip(cfg.segments, config.segments):
        assert [t for t in new.thresholds if t.action in keep] == [t for t in old.thresholds if t.action in keep]
        assert next(t.min for t in new.thresholds if t.action == PA.WARN) == 0.06  # half of CHALLENGE
    with pytest.raises(ContractMismatch):
        D.fit_thresholds(FIX / "features" / "ft_0004", pd.DataFrame({"x": [1]}), config, models=MODELS,
                         version="dc-0002")
    with pytest.raises(ContractMismatch):
        D.simulate(FIX / "features" / "ft_0002", empty, config)  # accounts table


def test_simulate_on_fixture_table(config: DecisionConfig) -> None:
    _, df = read_feature_table(FIX / "features" / "ft_0004")
    scores = pd.DataFrame({"payment_id": df["payment_id"], "probability": np.linspace(0, 1, len(df))})
    rep = D.simulate(FIX / "features" / "ft_0004", scores, config)
    assert [s.segment for s in rep.segments] == ["retail_enhanced", "sme_payment", "retail_payment"]
    assert rep.feature_table_id == "ft_0004"
    detailed = {s.segment: s for s in D.simulate_detailed(FIX / "features" / "ft_0004", scores, config)}
    total = sum(sum(s.action_counts.values()) for s in detailed.values())
    assert total == sum(s.payments for s in detailed.values()) > 0
    for s in rep.segments:
        assert s.saved_eur == detailed[s.segment].saved_eur


def test_fit_reports_unreachable_budget_for_scores_at_one(tmp_path: Path, config: DecisionConfig) -> None:
    """Decision review #2: 5% of honest payments with a score of exactly 1.0, CHALLENGE+ budget 2% —
    the fit returned threshold 1.0 as «fitted to the budget», while the actual share stayed 5%."""
    table, scores = _history_table(tmp_path, n=1000, seed=11)
    manifest, df = read_feature_table(table)
    df["label"] = "HONEST"
    df["fact_customer_type"] = "RETAIL"
    df["fact_amount_eur"] = 20000.0
    write_feature_table(table, df[manifest.columns], manifest)
    rng = np.random.default_rng(3)
    prob = rng.beta(1, 8, len(df))
    prob[: len(df) // 20] = 1.0
    scores = pd.DataFrame({"payment_id": df["payment_id"], "probability": prob})
    cfg = D.fit_thresholds(table, scores, config, models=MODELS, version="dc-0002", now=NOW)
    retail = next(s for s in cfg.fit_report.segments if s.segment == "retail_payment")
    seg = next(s for s in cfg.segments if s.name == "retail_payment")
    assert retail.challenge_or_above_share > seg.budgets.challenge_or_above
    assert "challenge_or_above" in retail.unreachable_budgets
    assert "cooling_off_or_above" in retail.unreachable_budgets
    assert any("retail_payment" in w and "challenge_or_above" in w and "unreachable" in w
               for w in cfg.fit_report.warnings)
    # in the normal case there are no warnings
    table2, scores2 = _history_table(tmp_path / "ok")
    ok = D.fit_thresholds(table2, scores2, config, models=MODELS, version="dc-0003", now=NOW)
    own = [s for s in ok.fit_report.segments if s.threshold_source == "segment"]
    assert own and all(not s.unreachable_budgets for s in own)
    # warnings only about small segments (sme_payment, empty retail_enhanced): common thresholds and
    # exceeding their budgets on the common thresholds are not «unreachable»
    assert ok.fit_report.warnings and not any("unreachable" in w for w in ok.fit_report.warnings)
    assert not any(w.startswith("segment retail_payment") for w in ok.fit_report.warnings)


def _no_reasons(p: float) -> Prediction:
    return fraud(p).model_copy(update={"reasons": []})


def test_stopped_payment_always_has_a_reason(config: DecisionConfig, log: list[DecisionRecord]) -> None:
    """High risk without a specific reason (the contributors' reason conditions are not met) gave empty reasons:
    the customer was stopped without an explanation. Now — the generic UNUSUAL_COMBINATION, and only in this case."""
    rec = by_pid(log, "pmt_0022")
    out = D.decide(rec.request, snap(rec), _no_reasons(rec.fraud.probability), rec.scam_type, config, now=NOW)
    assert out.decision.decision == PA.COOLING_OFF
    [r] = out.decision.reasons
    assert r.code == ReasonCode.UNUSUAL_COMBINATION and r.text and r.weight == 0.0
    # a specific reason is present — no generic one
    with_specific = D.decide(rec.request, snap(rec), fraud(0.99), rec.scam_type, config, now=NOW)
    assert ReasonCode.UNUSUAL_COMBINATION not in [r.code for r in with_specific.decision.reasons]
    # ALLOW — no reasons, as before
    low_rec = next(r for r in log if r.decision.decision == PA.ALLOW and not r.facts.is_own_account)
    low = D.decide(low_rec.request, snap(low_rec), _no_reasons(low_rec.fraud.probability), low_rec.scam_type,
                   config, now=NOW)
    assert low.decision.decision == PA.ALLOW and low.decision.reasons == []
    # an alarming answer — the specific reason CUSTOMER_ANSWER displaces the generic one
    ans = D.apply_challenge_answers(out, [answer("called_by", "bank_police_support")], config, now=NOW)
    assert [r.code for r in ans.decision.reasons] == [ReasonCode.CUSTOMER_ANSWER]
