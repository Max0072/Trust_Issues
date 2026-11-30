"""The datalab.synth synthetic world on 250 customers: schemas, invariants, determinism, fraud schemes, leaks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datalab.synth import ENTITIES, generate, make_params
from datalab.synth.params import PROFILES
from datalab.synth.refdata import iban_valid
from ti.contracts import DEMO_PERSONAS
from ti.contracts.artifacts import read_control_cases
from ti.contracts.entities import ENTITY_SPECS, iban_bank_code, read_entity

N = 250
SEED = 7
SCHEMES = ("SAFE_ACCOUNT", "INVESTMENT", "ROMANCE", "INVOICE", "PURCHASE", "OTHER")
# on a small world we raise the case rate so that every scheme is sure to appear
DENSE = {f"fraud.schemes.{s}.min_cases_per_1000": 40.0 for s in SCHEMES}
FINDINGS = Path(__file__).resolve().parents[2] / "calibration" / "findings.json"


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("synth") / "w"
    generate(out, customers=N, seed=SEED, params=DENSE)
    return out


@pytest.fixture(scope="module")
def t(world: Path) -> dict[str, pd.DataFrame]:
    return {e: read_entity(world / f"{e}.parquet", e, stored=False).to_pandas() for e in ENTITIES}


def _digest(d: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def test_files_and_schemas(world: Path, t: dict[str, pd.DataFrame]) -> None:
    for e in ENTITIES:
        assert (world / f"{e}.parquet").exists()
        assert len(t[e]) > 0, e
    read_control_cases(world / "control_cases.json")
    rep = json.loads((world / "generator_report.json").read_text(encoding="utf-8"))
    assert rep["rows"] == {e: len(t[e]) for e in ENTITIES}
    assert rep["assumptions"], "assumptions must be in the report"


def test_keys_unique_and_references(t: dict[str, pd.DataFrame]) -> None:
    for e in ENTITIES:
        spec = ENTITY_SPECS[e]
        if spec.key and all(k in t[e] for k in spec.key):
            assert not t[e].duplicated(list(spec.key)).any(), e
        for col, (ref_e, ref_c) in spec.references.items():
            vals = t[e][col].dropna()
            assert vals.isin(set(t[ref_e][ref_c])).all(), f"{e}.{col} → {ref_e}.{ref_c}"
    lab = t["labels"]
    pay_ids, acc_ids = set(t["payments"].payment_id), set(t["accounts"].account_id)
    assert lab[lab.subject_type == "PAYMENT"].subject_id.isin(pay_ids).all()
    assert lab[lab.subject_type == "ACCOUNT"].subject_id.isin(acc_ids).all()


def test_invariants(t: dict[str, pd.DataFrame]) -> None:
    for e in ENTITIES:
        df = t[e]
        assert (df.known_at >= df.event_time).all(), e
    tx = t["transactions"]
    assert (tx.balance_after.dropna() >= -1e-6).all()
    assert (tx.currency == "EUR").all()
    assert (t["accounts"].balance >= -1e-6).all()
    # the world's accounts are CY, bank code 002, check digits correct
    ibans = t["accounts"].iban
    assert ibans.map(iban_valid).all()
    assert ibans.str.startswith("CY").all() and (ibans.map(iban_bank_code) == "CY:002").all()
    assert t["payments"].creditor_iban.map(iban_valid).all()
    assert t["payees"].iban.map(iban_valid).all()
    # HONEST is not written: the service sets it on maturity
    assert "HONEST" not in set(t["labels"].label)
    # the label becomes known after the event
    lab = t["labels"]
    assert (lab.known_at > lab.event_time).all()


def test_demo_personas(t: dict[str, pd.DataFrame], world: Path) -> None:
    cust = t["customers"].set_index("customer_id")
    for p in DEMO_PERSONAS.values():
        assert p.customer_id in cust.index
        assert p.account_id in set(t["accounts"].account_id)
    andreas = cust.loc[DEMO_PERSONAS["andreas"].customer_id]
    assert andreas.customer_type == "RETAIL" and andreas.employment_status == "SELF_EMPLOYED"
    assert {c.case_id for c in read_control_cases(world / "control_cases.json").cases} >= {
        "maria_safe_account", "andreas_usual_supplier", "andreas_new_iban"}


def test_all_schemes_and_mules(t: dict[str, pd.DataFrame], world: Path) -> None:
    rep = json.loads((world / "generator_report.json").read_text(encoding="utf-8"))
    for s in SCHEMES:
        assert rep["cases_by_scheme"][s]["payments_executed"] > 0, s
    assert set(t["labels"].scam_type.dropna()) >= set(SCHEMES)
    assert rep["mules"]["with_victim_inflows"] > 0
    lab = set(t["labels"].label)
    assert {"FRAUD", "MULE", "NOT_MULE", "FRAUD_OTHER"} <= lab
    # some cases have no complaint → no labels
    assert sum(rep["cases_by_scheme"][s].get("cases_no_complaint", 0) for s in SCHEMES) > 0
    # BoC mules receive money both from BoC customers and from outside
    assert sum(rep["cases_by_scheme"][s]["to_boc_mule_payments"] for s in SCHEMES) > 0
    assert rep["world"]["executed_ops_by_process"].get("mule_ext_in", 0) > 0


def test_ids_and_order_do_not_encode_label(t: dict[str, pd.DataFrame]) -> None:
    pay = t["payments"]
    fraud_ids = set(t["labels"].query("subject_type == 'PAYMENT' and label == 'FRAUD'").subject_id)
    is_fraud = pay.payment_id.isin(fraud_ids)
    assert is_fraud.sum() >= 10
    # all ids have the same length and alphabet
    assert pay.payment_id.str.len().nunique() == 1
    # the id's rank among all ids and the row position do not differ for fraud (≈ uniform)
    rank = pay.payment_id.rank(pct=True)
    assert 0.3 < rank[is_fraud].mean() < 0.7
    order = pd.Series(np.arange(len(pay)) / len(pay), index=pay.index)
    by_time = pay.event_time.rank(pct=True)
    assert abs(order[is_fraud].mean() - by_time[is_fraud].mean()) < 0.05
    # demo persona ids are fixed by the contract (DEMO_PERSONAS), so they are not checked
    demo = {p.account_id for p in DEMO_PERSONAS.values()} | {"acc_maria_sav"}
    acc = t["accounts"][~t["accounts"].account_id.isin(demo)]
    mule_ids = set(t["labels"].query("label == 'MULE'").subject_id)
    assert acc.account_id.str.len().nunique() == 1
    assert 0.1 < acc.account_id.rank(pct=True)[acc.account_id.isin(mule_ids)].mean() < 0.9
    # the true transaction label is not among the service's features, but matches the ground truth
    fl = set(t["transactions"].fraud_label.dropna())
    assert "LEGIT" in fl and {f"FRAUD_{s}" for s in SCHEMES[:4]} <= fl


def test_signals_probabilistic(t: dict[str, pd.DataFrame]) -> None:
    pay, ses = t["payments"], t["sessions"].set_index("session_id")
    fraud_ids = set(t["labels"].query("subject_type == 'PAYMENT' and label == 'FRAUD'").subject_id)
    p = pay.join(ses[["on_active_call", "payee_added_in_session"]], on="session_id")
    honest = p[~p.payment_id.isin(fraud_ids)]
    fraud = p[p.payment_id.isin(fraud_ids)]
    # the SDK signal is not everywhere: null on some sessions
    assert ses.on_active_call.isna().any() and ses.on_active_call.notna().any()
    # honest payments also have a call and a new payee in the session
    assert (honest.on_active_call == True).sum() > 0  # noqa: E712
    assert (honest.payee_added_in_session == True).sum() > 0  # noqa: E712
    # and fraud does not always have the signal either
    assert (fraud.on_active_call == True).mean() < 0.9  # noqa: E712


def test_deterministic(world: Path, tmp_path: Path) -> None:
    out = tmp_path / "again"
    generate(out, customers=N, seed=SEED, params=DENSE)
    assert _digest(out) == _digest(world)


def test_seed_changes_world(world: Path, tmp_path: Path) -> None:
    out = tmp_path / "other"
    generate(out, customers=N, seed=SEED + 1, params=DENSE)
    assert _digest(out)["payments.parquet"] != _digest(world)["payments.parquet"]


def test_params_override_and_profiles(tmp_path: Path) -> None:
    assert {"base"} < set(PROFILES) and len(PROFILES) >= 3
    p = make_params("base", {"sdk.app_sdk_share": 0.1, "fraud": {"schemes": {"OTHER": {"min_cases_per_1000": 1.0}}}})
    assert p.sdk.app_sdk_share == 0.1 and p.fraud.schemes["OTHER"].min_cases_per_1000 == 1.0
    reps = {}
    for prof in PROFILES:
        out = tmp_path / prof
        generate(out, customers=200, seed=3, profile=prof)
        reps[prof] = json.loads((out / "generator_report.json").read_text(encoding="utf-8"))
    sig = {k: json.dumps([r["assumptions"], r["persona_counts"], r["cases_by_scheme"]], sort_keys=True)
           for k, r in reps.items()}
    assert len(set(sig.values())) == len(sig), "profiles must produce different worlds"
    base = reps["base"]
    for prof, r in reps.items():
        if prof != "base":
            assert r["cases_by_scheme"] != base["cases_by_scheme"] or r["persona_counts"] != base["persona_counts"], prof


# --- calibration ----------------------------------------------------------------------


def _srcs(rep: object) -> list[str]:
    """All "where from" notes from the report (assumptions) and the bank reference data."""
    out: list[str] = []
    if isinstance(rep, dict):
        for k, v in rep.items():
            if k == "src" and isinstance(v, str):
                out.append(v)
            elif k == "src" and isinstance(v, dict):
                out += [x for x in v.values() if isinstance(x, str)]
            else:
                out += _srcs(v)
    elif isinstance(rep, list):
        for v in rep:
            out += _srcs(v)
    return out


def test_sources_cite_existing_findings(world: Path) -> None:
    """Every findings key referenced by a parameter exists; every parameter has a note."""
    import re

    keys = {f["key"] for f in json.loads(FINDINGS.read_text(encoding="utf-8"))["findings"]}
    rep = json.loads((world / "generator_report.json").read_text(encoding="utf-8"))
    srcs = _srcs(rep["assumptions"])
    assert len(srcs) > 80
    cited = set()
    for s in srcs:
        for m in re.findall(r"\b((?:cy|eea|ea|eu|uk|nl|lu|ie|boc|ref)\.[a-z0-9_]+(?:\.[a-z0-9_]+)+)", s):
            cited.add(m)
    missing = sorted(c for c in cited if c not in keys)
    assert not missing, missing
    assert len(cited) >= 40, "calibration must cite facts"
    # every simple parameter has a provenance: fact, borrowed, computed, data-spec, assumption, INFLATED
    kinds = ("fact", "borrowed", "computed", "data-spec", "assumption", "INFLATED", "profile", "placeholder", "models-and-features",
             "VoP", "SEPA", "names", "directory", "scenario")
    for s in srcs:
        assert any(k in s for k in kinds), s


def test_calibration_report_and_inflation(world: Path) -> None:
    rep = json.loads((world / "generator_report.json").read_text(encoding="utf-8"))
    cc = rep["calibration_check"]
    assert cc["world"]["fraud_rate_by_count"] > 0 and cc["fraud_rate_inflation_vs_eea"] > 10
    for s in SCHEMES:
        assert cc["schemes"][s]["share_by_count_uk"] > 0
    infl = {x["param"] for x in rep["intentional_inflation"]}
    assert "fraud.cases_per_1000_customers" in infl and "mules.share_of_customers" in infl
    # the per-scheme floor in DENSE (40 per 1000) is above the natural rate for all schemes except PURCHASE (~71)
    assert all(f"fraud.schemes.{s}.min_cases_per_1000" in infl for s in SCHEMES if s != "PURCHASE")
    assert "fraud.schemes.PURCHASE.min_cases_per_1000" not in infl


def test_scheme_rates_floor() -> None:
    from datalab.synth.params import scheme_rates

    p = make_params("base")
    r = scheme_rates(p.fraud)
    tot = sum(s.share_of_cases for s in p.fraud.schemes.values())
    for k, s in p.fraud.schemes.items():
        assert r[k] == pytest.approx(max(p.fraud.cases_per_1000_customers * s.share_of_cases / tot, s.min_cases_per_1000))
    # PURCHASE is the most frequent scheme by count, as in UK Finance
    assert max(r, key=r.get) == "PURCHASE"


def test_calibrated_values() -> None:
    p = make_params("base")
    assert p.honest.instant_share == pytest.approx(0.32)
    assert p.honest.vop_business["CLOSE_MATCH"] > p.honest.vop_retail["CLOSE_MATCH"] >= 0.04
    assert sum(p.mules.tenure_shares.values()) == pytest.approx(1.0, abs=1e-6)
    assert p.mules.tenure_shares["old_2y_plus"] == pytest.approx(0.454)
    assert sum(p.mules.age_band_shares.values()) == pytest.approx(0.963, abs=1e-3)
    ro = p.fraud.schemes["ROMANCE"]
    assert ro.payments[0] <= 10 <= ro.payments[1] and ro.span_days[0] <= 62 <= ro.span_days[1]
    banks = {b["code"]: b for b in p.refdata.banks}
    assert banks["CY:002"]["bic"] == "BCYPCY2N" and banks["CY:005"]["name"] == "Eurobank Limited"
    assert banks["LT:32500"]["name"].startswith("Revolut") and banks["LT:35000"]["type"] == "EMI"


def test_mule_scenarios_and_ages(t: dict[str, pd.DataFrame], world: Path) -> None:
    rep = json.loads((world / "generator_report.json").read_text(encoding="utf-8"))
    sc = rep["mules"]["by_scenario"]
    assert sc.get("new_account", 0) > 0 and sc.get("old_2y_plus", 0) > 0
    # old recruited accounts really are old at the time of recruitment
    acc = t["accounts"].set_index("account_id")
    mule = t["labels"].query("label == 'MULE'")
    age_days = (mule.event_time.dt.tz_convert(None).values - pd.to_datetime(acc.loc[mule.subject_id, "opened_at"]).values)
    age_days = age_days / np.timedelta64(1, "D")
    assert (age_days > 730).any() and (age_days < 90).any()
    # mules are not only students: there are customers older than 25
    cust = t["customers"].set_index("customer_id")
    ages = cust.loc[acc.loc[mule.subject_id, "customer_id"], "age"]
    assert (ages > 25).any()


def test_honest_vop_is_per_pair(t: dict[str, pd.DataFrame]) -> None:
    """An honest VoP result is a property of the customer–payee pair: repeats give the same result."""
    pay = t["payments"]
    fraud_ids = set(t["labels"].query("label in ('FRAUD', 'FRAUD_OTHER', 'PROBABLE_FRAUD')").subject_id)
    h = pay[~pay.payment_id.isin(fraud_ids)]
    g = h.groupby(["customer_id", "creditor_iban"]).vop_result.nunique()
    assert (g <= 1).mean() > 0.97
    mm = h.vop_result.isin(["CLOSE_MATCH", "NO_MATCH"]).mean()
    assert 0.03 < mm < 0.35


def test_shift_profiles_direction() -> None:
    """A shift is a deviation from the base in a plausible direction, not a breakage."""
    from datalab.synth.params import scheme_rates

    base = make_params("base")
    sch = make_params("shift_schemes")
    dem = make_params("shift_demography")
    comb = make_params("shift_combined")
    rb, rs = scheme_rates(base.fraud), scheme_rates(sch.fraud)
    tb, ts = sum(rb.values()), sum(rs.values())
    assert rs["PURCHASE"] / ts < rb["PURCHASE"] / tb  # fewer purchases paid by transfer
    assert rs["INVESTMENT"] / ts > rb["INVESTMENT"] / tb
    assert sch.mules.tenure_shares["old_2y_plus"] > base.mules.tenure_shares["old_2y_plus"]
    assert sch.bank_score.available_share == 0.0 and sch.fraud.weak_signal_scale < 1.0
    assert dem.population.persona_shares["pensioner"] > base.population.persona_shares["pensioner"]
    assert dem.population.digital_share_by_age["65-74"] > base.population.digital_share_by_age["65-74"]
    assert dem.honest.vop_retail["CLOSE_MATCH"] > base.honest.vop_retail["CLOSE_MATCH"]
    # the shift does not break the world: shares are shares, the sum of weights > 0
    for p in (sch, dem, comb):
        assert all(0 <= v <= 1 for v in p.population.digital_share_by_age.values())
        assert sum(p.mules.tenure_shares.values()) == pytest.approx(1.0, abs=1e-6)
        assert sum(scheme_rates(p.fraud).values()) > 0
    assert comb.fraud.weak_signal_scale == sch.fraud.weak_signal_scale
    assert comb.population.persona_shares == dem.population.persona_shares


def test_control_cases_consistent_with_world(t: dict[str, pd.DataFrame], world: Path) -> None:
    """Control requests stay within the world's distribution: Maria has 48,000 on her current account."""
    cc = {c.case_id: c.request for c in read_control_cases(world / "control_cases.json").cases}
    tx = t["transactions"]
    req = cc["maria_safe_account"]
    last = tx[tx.account_id == req.debtor_account_id].sort_values("booking_datetime").iloc[-1]
    assert last.balance_after >= req.amount
    assert last.category == "OWN_TRANSFER"


def test_bank_score_sometimes_missing(t: dict[str, pd.DataFrame]) -> None:
    """The bank score is an optional field: training must have gaps for both honest and fraud."""
    na = t["payments"].bank_fraud_score.isna().mean()
    assert 0.15 < na < 0.6


def test_not_mule_tenure_like_mules(t: dict[str, pd.DataFrame]) -> None:
    """Closed alerts (NOT_MULE) are not "old accounts versus new": tenure and business share are close to the mules'."""
    lab = t["labels"]
    acc = t["accounts"].set_index("account_id")
    out = {}
    for name in ("MULE", "NOT_MULE"):
        ids = lab[lab.label == name].drop_duplicates("subject_id", keep="last")
        a = acc.loc[ids.subject_id]
        age = (pd.to_datetime(ids.known_at, utc=True).to_numpy() - pd.to_datetime(a.opened_at, utc=True).to_numpy()) / np.timedelta64(365, "D")
        out[name] = (float(np.median(age)), float((a.account_type == "BUSINESS").mean()))
    assert out["NOT_MULE"][0] < 3 * max(out["MULE"][0], 0.5)
    assert out["NOT_MULE"][1] < 0.15


def test_own_accounts_are_payees(t: dict[str, pd.DataFrame]) -> None:
    """Transfers to oneself go to a payee with is_own_account: "no payee record" does not mean "honest"."""
    pay, acc, pye = t["payments"], t["accounts"], t["payees"]
    own = pay.merge(acc[["iban", "customer_id"]].rename(columns={"iban": "creditor_iban", "customer_id": "cc"}), on="creditor_iban")
    own = own[own.cc == own.customer_id]
    assert len(own) and pye.is_own_account.any()
    keys = set(zip(pye[pye.is_own_account].customer_id, pye[pye.is_own_account].iban))
    assert all((c, i) in keys for c, i in zip(own.customer_id, own.creditor_iban))


def test_payments_without_payee_record(t: dict[str, pd.DataFrame]) -> None:
    """Some customer–IBAN pairs pay without a payees record (the IBAN typed in a one-off transfer): both first and
    repeat payments. In comparable shares for honest and fraudulent ones, otherwise the model would learn a
    missing record as the label (previously all pairs had records: a missing one meant "just added")."""
    pay, acc, pye, lab = t["payments"], t["accounts"], t["payees"], t["labels"]
    own = set(zip(acc.customer_id, acc.iban))
    p = pay[[(c, i) not in own for c, i in zip(pay.customer_id, pay.creditor_iban)]].sort_values("requested_at")
    keys = set(zip(pye.customer_id, pye.iban))
    p = p.assign(has_record=[(c, i) in keys for c, i in zip(p.customer_id, p.creditor_iban)],
                 nth=p.groupby(["customer_id", "creditor_iban"]).cumcount())
    fraud_ids = set(lab[(lab.subject_type == "PAYMENT") & (lab.label == "FRAUD")].subject_id)
    p = p.assign(fraud=p.payment_id.isin(fraud_ids))
    honest, fraud = p[~p.fraud], p[p.fraud]
    assert ((honest.nth == 0) & ~honest.has_record).sum() > 0  # first payment to a typed IBAN
    assert ((honest.nth >= 1) & ~honest.has_record).sum() > 0  # repeat payment without a record
    assert (~fraud.has_record).sum() > 0
    h_pairs = honest[honest.nth == 0]
    f_pairs = fraud[fraud.nth == 0]
    assert 0.1 < (~h_pairs.has_record).mean() < 0.5
    assert 0.1 < (~f_pairs.has_record).mean() < 0.6
