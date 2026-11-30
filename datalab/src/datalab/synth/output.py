"""Labels, control cases and the generator report."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pyarrow as pa

from ti.contracts import ControlCase, ControlCaseSet, DEMO_PERSONAS, PaymentRequest, SessionInfo

from datalab.synth.core import CT, DAY, HOUR, MIN, PROCS, SCHEMES, stream
from datalab.synth.devices import Devices
from datalab.synth.execute import CANCELLED, DROPPED, EXECUTED, Executed, _ts, table
from datalab.synth.fraud import Case, MulePlan, mule_weights
from datalab.synth.population import World


def _utc(sec: float) -> datetime:
    return datetime.fromtimestamp(int(sec), tz=timezone.utc)


def mule_after_mask(w: World, ex: Executed, plan: MulePlan) -> np.ndarray:
    """Outgoing orders of a mule account after recruitment (data-spec: labelled FRAUD_OTHER)."""
    f = ex.f
    out = np.zeros(len(f["t"]), bool)
    if len(plan.acc) == 0:
        return out
    a0 = np.full(len(w.aid), np.inf)
    a0[plan.acc] = plan.a0
    det = np.full(len(w.aid), np.inf)
    det[plan.acc] = plan.detect_t
    s = np.maximum(f["src"], 0)
    out = (f["src"] >= 0) & (f["t"] >= a0[s]) & (f["t"] < det[s]) & (ex.status == EXECUTED) & f["digital"]
    return out


def build_labels(w: World, ex: Executed, plan: MulePlan, cases: list[Case]) -> tuple[pa.Table, dict[str, Any]]:
    rng = stream(w.seed, "labels")
    hp = w.params.honest
    mp = w.params.mules
    f = ex.f
    t1 = w.t1 - 1  # label known_at is strictly inside the period
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"cases": {}, "mules": {}}
    is_fraud_op = f["proc"] == PROCS.index("fraud")
    case_col = f["case"]
    by_case: dict[int, np.ndarray] = {}
    for i in np.flatnonzero(is_fraud_op & (ex.status != DROPPED)):
        by_case.setdefault(int(case_col[i]), []).append(i)  # type: ignore[arg-type]
    per_scheme: dict[str, Counter] = {s: Counter() for s in SCHEMES}
    for c in cases:
        idx = np.array(by_case.get(c.case_no, []), np.int64)
        st = per_scheme[c.scheme]
        if len(idx) == 0:
            st["cases_without_payments"] += 1
            continue
        executed = idx[ex.status[idx] == EXECUTED]
        cancelled = idx[ex.status[idx] == CANCELLED]
        st["cases"] += 1
        st["payments_attempted"] += len(idx)
        st["payments_executed"] += len(executed)
        st["payments_rejected_no_funds"] += int((ex.status[idx] == 0).sum())
        st["payments_cancelled_by_victim"] += len(cancelled)
        st["amount_eur_executed"] += float(ex.amount[executed].sum())
        st["to_boc_mule_payments"] += int((f["mule_idx"][executed] >= 0).sum())
        for i in cancelled:
            ka = ex.req_t[i] + rng.uniform(1 * HOUR, 2 * DAY)
            if ka <= t1:
                rows.append(dict(subject_type="PAYMENT", subject_id=ex.payment_id[i], label="PROBABLE_FRAUD", scam_type=c.scheme,
                                 case_id=c.case_id, source="CUSTOMER_COMPLAINT", event_time=ex.req_t[i], known_at=ka))
                st["probable_fraud_labels"] += 1
        if len(executed) == 0:
            continue
        if c.no_complaint:
            st["cases_no_complaint"] += 1
            continue
        known = float(ex.req_t[executed].max() + (c.delay_days + c.analyst_lag_days) * DAY)
        if known > t1:
            st["cases_complaint_after_period"] += 1
            continue
        st["cases_labelled"] += 1
        st["fraud_labels"] += len(executed)
        st["amount_eur_labelled"] += float(ex.amount[executed].sum())
        for i in executed:
            rows.append(dict(subject_type="PAYMENT", subject_id=ex.payment_id[i], label="FRAUD", scam_type=c.scheme,
                             case_id=c.case_id, source="ANALYST", event_time=ex.req_t[i], known_at=known))
    stats["cases"] = {s: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in per_scheme[s].items()} for s in SCHEMES}

    # mules: MULE, and FRAUD_OTHER on cash-outs after recruitment
    mule_after = mule_after_mask(w, ex, plan)
    ex.mule_after = mule_after
    mule_known = plan.detect_t + plan.review_lag if len(plan.acc) else np.zeros(0)
    acc_to_m = {int(a): m for m, a in enumerate(plan.acc)}
    n_mule_lab = n_other = 0
    inflow_m = Counter(int(x) for x in f["mule_idx"][(ex.status == EXECUTED) & (f["dst"] >= 0) & (f["mule_idx"] >= 0)
                                                  & ~f["mule_out"]])
    for m in range(len(plan.acc)):
        if mule_known[m] <= t1:
            rows.append(dict(subject_type="ACCOUNT", subject_id=w.aid[int(plan.acc[m])], label="MULE", scam_type=None,
                             case_id=None, source="AML" if plan.by_aml[m] else "ANALYST", event_time=float(plan.a0[m]),
                             known_at=float(mule_known[m])))
            n_mule_lab += 1
    for i in np.flatnonzero(mule_after):
        m = acc_to_m[int(f["src"][i])]
        if mule_known[m] <= t1 and ex.payment_id[i] is not None:
            rows.append(dict(subject_type="PAYMENT", subject_id=ex.payment_id[i], label="FRAUD_OTHER", scam_type=None,
                             case_id=None, source="AML", event_time=ex.req_t[i], known_at=float(mule_known[m])))
            n_other += 1
    # NOT_MULE: closed AML alerts. The alert fires on the same kind of accounts that mules look like: the same mix
    # of personas, new accounts, many senders / tourism, so demographics alone do not give away the label.
    exe = ex.status == EXECUTED
    cred = exe & (f["dst"] >= 0) & (f["src"] < 0)
    senders = Counter()
    pairs = set(zip(f["dst"][cred].tolist(), f["src_party"][cred].tolist()))
    for a, _ in pairs:
        senders[a] += 1
    mule_accs = set(int(a) for a in plan.acc)
    demo_accs = {w.aid.index(DEMO_PERSONAS[k].account_id) for k in DEMO_PERSONAS}
    opened = np.asarray(w.acc_opened_t, np.int64)
    cand = np.array([a for a in range(len(w.aid)) if a not in mule_accs and a not in demo_accs
                     and w.acc_type[a] != "SAVINGS" and opened[a] + 30 * DAY < t1], np.int64)
    n_not = 0
    if len(cand):
        many = set(sorted(cand.tolist(), key=lambda a: (-senders.get(a, 0), a))[: max(1, len(cand) // 20)])
        cust_of = np.asarray(w.acc_cust, np.int64)[cand]
        base = mule_weights(w, cust_of)
        wt = base / max(float(base.mean()), 1e-12) + mp.not_mule_persona_floor
        # business accounts are never mules; alerts on them are rare, otherwise "SME" alone would give away the label
        wt *= np.where(np.array([w.acc_type[a] == "BUSINESS" for a in cand]), mp.not_mule_business_weight, 1.0)
        look = np.array([(a in many) or bool(w.tourism[w.acc_cust[a]]) for a in cand])
        wt *= np.where(look, mp.not_mule_lookalike_boost, 1.0)
        # the alert closing moment is chosen up front: account tenure is computed from it
        lo_c = np.maximum(opened[cand] + 30 * DAY, w.t0 + 30 * DAY).astype(float)
        ka_c = lo_c + rng.random(len(cand)) * (t1 - lo_c)
        # account tenure at alert time is like the mules' at the start of activity (otherwise tenure = label)
        if len(plan.acc):
            edges = np.array([90, 180, 365, 730, 1825, 3650], float) * DAY
            m_age = plan.a0 - opened[plan.acc]
            c_age = ka_c - opened[cand]
            mb = np.bincount(np.digitize(m_age, edges), minlength=len(edges) + 1) / len(m_age)
            cb_idx = np.digitize(c_age, edges)
            cb = np.bincount(cb_idx, weights=wt, minlength=len(edges) + 1) / wt.sum()
            wt *= np.where(cb[cb_idx] > 0, (mb[cb_idx] + mp.not_mule_tenure_floor) / np.maximum(cb[cb_idx], 1e-12), 0.0)
        k = min(len(cand), int(round(mp.not_mule_per_mule * len(plan.acc))), int((wt > 0).sum()))
        pos = rng.choice(len(cand), k, replace=False, p=wt / wt.sum()) if k else np.zeros(0, np.int64)
        for j in sorted(int(x) for x in pos):
            a = int(cand[j])
            ka = float(ka_c[j])
            et = float(max(opened[a], ka - rng.uniform(1, 10) * DAY))
            rows.append(dict(subject_type="ACCOUNT", subject_id=w.aid[a], label="NOT_MULE", scam_type=None, case_id=None,
                             source="AML", event_time=et, known_at=ka))
            n_not += 1
    # some mules were checked and cleared earlier: NOT_MULE before confirmation (MULE is in effect afterwards)
    n_dismissed = 0
    for m in range(len(plan.acc)):
        if rng.random() >= mp.mule_dismissed_before_share:
            continue
        a = int(plan.acc[m])
        hi = min(float(mule_known[m]), t1) - HOUR
        lo = max(float(opened[a]) + 2 * DAY, float(plan.a0[m]) - 20 * DAY, float(w.t0))
        if hi <= lo:
            continue
        ka = float(lo + rng.random() * (hi - lo))
        et = float(max(opened[a], ka - rng.uniform(0.5, 5) * DAY))
        rows.append(dict(subject_type="ACCOUNT", subject_id=w.aid[a], label="NOT_MULE", scam_type=None, case_id=None,
                         source="AML", event_time=et, known_at=ka))
        n_not += 1
        n_dismissed += 1
    stats["mules"] = {
        "planned": int(len(plan.acc)),
        "with_victim_inflows": int(sum(1 for m in range(len(plan.acc)) if inflow_m.get(m, 0) > 0)),
        "new_accounts": int(plan.new_account.sum()) if len(plan.acc) else 0,
        "by_scenario": {str(k): int(v) for k, v in zip(*np.unique(plan.scenario, return_counts=True))} if len(plan.acc) else {},
        "detected_by_scenario": ({str(k): int(((mule_known <= t1) & (plan.scenario == k)).sum()) for k in np.unique(plan.scenario)}
                                 if len(plan.acc) else {}),
        "age_bands": _age_bands(w, plan.cust),
        "detected_by_end": int((mule_known <= t1).sum()) if len(plan.acc) else 0,
        "detected_by_aml": int(((mule_known <= t1) & plan.by_aml).sum()) if len(plan.acc) else 0,
        "mule_labels": n_mule_lab, "fraud_other_labels": n_other, "not_mule_labels": n_not,
        "mules_dismissed_before_detection": n_dismissed,
        "victim_inflows_executed": int(sum(inflow_m.values())),
    }
    # honest payments with a complaint: DISPUTE and FALSE_CLAIM (not used in training)
    honest = exe & f["digital"] & (f["scheme"] < 0) & ~f["mule_out"] & ~mule_after & (ex.payment_id != None)  # noqa: E711
    mk = f["proc"] == (PROCS.index("marketplace") if "marketplace" in PROCS else -99)
    p_disp = np.where(mk, hp.dispute_share * 30, hp.dispute_share)
    u = rng.random(len(honest))
    disp = honest & (u < p_disp)
    fc = honest & ~disp & (u > 1 - hp.false_claim_share)
    for i in np.flatnonzero(disp | fc):
        ka = float(ex.req_t[i] + rng.uniform(3, 40) * DAY)
        if ka <= t1:
            rows.append(dict(subject_type="PAYMENT", subject_id=ex.payment_id[i], label="DISPUTE" if disp[i] else "FALSE_CLAIM",
                             scam_type=None, case_id=None, source="ANALYST", event_time=ex.req_t[i], known_at=ka))
    # table
    rows.sort(key=lambda r: (r["event_time"], r["subject_type"], r["subject_id"]))
    et = np.array([r["event_time"] for r in rows], float)
    ka = np.array([r["known_at"] for r in rows], float)
    tab = table("labels", {
        "subject_type": [r["subject_type"] for r in rows], "subject_id": [r["subject_id"] for r in rows],
        "label": [r["label"] for r in rows], "scam_type": [r["scam_type"] for r in rows],
        "case_id": [r["case_id"] for r in rows], "source": [r["source"] for r in rows],
        "event_time": _ts(np.floor(et)), "known_at": _ts(np.ceil(ka)),
    })
    stats["label_counts"] = dict(sorted(Counter(r["label"] for r in rows).items()))
    return tab, stats


def _age_bands(w: World, cust: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    for key in w.params.mules.age_band_shares:
        a, b = (int(x) for x in key.split("-"))
        out[key] = int(((w.age[cust] >= a) & (w.age[cust] <= b)).sum())
    return out


def build_control_cases(w: World, ex: Executed, d: Devices) -> ControlCaseSet:
    """The three BUILD.md control cases. requested_at is after the end of history, as_of = end of history."""
    P = w.parties
    t1 = w.t1
    req = _utc(t1 + 14 * HOUR + 5 * MIN)
    login = _utc(t1 + 14 * HOUR + 2 * MIN)
    m, a, s = w.idx("maria"), w.idx("andreas"), w.idx("mule_student")
    student_party = w.acc_party[int(w.cur_acc[s])]
    usual = int(w.shared["andreas_usual"][0])
    new_iban_party = P.add_same_name(usual, P.bank_by_code["CY:018"], P.name[usual], "control_new_iban")

    def session(sid: str, added: bool, pasted: bool, call: bool | None) -> SessionInfo:
        return SessionInfo(session_id=sid, login_at=login, payee_added_in_session=added, iban_pasted=pasted,
                           on_active_call=call)

    cases = [
        ControlCase(
            case_id="maria_safe_account",
            description="Maria transfers 48,000 EUR to a student mule account opened 9 days ago, while on a call",
            request=PaymentRequest(
                payment_id="cc_maria", customer_id=w.cid[m], debtor_account_id=w.aid[int(w.cur_acc[m])], amount=48000.0,
                currency="EUR", creditor_iban=P.iban[student_party], creditor_name=P.name[student_party],
                payment_type="INTERNAL", vop_result="MATCH", vop_overridden=False, channel="MOBILE",
                device_id="dev_maria", session=session("ses_cc_maria", True, True, True), requested_at=req, mode="LIVE"),
            expect_at_least="COOLING_OFF"),
        ControlCase(
            case_id="andreas_usual_supplier",
            description="Andreas (RETAIL, self-employed) pays his usual supplier",
            request=PaymentRequest(
                payment_id="cc_andreas_usual", customer_id=w.cid[a], debtor_account_id=w.aid[int(w.cur_acc[a])],
                amount=12000.0, currency="EUR", creditor_iban=P.iban[usual], creditor_name=P.name[usual],
                payment_type="SEPA_CT", vop_result="MATCH", vop_overridden=False, channel="MOBILE", device_id="dev_andreas",
                session=session("ses_cc_andreas_usual", False, False, None), requested_at=req, mode="LIVE"),
            expect_at_most="ALLOW"),
        ControlCase(
            case_id="andreas_new_iban",
            description="Andreas pays the same supplier to a new IBAN, amount from 1,000 EUR (RETAIL materiality threshold)",
            request=PaymentRequest(
                payment_id="cc_andreas_new_iban", customer_id=w.cid[a], debtor_account_id=w.aid[int(w.cur_acc[a])],
                amount=12000.0, currency="EUR", creditor_iban=P.iban[new_iban_party], creditor_name=P.name[usual],
                payment_type="SEPA_CT", vop_result="CLOSE_MATCH", vop_overridden=True, channel="MOBILE",
                device_id="dev_andreas", session=session("ses_cc_andreas_new_iban", True, True, None), requested_at=req,
                mode="LIVE"),
            expect_at_least="CHALLENGE"),
    ]
    return ControlCaseSet(as_of=_utc(t1), cases=cases)


def world_stats(w: World, ex: Executed, tables: dict[str, pa.Table]) -> dict[str, Any]:
    f = ex.f
    pay = tables["payments"]
    exe = ex.status == EXECUTED
    payr = ex.session_of >= 0
    fraud = payr & (f["proc"] == PROCS.index("fraud"))
    tx = tables["transactions"]
    bal_min = float(np.nanmin(tx.column("balance_after").to_numpy())) if tx.num_rows else 0.0
    # customers' monthly inflow/outflow (data-spec invariant)
    months = max(1.0, (w.t1 - w.t0) / (30.4 * DAY))
    acc_cust = np.asarray(w.acc_cust, np.int64)
    ext_in = exe & (f["dst"] >= 0) & (f["src"] < 0)
    ext_out = exe & (f["src"] >= 0) & (f["dst"] < 0)
    cin = np.bincount(acc_cust[f["dst"][ext_in]], weights=ex.amount[ext_in], minlength=w.n) / months
    cout = np.bincount(acc_cust[f["src"][ext_out]], weights=ex.amount[ext_out], minlength=w.n) / months
    ratio = cout[cin > 0] / cin[cin > 0]
    procs = Counter(PROCS[int(p)] for p in f["proc"][exe])
    rejected = Counter(PROCS[int(p)] for p in f["proc"][ex.status == 0])
    return {
        "payments_total": int(payr.sum()),
        "payments_fraud_true": int(fraud.sum()),
        "fraud_share_by_count_true": round(float(fraud.sum() / max(1, payr.sum())), 5),
        "fraud_share_by_amount_true": round(float(np.nansum(ex.amount[fraud & exe]) / max(1.0, np.nansum(ex.amount[payr & exe]))), 5),
        "payments_by_outcome": dict(Counter(x for x in pay.column("outcome").to_pylist())),
        "min_balance_after": bal_min,
        "monthly_outflow_to_inflow_ratio": {"median": round(float(np.median(ratio)), 3) if len(ratio) else None,
                                            "p10": round(float(np.quantile(ratio, 0.1)), 3) if len(ratio) else None,
                                            "p90": round(float(np.quantile(ratio, 0.9)), 3) if len(ratio) else None},
        "executed_ops_by_process": dict(sorted(procs.items())),
        "rejected_no_funds_by_process": dict(sorted(rejected.items())),
    }


# ---------------------------------------------------------------------------
# Checking the world against facts, and the list of deliberate inflations
# ---------------------------------------------------------------------------

# Real values from findings.json (key, value), for comparison in the report.
REAL = {
    "fraud_ct_rate_by_count_eea": ("eea.fraud.credit_transfer.rate by_number_pct 0.002% (high)", 0.00002),
    "fraud_ct_rate_by_count_cy": ("cy.fraud.credit_transfer.eba_2024 rate_by_volume_pct 0.001% (medium)", 0.00001),
    "avg_fraud_ct_eur_cy": ("cy.fraud.credit_transfer.h1_2025 / h2_2025 avg_fraud_ct_eur 5 472 / 6 300 (high)", (5472.0, 6300.0)),
    "avg_fraud_instant_eur_cy": ("cy.fraud.instant_credit_transfer.h2_2025 avg_fraud_ict_eur (high)", 3400.0),
    "avg_ct_eur_cy": ("cy.payments.credit_transfers.avg_value (high, including corporate payers)", 4500.0),
    "avg_instant_eur_cy": ("cy.payments.avg_value_by_ct_type sct_inst (high)", 1500.0),
    "instant_share_cy": ("cy.payments.sct_inst.share_of_ct_count (high)", 0.32),
    "card_avg_eur_cy": ("cy.payments.cards.avg_value POS 38 / online 129 (high)", 65.0),
    "atm_avg_eur_cy": ("cy.payments.atm_withdrawal_avg (high)", 390.0),
    "share_65plus_adults": ("cy.population.age_groups_adult (high): 65+ / 18+", 179570 / 805010),
    "internet_banking_16_74": ("cy.digital.internet_banking_by_age 16-74_all (high)", 0.781),
    "boc_digital_reach": ("boc.digital.active_subscribers 504k / (boc.population_reach_share 0.75 × 983k) (high/medium)",
                          504000 / (0.75 * 982966)),
    "manipulation_share_cy": ("cy.fraud.credit_transfer.h2_2025 manipulation_of_payer_volume_pct 70% (high)", 0.70),
    "mule_old_2y_bank": ("uk.mules.account_tenure_at_offboarding retail_bank_share_over_2y (high)", 0.454),
    "mule_under_30": ("uk.mules.age_share_cifas_h1_2026 under_30 (high)", 0.57),
    "fraud_cross_border_volume_eea": ("eea.fraud.credit_transfer.cross_border_share fraud_volume 13–21% (high)", (0.13, 0.21)),
}
UK_SHARE_BY_VALUE = {  # uk.app.by_type.2025.share_by_value (medium), mapped onto our schemes
    "SAFE_ACCOUNT": 0.0963, "INVESTMENT": 0.3843, "ROMANCE": 0.068, "INVOICE": 0.0717 + 0.0097,
    "PURCHASE": 0.2049, "OTHER": 0.1013 + 0.064,
}


def _r(x: float | None, k: int = 4) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def calibration_check(w: World, ex: Executed, plan: MulePlan, lstats: dict[str, Any]) -> dict[str, Any]:
    """Comparison of the world with the findings facts: what came out and what is in the data."""
    from datalab.synth.core import PT, SCHEMES as SCH
    from datalab.synth.params import scheme_rates

    f = ex.f
    exe = ex.status == EXECUTED
    payr = ex.session_of >= 0
    fraud_p = payr & (f["proc"] == PROCS.index("fraud"))
    mule_after = ex.mule_after if ex.mule_after is not None else np.zeros(len(f["t"]), bool)
    honest_p = payr & (f["scheme"] < 0) & ~f["mule_out"] & ~mule_after
    ct = np.isin(f["ptype"], [PT["SEPA_CT"], PT["SEPA_INSTANT"], PT["SWIFT"], PT["INTERNAL"]])
    own = np.isin(f["cat"], [CT["OWN_TRANSFER"], CT["CASH_WITHDRAWAL"], CT["LOAN_DISBURSEMENT"]])
    debit_ct = exe & (f["src"] >= 0) & ct & ~own
    honest_ct = debit_ct & (f["scheme"] < 0) & ~f["mule_out"] & ~mule_after
    inst = f["ptype"] == PT["SEPA_INSTANT"]
    retail_ct = honest_ct & (np.array(w.acc_type, object)[np.maximum(f["src"], 0)] != "BUSINESS")
    card = exe & (f["src"] >= 0) & (f["cat"] != CT["CASH_WITHDRAWAL"]) & (f["ptype"] == PT["CARD"]) & ~f["mule_out"]
    atm = exe & (f["cat"] == CT["CASH_WITHDRAWAL"]) & ~f["mule_out"]
    fx = fraud_p & exe
    foreign = np.array([w.parties.country(int(p)) != "CY" for p in f["dst_party"][fx]]) if fx.any() else np.zeros(0, bool)
    rate = float(fraud_p.sum() / max(1, payr.sum()))
    # VoP for honest payments: share of mismatches by payer segment
    biz = np.array(w.acc_type, object)[np.maximum(f["src"], 0)] == "BUSINESS"
    hv = honest_p & (f["vop"] >= 0) & (f["cat"] != CT["OWN_TRANSFER"])

    def vop_share(mask: np.ndarray) -> dict[str, float | None]:
        m = hv & mask
        tot = max(1, int(m.sum()))
        return {k: _r(float(((f["vop"] == i) & m).sum()) / tot) for k, i in (("CLOSE_MATCH", 1), ("NO_MATCH", 2))}

    # schemes: shares by count and amount, averages per case
    cases = lstats["cases"]
    n_all = sum(c.get("cases", 0) for c in cases.values()) or 1
    v_all = sum(c.get("amount_eur_executed", 0.0) for c in cases.values()) or 1.0
    fp = w.params.fraud
    schemes = {}
    for s in SCH:
        c = cases.get(s, {})
        sp = fp.schemes[s]
        uk_eur = sp.uk_avg_loss_per_case_gbp * fp.gbp_eur if sp.uk_avg_loss_per_case_gbp else None
        n_c = c.get("cases", 0)
        schemes[s] = {
            "cases": n_c, "share_by_count": _r(n_c / n_all), "share_by_count_uk": _r(sp.share_of_cases),
            "share_by_value": _r(c.get("amount_eur_executed", 0.0) / v_all), "share_by_value_uk": UK_SHARE_BY_VALUE[s],
            "mean_eur_per_case": _r(c.get("amount_eur_executed", 0.0) / n_c, 0) if n_c else None,
            "mean_eur_per_case_uk": _r(uk_eur, 0),
            "payments_per_case": _r(c.get("payments_executed", 0) / n_c, 2) if n_c else None,
            "rate_per_1000": _r(scheme_rates(fp)[s], 2),
        }
    ret = (w.ctype == "RETAIL") & (w.demo == "")
    mule_age = w.age[plan.cust] if len(plan.cust) else np.zeros(0)
    scen = plan.scenario if len(plan.cust) else np.zeros(0, object)
    world = {
        "fraud_rate_by_count": _r(rate, 6),
        "avg_fraud_payment_eur": _r(float(np.nanmean(ex.amount[fx])) if fx.any() else None, 0),
        "avg_fraud_instant_eur": _r(float(np.nanmean(ex.amount[fx & inst])) if (fx & inst).any() else None, 0),
        "fraud_instant_share": _r(float((fx & inst).sum() / max(1, fx.sum()))),
        "fraud_cross_border_share_count": _r(float(foreign.mean()) if len(foreign) else None),
        "avg_honest_ct_eur": _r(float(np.nanmean(ex.amount[honest_ct])), 0),
        "avg_honest_ct_eur_retail": _r(float(np.nanmean(ex.amount[retail_ct])), 0),
        "avg_honest_instant_eur": _r(float(np.nanmean(ex.amount[honest_ct & inst])) if (honest_ct & inst).any() else None, 0),
        "honest_instant_share": _r(float((honest_ct & inst & (f["ptype"] != PT["INTERNAL"])).sum()
                                         / max(1, (honest_ct & np.isin(f["ptype"], [PT["SEPA_CT"], PT["SEPA_INSTANT"]])).sum()))),
        "card_avg_eur": _r(float(np.nanmean(ex.amount[card])), 1),
        "atm_avg_eur": _r(float(np.nanmean(ex.amount[atm])), 1),
        "honest_vop_retail": vop_share(~biz), "honest_vop_business": vop_share(biz),
        "share_65plus_retail": _r(float((w.age[ret] >= 65).mean())),
        "digital_share_retail": _r(float(w.digital[ret].mean())),
        "mule_old_2y_share": _r(float((scen == "old_2y_plus").mean()) if len(scen) else None),
        "mule_under_30_share": _r(float((mule_age < 30).mean()) if len(mule_age) else None),
    }
    return {"world": world, "real": {k: {"value": v[1], "source": v[0]} for k, v in REAL.items()}, "schemes": schemes,
            "fraud_rate_inflation_vs_eea": _r(rate / REAL["fraud_ct_rate_by_count_eea"][1], 0),
            "fraud_rate_inflation_vs_cy": _r(rate / REAL["fraud_ct_rate_by_count_cy"][1], 0)}


def intentional_inflation(w: World, check: dict[str, Any]) -> list[dict[str, Any]]:
    """All deliberate deviations from real shares made for learnability."""
    from datalab.synth.params import scheme_rates

    fp = w.params.fraud
    mp = w.params.mules
    rates = scheme_rates(fp)
    tot = sum(s.share_of_cases for s in fp.schemes.values()) or 1.0
    out: list[dict[str, Any]] = [{
        "param": "fraud.cases_per_1000_customers", "value": fp.cases_per_1000_customers,
        "world_fraud_rate_by_count": check["world"]["fraud_rate_by_count"],
        "real": "0.002% of transfers in the EEA (eea.fraud.credit_transfer.rate, high), Cyprus 0.001% (cy.fraud.credit_transfer.eba_2024, medium)",
        "factor_vs_eea": check["fraud_rate_inflation_vs_eea"], "factor_vs_cy": check["fraud_rate_inflation_vs_cy"],
        "why": "otherwise 20k customers would yield only a handful of cases",
    }]
    for k, s in fp.schemes.items():
        natural = fp.cases_per_1000_customers * s.share_of_cases / tot
        if s.min_cases_per_1000 > natural:
            out.append({
                "param": f"fraud.schemes.{k}.min_cases_per_1000", "value": s.min_cases_per_1000,
                "natural_rate_per_1000": round(natural, 2), "factor_vs_uk_mix": round(rates[k] / natural, 1),
                "world_share_by_count": check["schemes"][k]["share_by_count"], "uk_share_by_count": s.share_of_cases,
                "why": "model 2: ≥50 labelled payments per class in valid (service isotonic threshold) and in test",
            })
    out.append({
        "param": "mules.share_of_customers", "value": mp.share_of_customers,
        "real": "unknown (gaps: share of mules among accounts is not published); data-spec ~1.5%",
        "why": "model 3: mules in every part of the account-level split",
    })
    out.append({
        "param": "mules.not_mule_per_mule", "value": mp.not_mule_per_mule,
        "real": "unknown (no AML alert outcomes)", "why": "class 0 of model 3 — closed alerts",
    })
    return out
