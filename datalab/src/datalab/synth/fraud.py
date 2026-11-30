"""Mules and fraud schemes (data-spec "Fraud scenarios", "Mule indicators")."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from datalab.synth.core import (
    CH, CT, DAY, HOUR, MIN, PAYEE_NEW_EARLIER, PAYEE_NEW_IN_SESSION, PT, SC, SCHEMES, VO, Ops, lograndom, pick,
    random_ids, stream,
)
from datalab.synth.devices import MOBILE, WEB, Devices, add_case_device
from datalab.synth.params import Scheme, scheme_rates
from datalab.synth.population import World
from datalab.synth import refdata as R


@dataclass
class MulePlan:
    cust: np.ndarray
    acc: np.ndarray
    a0: np.ndarray
    a1: np.ndarray
    new_account: np.ndarray
    aml_t: np.ndarray  # AML alert moment (inf means AML will not notice)
    scenario: np.ndarray = field(default_factory=lambda: np.zeros(0, object))  # account age at recruitment
    detect_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    review_lag: np.ndarray = field(default_factory=lambda: np.zeros(0))
    by_aml: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    device: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))


@dataclass
class Case:
    case_no: int
    case_id: str
    scheme: str
    victim: int
    no_complaint: bool
    delay_days: float
    analyst_lag_days: float
    mule_targets: list[int] = field(default_factory=list)
    last_t: int = 0


# --- Mules --------------------------------------------------------------------


TENURE_DAYS = {  # scenario → (min, max) days from account opening to the start of mule activity
    "recent_3_6m": (90, 180), "recent_6_12m": (180, 365), "old_1_2y": (365, 730), "old_2y_plus": (730, 365 * 12),
}


def mule_weights(w: World, idx: np.ndarray) -> np.ndarray:
    """Customer weight when picking mules: their age band's share among mules / its share in the pool (×student)."""
    mp = w.params.mules
    age = w.age[idx]
    band = np.full(len(idx), -1)
    keys = list(mp.age_band_shares)
    for j, key in enumerate(keys):
        a, b = (int(x) for x in key.split("-"))
        band[(age >= a) & (age <= b)] = j
    mult = np.where(w.persona[idx] == "student", mp.student_weight_in_band, 1.0)
    wt = np.zeros(len(idx))
    for j, key in enumerate(keys):
        m = band == j
        if m.any():  # the student multiplier applies only within the band; the band's share is preserved
            wt[m] = mp.age_band_shares[key] * mult[m] / mult[m].sum()
    return wt


def plan_mules(w: World) -> MulePlan:
    """Pick mules, activity windows and account age. Called before honest operations: it changes opening dates."""
    mp = w.params.mules
    rng = stream(w.seed, "mules")
    pool = w.random_pool()
    pool = pool[(w.ctype[pool] == "RETAIL")]
    wts = mule_weights(w, pool)
    k = int(round(mp.share_of_customers * w.n))
    k = min(k, int((wts > 0).sum()))
    if k == 0:
        z = np.zeros(0, np.int64)
        return MulePlan(z, z, z, z, np.zeros(0, bool), np.zeros(0), np.zeros(0, object))
    cust = np.sort(rng.choice(pool, k, replace=False, p=wts / wts.sum()))
    a0 = (w.t0 + 20 * DAY + rng.random(k) * (w.t1 - w.t0 - 24 * DAY)).astype(np.int64)
    a1 = np.minimum(a0 + (rng.uniform(*mp.active_days, k) * DAY).astype(np.int64), w.t1)
    scen = pick(rng, mp.tenure_shares, k)
    new = scen == "new_account"
    for j in range(k):
        c = int(cust[j])
        acc = int(w.cur_acc[c])
        if new[j]:
            # account opened for the scheme: a new customer, almost no money in the account
            lead = int(rng.uniform(*mp.new_account_lead_days) * DAY)
            since = a0[j] - lead
            since -= since % DAY
            w.since_t[c] = since
            w.start_t[c] = max(since, w.t0)
            w.digital[c] = True
            w.digital_since_t[c] = float(since)
            w.channel[c] = "MOBILE"
            w.acc_opened_t[acc] = int(since)
            w.acc_init[acc] = float(np.round(rng.uniform(0, 50), 2))
            if w.sav_acc[c] >= 0:
                w.acc_opened_t[int(w.sav_acc[c])] = int(since)
                w.acc_init[int(w.sav_acc[c])] = 0.0
            continue
        # an existing account recruited later: account age at recruitment follows the scenario
        lo, hi = TENURE_DAYS[str(scen[j])]
        opened = int(a0[j] - rng.uniform(lo, hi) * DAY)
        opened -= opened % DAY
        w.acc_opened_t[acc] = opened
        if opened >= w.t0 or opened < w.since_t[c] or w.since_t[c] >= w.t0:
            w.since_t[c] = opened  # the customer joined together with this account
        if w.sav_acc[c] >= 0 and w.acc_opened_t[int(w.sav_acc[c])] < w.since_t[c]:
            w.acc_opened_t[int(w.sav_acc[c])] = int(w.since_t[c])
        w.start_t[c] = max(int(w.since_t[c]), w.t0)
        if not np.isnan(w.digital_since_t[c]):
            w.digital_since_t[c] = float(max(w.digital_since_t[c], w.since_t[c]))
    for c in cust:
        w.digital[int(c)] = True
        if np.isnan(w.digital_since_t[int(c)]):
            w.digital_since_t[int(c)] = float(w.start_t[int(c)])
    aml = rng.random(k) < mp.detected_share
    aml_t = np.where(aml, a0 + rng.uniform(*mp.aml_detect_days, k) * DAY, np.inf)
    w.is_mule[cust] = True
    return MulePlan(cust=cust, acc=w.cur_acc[cust].astype(np.int64), a0=a0, a1=a1, new_account=new, aml_t=aml_t,
                    scenario=scen)


def mule_devices(w: World, d: Devices, plan: MulePlan) -> None:
    """The device used to cash out: own, new, or shared within the cluster (mule herder)."""
    mp = w.params.mules
    rng = stream(w.seed, "mule-devices")
    k = len(plan.cust)
    dev = np.full(k, -1, np.int64)
    order = rng.permutation(k)
    shared = order[: int(k * mp.shared_device_share)]
    i = 0
    while i < len(shared):
        size = int(rng.integers(mp.herder_cluster_size[0], mp.herder_cluster_size[1] + 1))
        group = shared[i : i + size]
        i += size
        j = d.new_device(rng, "ANDROID", bool(rng.random() < w.params.sdk.app_sdk_share))
        ip = d.cust_ip[int(plan.cust[group[0]])]
        for g in group:
            c = int(plan.cust[g])
            seen = int(plan.a0[g] - rng.uniform(1, 72) * HOUR)
            d.link(j, c, seen, bool(rng.random() < 0.5), ip, None, timeline=False)
            dev[g] = j
    for g in range(k):
        if dev[g] >= 0:
            continue
        c = int(plan.cust[g])
        if rng.random() < mp.device_added_share:
            dev[g] = add_case_device(d, rng, c, int(plan.a0[g]), 0.7, w.params.sdk.app_sdk_share, 0.5)
        else:
            dev[g] = d.device_at(c, MOBILE, int(plan.a0[g]))
            if dev[g] < 0:
                j = d.new_device(rng, "ANDROID", True)
                d.link(j, c, int(w.start_t[c]), True, d.cust_ip[c], MOBILE)
                dev[g] = j
    plan.device = dev


# --- Schemes --------------------------------------------------------------------


class Dest:
    """Where victims' money goes: BoC mules, external mules, EMIs, exchanges, "brokers"."""

    def __init__(self, w: World, plan: MulePlan, rng: np.random.Generator) -> None:
        self.w, self.plan, self.rng = w, plan, rng
        P = w.parties
        self.cy_other = [i for i, b in enumerate(P.banks) if b.country == "CY" and b.type == "BANK" and b.code != "CY:002"]
        self.emi = P.by_type("EMI") + P.by_type("NEOBANK")
        fpc = w.params.refdata.foreign_person_countries
        self.fp_countries = fpc
        self.fc_banks = [i for i, b in enumerate(P.banks) if b.country in ("DE", "GB", "LT", "MT", "PL") and b.type in ("BANK", "NEOBANK")]
        self.recent: dict[str, list[tuple[int, int]]] = {}

    def active_mules(self, t: int, exclude: int = -1) -> np.ndarray:
        p = self.plan
        m = (p.a0 <= t) & (t < p.a1) & (t < p.detect_t if len(p.detect_t) else True)
        idx = np.flatnonzero(m)
        return idx[idx != exclude]

    def _reuse(self, kind: str, t: int, prob: float) -> int:
        lst = [x for x in self.recent.get(kind, []) if t - x[0] < 21 * DAY]
        if lst and self.rng.random() < prob:
            return lst[int(self.rng.integers(0, len(lst)))][1]
        return -1

    def party(self, kind: str, t: int, name: str | None = None) -> tuple[int, int]:
        """(counterparty, BoC mule index or -1)."""
        P, rng = self.w.parties, self.rng
        if kind == "boc_mule":
            act = self.active_mules(t)
            if len(act):
                m = int(act[int(rng.integers(0, len(act)))])
                return self.w.acc_party[int(self.plan.acc[m])], m
            kind = "cy_person"
        if kind == "crypto":
            v = self.w.shared["vasp"]
            return int(v[int(rng.integers(0, len(v)))]), -1
        reuse = {"cy_person": 0.5, "foreign_person": 0.3, "emi": 0.4, "foreign_company": 0.3}.get(kind, 0.0)
        if name is None:
            r = self._reuse(kind, t, reuse)
            if r >= 0:
                return r, -1
        if kind == "cy_person":
            p = P.add(R.person_names(rng, 1), [int(rng.choice(self.cy_other))], "PERSON", "ext_mule")[0]
        elif kind == "foreign_person":
            c = pick(rng, self.fp_countries, 1)[0]
            p = P.add(R.foreign_names(rng, 1), [int(rng.choice(P.by_country(c)))], "PERSON", "ext_mule")[0]
        elif kind == "emi":
            p = P.add(R.person_names(rng, 1) if rng.random() < 0.5 else R.foreign_names(rng, 1), [int(rng.choice(self.emi))], "PERSON", "ext_mule")[0]
        elif kind == "foreign_company":
            p = P.add([name] if name else R.foreign_company_names(rng, 1), [int(rng.choice(self.fc_banks))], "COMPANY", "scam_company")[0]
        elif kind == "cy_company":
            p = P.add([name] if name else R.company_names(rng, 1), [int(rng.choice(self.cy_other))], "COMPANY", "scam_company")[0]
        else:
            raise ValueError(kind)
        self.recent.setdefault(kind, []).append((t, int(p)))
        return int(p), -1


def ptype_for(w: World, party: int, instant: bool) -> int:
    P = w.parties
    if P.acc[party] >= 0:
        return PT["INTERNAL"]
    c = P.country(party)
    if c in P.sepa:
        return PT["SEPA_INSTANT"] if instant else PT["SEPA_CT"]
    return PT["SWIFT"]


def vop_for(w: World, party: int, dist: dict[str, float], rng: np.random.Generator) -> int:
    P = w.parties
    if P.acc[party] < 0 and P.country(party) not in P.euro:
        return VO["NOT_AVAILABLE"]
    d = dict(dist)
    if P.acc[party] >= 0 or P.country(party) in P.euro:
        d.pop("NOT_AVAILABLE", None)
    return VO[pick(rng, d, 1)[0]]


REMIT_KW = {
    "SAFE_ACCOUNT": ["safe account transfer", "secure account", "bank security transfer"],
    "INVESTMENT": ["investment deposit", "crypto trading account", "profit withdrawal fee", "BTC wallet"],
    "ROMANCE": ["customs fee", "tax clearance", "release fee for parcel"],
    "OTHER": ["release fee", "tax refund processing", "collateral payment", "customs clearance"],
    "INVOICE": [],
    "PURCHASE": [],
}
REMIT_PLAIN = {
    "SAFE_ACCOUNT": [None, None, "transfer", "savings", "personal"],
    "INVESTMENT": [None, "deposit", "account top-up", "transfer"],
    "ROMANCE": [None, "gift", "hospital bills", "flight ticket", "for you", "help"],
    "INVOICE": None,
    "PURCHASE": [None, "order", "deposit", "car deposit", "phone", "tickets", "puppy"],
    "OTHER": [None, "fee", "payment", "application fee"],
}


def _p(x: float, scale: float) -> float:
    return float(min(1.0, max(0.0, x * scale)))


def generate_fraud(w: World, ops: Ops, d: Devices, plan: MulePlan, supplier_links: dict[int, list[tuple[int, float]]]) -> list[Case]:
    fp = w.params.fraud
    rng = stream(w.seed, "fraud")
    scale = fp.weak_signal_scale
    pool = w.random_pool()
    pool = pool[w.digital[pool] & ~w.is_mule[pool]]
    plan.detect_t = plan.aml_t.astype(float).copy()
    dest = Dest(w, plan, rng)
    cases: list[Case] = []
    ids = random_ids(rng, "CASE-", 10_000 + w.n)
    sdk_share = w.params.sdk.app_sdk_share
    android = w.params.population.android_share
    case_no = 0
    sessions = 20_000_000
    rates = scheme_rates(fp)
    for sname in SCHEMES:
        sp: Scheme = fp.schemes[sname]
        wt = np.array([sp.victim_weights.get(x, 0.0) for x in w.persona[pool]], float)
        wt = wt * np.where(w.prev_victim[pool], fp.previous_victim_multiplier, 1.0)
        if sp.wealth_weight > 0:  # victims of high-loss schemes are more often people with savings
            wt = wt * np.where(np.asarray(w.sav_acc)[pool] >= 0, 1.0 + sp.wealth_weight, 1.0)
        if sname == "INVOICE":
            wt = wt * np.array([1.0 if supplier_links.get(int(c)) else 0.0 for c in pool])
        if wt.sum() <= 0:
            continue
        n_cases = int(rng.poisson(rates[sname] * w.n / 1000))
        n_cases = min(n_cases, int((wt > 0).sum()))
        victims = rng.choice(pool, n_cases, replace=False, p=wt / wt.sum())
        for v in victims:
            v = int(v)
            lo = int(max(w.start_t[v] + 14 * DAY, w.t0 + 7 * DAY))
            if lo >= w.t1 - DAY:
                continue
            t_c = int(lo + rng.random() * (w.t1 - DAY - lo))
            case = Case(case_no=case_no, case_id=ids[case_no], scheme=sname, victim=v,
                        no_complaint=bool(rng.random() < sp.no_complaint),
                        delay_days=float(sp.complaint_delay_days_median * np.exp(rng.normal(0, fp.complaint_delay_sigma))),
                        analyst_lag_days=float(rng.uniform(*fp.analyst_lag_days)))
            case_no += 1
            sessions += 1
            _case_ops(w, ops, d, dest, rng, case, sp, t_c, scale, sessions * 100, supplier_links, sdk_share, android)
            cases.append(case)
    return cases


def _case_ops(w: World, ops: Ops, d: Devices, dest: Dest, rng: np.random.Generator, case: Case, sp: Scheme, t_c: int,
              scale: float, sess_base: int, supplier_links: dict[int, list[tuple[int, float]]], sdk_share: float,
              android: float) -> None:
    fp = w.params.fraud
    bs = w.params.bank_score
    v = case.victim
    cur = int(w.cur_acc[v])
    sav = int(w.sav_acc[v])
    sname = case.scheme
    # payment moments
    k = int(rng.integers(sp.payments[0], sp.payments[1] + 1))
    split = sname == "SAFE_ACCOUNT" and rng.random() < fp.split_share
    if split:
        k = int(rng.integers(2, 4))
    if k == 1:
        times = np.array([t_c])
    elif split:
        times = t_c + np.cumsum(np.concatenate([[0], rng.uniform(3, 25, k - 1) * MIN])).astype(np.int64)
    else:
        span = rng.uniform(*sp.span_days) * DAY
        times = np.sort(t_c + np.concatenate([[0], rng.random(k - 1) * span])).astype(np.int64)
    # hours: move the moment into the hours typical for the scheme
    lo_h, hi_h = sp.hours
    hrs = rng.uniform(lo_h, hi_h, k)
    if not split:
        times = times - times % DAY + (hrs * HOUR).astype(np.int64)
    times = np.sort(times)
    keep = times < w.t1
    times = times[keep]
    if len(times) == 0:
        return
    k = len(times)
    # amounts
    amount = np.full(k, np.nan)
    share = np.full(k, np.nan)
    if sname == "SAFE_ACCOUNT":
        s = rng.uniform(*sp.balance_share)
        fr = rng.dirichlet(np.ones(k) * 2) if k > 1 else np.array([1.0])
        cum = 0.0
        for j in range(k):
            share[j] = s * fr[j] / (1 - s * cum)
            cum += fr[j]
    elif sname == "INVOICE":
        links = supplier_links[v]
        if sp.invoice_pick_large:
            lw = np.array([max(float(x[1]), 1.0) for x in links])
            sup_party, typical = links[int(rng.choice(len(links), p=lw / lw.sum()))]
        else:
            sup_party, typical = links[int(rng.integers(0, len(links)))]
        amount[:] = np.round(typical * rng.uniform(sp.invoice_factor[0], sp.invoice_factor[1], k), 2)
    else:
        a0 = lograndom(rng, sp.amount[0], sp.amount[1], 1)[0]
        g = rng.uniform(*sp.growth)
        amount[:] = a0 * g ** np.arange(k) * rng.uniform(0.85, 1.15, k)
    rnd = rng.random(k) < sp.round_amount
    amount = np.where(rnd & ~np.isnan(amount), np.maximum(50, np.round(amount / 50) * 50), np.round(amount, 2))
    # payee
    dkind = pick(rng, sp.dest, 1)[0]
    payees = np.zeros(k, np.int64)
    mule_idx = np.full(k, -1, np.int64)
    if sname == "INVOICE":
        sup_name = w.parties.name[int(sup_party)]
        p, m = dest.party(dkind, int(times[0]), name=sup_name if rng.random() < 0.5 else R.close_variant(sup_name, rng))
        payees[:] = p
    else:
        p, m = dest.party(dkind, int(times[0]))
        payees[0], mule_idx[0] = p, m
        repeat = {"INVESTMENT": 0.7, "ROMANCE": 0.9, "OTHER": 0.6, "PURCHASE": 0.8, "SAFE_ACCOUNT": 0.6}.get(sname, 0.7)
        for j in range(1, k):
            if rng.random() < repeat and (mule_idx[j - 1] < 0 or times[j] < dest.plan.a1[mule_idx[j - 1]]):
                payees[j], mule_idx[j] = payees[j - 1], mule_idx[j - 1]
            else:
                dk = pick(rng, sp.dest, 1)[0]
                payees[j], mule_idx[j] = dest.party(dk, int(times[j]))
    case.mule_targets = sorted({int(x) for x in mule_idx if x >= 0})
    case.last_t = int(times[-1])
    # channel, device, sessions
    web = (rng.random() < sp.web_share) and d.has_kind(v, WEB)
    channel = CH["WEB"] if web else CH["MOBILE"]
    dev = -1
    if not web and rng.random() < _p(sp.new_device, scale):
        dev = add_case_device(d, rng, v, int(times[0]), android, sdk_share)
    groups = np.full(k, -1, np.int64)
    if split:
        groups[:] = sess_base
    instant = rng.random(k) < sp.instant
    ptypes = np.array([ptype_for(w, int(p), bool(i)) for p, i in zip(payees, instant)], np.int64)
    first_of_payee = np.array([j == 0 or payees[j] not in payees[:j] for j in range(k)])
    in_session = rng.random(k) < sp.added_in_session
    payee_mode = np.where(in_session, PAYEE_NEW_IN_SESSION, PAYEE_NEW_EARLIER)
    pasted = np.where(first_of_payee, (rng.random(k) < sp.iban_pasted).astype(int), 0)
    vop = np.array([vop_for(w, int(p), sp.vop, rng) for p in payees], np.int64)
    # one VoP mismatch per payee: after that the name is saved and matches
    for j in range(k):
        if not first_of_payee[j] and vop[j] in (VO["CLOSE_MATCH"], VO["NO_MATCH"]):
            vop[j] = VO["MATCH"]
    override = np.isin(vop, [VO["CLOSE_MATCH"], VO["NO_MATCH"]])
    call = (rng.random(k) < _p(sp.on_call, scale)).astype(int)
    remote = (rng.random(k) < _p(sp.remote_access, scale)).astype(int)
    screen = (rng.random(k) < _p(sp.screen_sharing, scale)).astype(int)
    cancel = rng.random(k) < sp.cancel_by_victim
    # the bank's fraud score: the fraud system looks for a stranger in the account and barely sees a deceived owner
    avail = rng.random(k) < bs.available_share
    score = np.where(rng.random(k) < bs.fraud_zero_share, 0.0, rng.uniform(*bs.fraud_range, k))
    score = np.where(avail, np.round(score, 4), np.nan)
    login_lead = rng.uniform(2, 25, k) * MIN
    # keywords in the payment reference
    kw = rng.random(k) < _p(sp.keyword, scale)
    remit: list[str | None] = []
    for j in range(k):
        if sname == "INVOICE":
            remit.append(f"INV {int(rng.integers(10000, 999999))}")
        elif kw[j] and REMIT_KW[sname]:
            remit.append(str(rng.choice(REMIT_KW[sname])))
        else:
            opts = REMIT_PLAIN[sname]
            remit.append(opts[int(rng.integers(0, len(opts)))])
    # preparation: moving savings, a loan, raising the limit
    if sav >= 0 and rng.random() < _p(sp.savings_move, scale):
        j_big = int(np.nanargmax(np.where(np.isnan(amount), 1.0, amount)))
        tm = int(times[j_big] - rng.uniform(5 * MIN, 2 * DAY))
        ops.add("fraud_savings_move", t=np.array([tm]), src=sav, dst=cur, src_party=w.acc_party[sav], dst_party=w.acc_party[cur],
                share=rng.uniform(0.6, 1.0), round100=True, cat=CT["OWN_TRANSFER"], ptype=PT["INTERNAL"], digital=True,
                channel=channel, dev_override=dev, min_amt=100.0, case=case.case_no, scheme=SC[sname], login_lead=rng.uniform(1, 10) * MIN)
    if rng.random() < _p(sp.loan, scale):
        j_big = int(np.nanargmax(np.where(np.isnan(amount), 1.0, amount)))
        tl = int(times[j_big] - rng.uniform(2 * HOUR, 4 * DAY))
        ops.add("fraud_loan", t=np.array([tl]), src_party=w.shared["loans"][0], dst=cur,
                amount=float(np.round(lograndom(rng, 3000, 20000, 1)[0], -2)), cat=CT["LOAN_DISBURSEMENT"], ptype=PT["INTERNAL"],
                case=case.case_no, scheme=SC[sname])
    limit_sess = np.zeros(k, np.int64)
    if rng.random() < _p(sp.limit_raised, scale):
        lt = int(times[0] - rng.uniform(1 * MIN, 6 * HOUR))
        w.acc_limit_changed[cur] = max(w.acc_limit_changed.get(cur, 0), lt)
        if rng.random() < 0.5:
            limit_sess[0] = 1
    dst_acc = np.array([w.parties.acc[int(p)] for p in payees], np.int64)
    ops.add("fraud", t=times, src=cur, dst_party=payees, dst=dst_acc, amount=amount, share=share, flex=True,
            flex_u=rng.uniform(0.7, 0.95, k), min_amt=1.0, round100=rnd & ~np.isnan(share),
            ptype=ptypes, cat=CT["SUPPLIER"] if sname == "INVOICE" else CT["TRANSFER"], channel=channel,
            remit=ops.remit(remit), digital=True, dev_override=dev, session_group=groups, login_lead=login_lead,
            payee_mode=payee_mode, call=call, remote=remote, screen=screen, pasted=pasted,
            pwd=(rng.random(k) < _p(0.05, scale)).astype(int), limit_sess=limit_sess, vop=vop, vop_override=override,
            cancel=cancel, bank_score=score, scheme=SC[sname], case=case.case_no, mule_idx=mule_idx)


# --- Mule inflows and cash-outs -------------------------------------------------------


def finalize_mule_detection(w: World, plan: MulePlan, cases: list[Case]) -> None:
    """When a mule is noticed: an AML alert or a complaint from a victim who paid to it (by the planned moments)."""
    mp = w.params.mules
    rng = stream(w.seed, "mule-detect")
    det = plan.aml_t.astype(float).copy()
    by_aml = np.isfinite(det)
    for c in cases:
        if c.no_complaint:
            continue
        known = c.last_t + (c.delay_days + c.analyst_lag_days) * DAY
        for m in c.mule_targets:
            if known < det[m]:
                det[m] = known
                by_aml[m] = False
    plan.detect_t = det
    plan.by_aml = by_aml
    plan.review_lag = rng.uniform(*mp.review_lag_days, len(det)) * DAY


def mule_flows(w: World, ops: Ops, d: Devices, plan: MulePlan, victim_inflows: list[tuple[int, int]]) -> None:
    """Inflows from victims at other banks and a fast cash-out after each inflow.

    victim_inflows: (mule index, moment) of payments from BoC customer victims to the mule.
    """
    mp = w.params.mules
    rng = stream(w.seed, "mule-flows")
    P = w.parties
    cy_other = [i for i, b in enumerate(P.banks) if b.country == "CY" and b.type == "BANK" and b.code != "CY:002"]
    foreign = [i for i, b in enumerate(P.banks) if b.country in ("GR", "DE", "GB") and b.type in ("BANK", "NEOBANK")]
    emi = P.by_type("EMI")
    inflows: list[tuple[int, int]] = list(victim_inflows)
    scheme_mix = scheme_rates(w.params.fraud)
    for m in range(len(plan.cust)):
        end = int(min(plan.a1[m], plan.detect_t[m]))
        if end <= plan.a0[m]:
            continue
        kx = int(rng.poisson(mp.external_victim_inflows))
        if kx == 0:
            continue
        tt = np.sort(plan.a0[m] + rng.random(kx) * (end - plan.a0[m])).astype(np.int64)
        tt = tt - tt % DAY + (rng.uniform(8, 21, kx) * HOUR).astype(np.int64)
        tt = tt[(tt >= plan.a0[m]) & (tt < end)]
        if len(tt) == 0:
            continue
        banks = np.where(rng.random(len(tt)) < 0.55, rng.choice(cy_other, len(tt)), rng.choice(foreign, len(tt)))
        senders = P.add(R.person_names(rng, len(tt)), banks, "PERSON", "ext_victim")
        amt = lograndom(rng, *mp.external_inflow_amount, len(tt))
        amt = np.where(rng.random(len(tt)) < 0.6, np.maximum(50, np.round(amt / 100) * 100), np.round(amt, 2))
        remit = [("Salary" if rng.random() < mp.remittance_salary_share else
                  rng.choice([None, None, "transfer", "payment", "order", "deposit", "investment"])) for _ in tt]
        ext_s = np.array([SC[x] for x in pick(rng, scheme_mix, len(tt))], np.int64)
        ops.add("mule_ext_in", t=tt, src_party=senders, dst=int(plan.acc[m]), amount=amt, ptype=PT["SEPA_CT"],
                cat=CT["TRANSFER"], remit=ops.remit(remit), ext_scheme=ext_s, mule_idx=m)
        inflows += [(m, int(x)) for x in tt]
    # cash-out: for each inflow, after dwell minutes most of the balance moves on
    vasp = w.shared["vasp"]
    taken_chain: list[tuple[int, int]] = []
    queue = sorted(inflows, key=lambda x: (x[1], x[0]))
    depth: dict[tuple[int, int], int] = {}
    qi = 0
    while qi < len(queue):
        m, t_in = queue[qi]
        qi += 1
        lvl = depth.get((m, t_in), 0)
        dwell = int(mp.dwell_minutes_median * np.exp(rng.normal(0, 0.8)) * MIN)
        t_out = t_in + max(2 * MIN, dwell)
        end = min(plan.a1[m] + DAY, plan.detect_t[m])
        if t_out >= end or t_out >= w.t1:
            continue
        kind = pick(rng, mp.cashout_dest, 1)[0]
        acc = int(plan.acc[m])
        dev = int(plan.device[m])
        share = float(rng.uniform(*mp.passthrough_share))
        if kind == "card":
            # debit card: purchases (gift cards, crypto, goods) within an hour
            n_c = int(rng.integers(1, 4))
            tw = t_out + np.cumsum(rng.uniform(2, 25, n_c) * MIN).astype(np.int64)
            ops.add("mule_card", t=tw, src=acc, dst_party=w.shared["acquirer"][int(rng.integers(0, 3))],
                    share=1 - (1 - share) ** (1 / n_c),
                    cap=2500.0, ptype=PT["CARD"], cat=CT["OTHER"], mule_out=True, mule_idx=m, min_amt=10.0, flex=True)
            continue
        if kind == "cash":
            n_w = int(rng.integers(1, 4))
            tw = t_out + np.cumsum(rng.uniform(3, 20, n_w) * MIN).astype(np.int64)
            ops.add("mule_cash", t=tw, src=acc, dst_party=w.shared["atm"][0], share=share, cap=1000.0, ptype=PT["CARD"],
                    cat=CT["CASH_WITHDRAWAL"], mule_out=True, mule_idx=m, min_amt=20.0)
            continue
        target_m = -1
        if kind == "boc_mule" and lvl < 2:
            act = np.flatnonzero((plan.a0 <= t_out) & (t_out < plan.a1) & (t_out < plan.detect_t))
            act = act[act != m]
            if len(act):
                target_m = int(act[int(rng.integers(0, len(act)))])
        if kind == "boc_mule" and target_m < 0:
            kind = "crypto"
        if target_m >= 0:
            party = w.acc_party[int(plan.acc[target_m])]
            taken_chain.append((target_m, t_out))
            queue.append((target_m, t_out + 1))
            depth[(target_m, t_out + 1)] = lvl + 1
            queue[qi:] = sorted(queue[qi:], key=lambda x: (x[1], x[0]))
        elif kind == "crypto":
            party = int(vasp[int(rng.integers(0, len(vasp)))])
        elif kind == "emi":
            party = int(P.add([w.name[int(plan.cust[m])]] if rng.random() < 0.5 else R.foreign_names(rng, 1),
                              [int(rng.choice(emi))], "PERSON", "mule_emi")[0])
        else:
            c = pick(rng, w.params.refdata.foreign_person_countries, 1)[0]
            party = int(P.add(R.foreign_names(rng, 1), [int(rng.choice(P.by_country(c)))], "PERSON", "mule_out")[0])
        n_parts = 1 if rng.random() < 0.6 else 2
        if n_parts == 1:
            shares, tts = [share], [t_out]
        else:
            s1 = share * rng.uniform(0.4, 0.6)
            shares = [s1, (share - s1) / (1 - s1)]
            tts = [t_out, t_out + int(rng.uniform(2, 30) * MIN)]
        for s_, t_ in zip(shares, tts):
            ops.add("mule_out", t=np.array([t_]), src=acc, dst_party=party, dst=w.parties.acc[party], share=s_,
                    round100=bool(rng.random() < 0.5), digital=True, channel=CH["MOBILE"], dev_override=dev,
                    payee_mode=PAYEE_NEW_IN_SESSION, cat=CT["TRANSFER"], mule_out=True, mule_idx=m, min_amt=20.0,
                    ptype=ptype_for(w, party, bool(rng.random() < 0.8)), login_lead=rng.uniform(1, 6) * MIN,
                    pasted=int(rng.random() < 0.8), remit=ops.remit([rng.choice([None, None, "transfer", "top up"])]))
