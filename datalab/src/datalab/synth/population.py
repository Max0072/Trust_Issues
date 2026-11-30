"""World population: customers, accounts, demo personas, shared counterparties."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ti.contracts import DEMO_PERSONAS, MARIA_SAVINGS_ACCOUNT_ID

from datalab.synth.core import DAY, HOUR, Parties, lograndom, pick, random_ids, stream
from datalab.synth.params import WorldParams
from datalab.synth import refdata as R

PERSONAS = ("pensioner", "business_owner", "employee", "student", "sme")
INCOME_BANDS = ("<1000", "1000-2500", "2500-5000", "5000+")
BAND_RANGE = {0: (600.0, 1000.0), 1: (1000.0, 2500.0), 2: (2500.0, 5000.0), 3: (5000.0, 12000.0)}
BAND_P = {
    "pensioner": [0.50, 0.45, 0.05, 0.0],
    "employee": [0.08, 0.57, 0.28, 0.07],
    "unemployed": [1.0, 0.0, 0.0, 0.0],
    "student": [0.90, 0.10, 0.0, 0.0],
    "business_owner": [0.0, 0.05, 0.30, 0.65],
    "sme": [0.0, 0.0, 0.0, 1.0],
}


@dataclass
class World:
    params: WorldParams
    seed: int
    t0: int
    t1: int
    parties: Parties
    n: int = 0
    # customers
    cid: list[str] = field(default_factory=list)
    persona: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    demo: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    ctype: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    age: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    female: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    employment: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    band: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    income: np.ndarray = field(default_factory=lambda: np.zeros(0))
    revenue: np.ndarray = field(default_factory=lambda: np.zeros(0))
    channel: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    digital: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    digital_since_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    web_user: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    residency: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    kyc: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    protection: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    self_declared: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    trusted_contact: list[str | None] = field(default_factory=list)
    prev_victim: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    name: list[str] = field(default_factory=list)
    since_t: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    start_t: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    expat: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    expat_country: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    tourism: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    renter: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    unemployed: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    is_mule: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    cur_acc: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    sav_acc: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # accounts
    aid: list[str] = field(default_factory=list)
    acc_cust: list[int] = field(default_factory=list)
    acc_type: list[str] = field(default_factory=list)
    acc_party: list[int] = field(default_factory=list)
    acc_opened_t: list[int] = field(default_factory=list)
    acc_limit: list[float] = field(default_factory=list)
    acc_init: list[float] = field(default_factory=list)
    acc_limit_changed: dict[int, int] = field(default_factory=dict)
    # shared counterparties
    shared: dict[str, np.ndarray] = field(default_factory=dict)
    supplier_pool: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    # --- helpers ----------------------------------------------------------
    def idx(self, key: str) -> int:
        return self.cid.index(DEMO_PERSONAS[key].customer_id)

    def random_pool(self) -> np.ndarray:
        """Customers that random processes may touch (excluding demo personas)."""
        return np.flatnonzero(self.demo == "")


def _ts(s: str) -> int:
    from datetime import datetime

    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def build_population(params: WorldParams, n: int, seed: int) -> World:
    p = params.population
    t1 = int(params.period.end_dt().timestamp())
    t0 = t1 - (params.period.history_days + params.period.eval_days) * DAY
    w = World(params=params, seed=seed, t0=t0, t1=t1, parties=Parties(params, seed))
    rng = stream(seed, "population")
    if n < 10:
        raise ValueError("customers >= 10")
    w.n = n
    k = n - 3
    shares = p.persona_shares
    persona = np.concatenate([
        np.array(["pensioner", "business_owner", "student"], dtype=object),
        pick(rng, {x: shares[x] for x in PERSONAS}, k),
    ])
    w.persona = persona
    w.demo = np.array(["maria", "andreas", "mule_student"] + [""] * k, dtype=object)
    w.cid = [DEMO_PERSONAS["maria"].customer_id, DEMO_PERSONAS["andreas"].customer_id,
             DEMO_PERSONAS["mule_student"].customer_id] + random_ids(rng, "cust_", k)

    is_ = {x: persona == x for x in PERSONAS}
    w.unemployed = is_["employee"] & (rng.random(n) < p.unemployed_share_of_employees)
    w.ctype = np.where(is_["sme"], "SME", "RETAIL").astype(object)
    age = np.zeros(n, np.int64)
    bands = p.age_bands_adult
    pens = is_["pensioner"]
    early = pens & (rng.random(n) < p.pensioner_early_share)
    age[pens] = sample_ages(rng, bands, 65, 94, int(pens.sum()))
    age[early] = rng.integers(63, 65, int(early.sum()))
    age[is_["employee"]] = sample_ages(rng, bands, 22, 64, int(is_["employee"].sum()))
    age[is_["student"]] = sample_ages(rng, bands, 18, 24, int(is_["student"].sum()))
    age[is_["business_owner"]] = sample_ages(rng, bands, 28, 67, int(is_["business_owner"].sum()))
    age[is_["sme"]] = rng.integers(30, 66, is_["sme"].sum())  # SME owner age is an assumption
    w.age = age
    w.female = rng.random(n) < 0.5
    emp = np.empty(n, dtype=object)
    emp[is_["pensioner"]] = "RETIRED"
    emp[is_["business_owner"] | is_["sme"]] = "SELF_EMPLOYED"
    emp[is_["employee"]] = "EMPLOYED"
    emp[w.unemployed] = "UNEMPLOYED"
    emp[is_["student"]] = "STUDENT"
    w.employment = emp
    # expats are needed before incomes: they get the non-Cypriot median salary
    w.expat = is_["employee"] & (rng.random(n) < p.expat_share_of_employees)
    gross = np.zeros(n)
    for key in ("pensioner", "employee", "student", "business_owner", "sme"):
        m = is_[key] & ~w.unemployed
        b = rng.choice(4, m.sum(), p=BAND_P[key])
        gross[m] = rng.uniform([BAND_RANGE[x][0] for x in b], [BAND_RANGE[x][1] for x in b]) if m.any() else 0.0
    # employees: lognormal from the CYSTAT median and mean (Cypriots / non-Cypriots)
    emp_m = is_["employee"] & ~w.unemployed
    for mask, (med, mean) in ((emp_m & ~w.expat, p.wage_gross_cy), (emp_m & w.expat, p.wage_gross_foreign)):
        sig = float(np.sqrt(2 * np.log(mean / med)))
        gross[mask] = np.maximum(p.wage_floor_gross, med * np.exp(rng.normal(0, sig, int(mask.sum()))))
    # pensioners: average social insurance pension by sex, no lower than the social pension
    for mask, mean in ((pens & w.female, p.pension_mean_by_sex["female"]), (pens & ~w.female, p.pension_mean_by_sex["male"])):
        sig = 0.35
        gross[mask] = np.maximum(p.pension_floor, mean * np.exp(rng.normal(-sig * sig / 2, sig, int(mask.sum()))))
    gross[w.unemployed] = rng.uniform(400, 700, w.unemployed.sum())
    band = np.digitize(gross, [1000.0, 2500.0, 5000.0]).astype(np.int64)
    w.band = band
    # the account receives net pay: for employees a share of gross, for others the income as is
    w.income = np.where(emp_m, gross * p.net_share_of_gross, gross)
    rev = np.zeros(n)
    rev[is_["business_owner"]] = lograndom(rng, 8000, 60000, is_["business_owner"].sum())
    rev[is_["sme"]] = lograndom(rng, 15000, 250000, is_["sme"].sum())
    w.revenue = rev

    # Channels and digital banking
    dig_p = digital_by_age(p.digital_share_by_age, age)
    dig_p[is_["sme"]] = p.digital_share_sme
    w.digital = rng.random(n) < dig_p
    ch = np.where(rng.random(n) < 0.8, "MOBILE", "WEB").astype(object)
    pens = is_["pensioner"]
    pc = rng.random(n)
    ch[pens] = np.where(pc[pens] < 0.6, "BRANCH", np.where(pc[pens] < 0.9, "MOBILE", "WEB"))
    ch[~w.digital] = "BRANCH"
    ch[is_["sme"]] = np.where(rng.random(is_["sme"].sum()) < 0.6, "WEB", "MOBILE")
    w.channel = ch
    w.web_user = w.digital & ((rng.random(n) < p.web_user_share) | (ch == "WEB") | is_["sme"])

    # Customer tenure at the bank; some are new customers within the period
    years = rng.uniform(0.5, 25, n)
    w.since_t = (t0 - years * 365 * DAY).astype(np.int64)
    new = rng.random(n) < p.new_customer_share
    w.since_t[new] = (t0 + rng.uniform(0, (t1 - t0) * 0.85, new.sum())).astype(np.int64)
    w.since_t = w.since_t - w.since_t % DAY
    ds = np.full(n, np.nan)
    dig_years = np.minimum(rng.uniform(0.3, 9, n), (t0 - w.since_t) / (365 * DAY) + 0.3)
    ds[w.digital] = (t0 - dig_years[w.digital] * 365 * DAY)
    ds = np.maximum(ds, w.since_t.astype(float))
    w.digital_since_t = np.where(w.digital, ds - ds % DAY, np.nan)
    w.start_t = np.maximum(w.since_t, t0)

    res = np.full(n, "CY", dtype=object)
    nonres = rng.random(n) < p.non_cy_residency_share
    res[nonres] = rng.choice(["GR", "GB", "RU", "UA", "IL", "DE", "LB"], nonres.sum())
    w.residency = res
    w.kyc = pick(rng, p.kyc_shares, n)
    elderly = age >= 70
    w.self_declared = elderly & (rng.random(n) < p.self_declared_vulnerability_share_elderly)
    w.protection = np.where(elderly & (rng.random(n) < p.enhanced_mode_share_elderly), "ENHANCED", "STANDARD").astype(object)
    tc = elderly & (rng.random(n) < p.trusted_contact_share_elderly)
    tc_ids = random_ids(rng, "tc_", int(tc.sum()))
    it = iter(tc_ids)
    w.trusted_contact = [next(it) if f else None for f in tc]
    w.prev_victim = rng.random(n) < p.previous_fraud_victim_share
    w.expat_country = np.where(w.expat, pick(rng, params.refdata.expat_country_weights, n), None).astype(object)
    w.tourism = is_["sme"] & (rng.random(n) < p.tourism_share_of_sme)
    w.renter = rng.random(n) < np.array([p.renter_share[x] for x in persona])
    w.is_mule = np.zeros(n, bool)

    # Names
    persons = person_names_for(rng, w)
    w.name = persons

    _demo_overrides(w, rng)
    _accounts(w, rng)
    _shared_parties(w)
    return w


def _band_bounds(key: str) -> tuple[int, int]:
    a, b = key.split("-")
    return int(a), int(b)


def sample_ages(rng: np.random.Generator, bands: dict[str, float], lo: int, hi: int, k: int) -> np.ndarray:
    """Age in [lo, hi] by population band weights (uniform within a band)."""
    if k == 0:
        return np.zeros(0, np.int64)
    ages = np.arange(lo, hi + 1)
    wt = np.zeros(len(ages))
    for key, cnt in bands.items():
        a, b = _band_bounds(key)
        m = (ages >= a) & (ages <= b)
        wt[m] = cnt / (b - a + 1)
    if wt.sum() <= 0:
        return rng.integers(lo, hi + 1, k)
    return ages[rng.choice(len(ages), k, p=wt / wt.sum())]


def digital_by_age(shares: dict[str, float], age: np.ndarray) -> np.ndarray:
    """Share of digital banking users by age band."""
    out = np.full(len(age), np.nan)
    for key, v in shares.items():
        a, b = _band_bounds(key)
        out[(age >= a) & (age <= b)] = v
    last = list(shares.values())[-1]
    return np.where(np.isnan(out), last, out)


def person_names_for(rng: np.random.Generator, w: World) -> list[str]:
    names = R.person_names(rng, w.n, w.female)
    fn = R.foreign_names(rng, w.n)
    comp = R.company_names(rng, w.n)
    out = []
    for i in range(w.n):
        if w.persona[i] == "sme":
            out.append(comp[i])
        elif w.expat[i] or w.residency[i] != "CY":
            out.append(fn[i])
        else:
            out.append(names[i])
    return out


def _demo_overrides(w: World, rng: np.random.Generator) -> None:
    """Demo personas: data-spec "Personas", BUILD.md "Control cases", the generator's docstring."""
    t1 = w.t1
    m, a, s = 0, 1, 2
    # Maria, 78: pensioner, branch customer, using the app for half a year.
    w.age[m], w.female[m], w.employment[m], w.band[m] = 78, True, "RETIRED", 0
    w.income[m] = 950.0
    w.channel[m], w.digital[m], w.web_user[m] = "BRANCH", True, False
    w.since_t[m] = w.t0 - 31 * 365 * DAY
    w.digital_since_t[m] = float(t1 + 14 * HOUR - 183 * DAY - (t1 - 183 * DAY) % DAY)
    w.residency[m], w.kyc[m], w.protection[m] = "CY", "LOW", "STANDARD"
    w.self_declared[m], w.prev_victim[m], w.renter[m], w.expat[m] = False, False, False, False
    w.trusted_contact[m] = None
    w.name[m] = "Maria Georgiou"
    # Andreas, 41: RETAIL, self-employed, mobile, regular suppliers.
    w.age[a], w.female[a], w.employment[a], w.band[a] = 41, False, "SELF_EMPLOYED", 3
    w.income[a], w.revenue[a] = 7000.0, 95000.0
    w.channel[a], w.digital[a], w.web_user[a] = "MOBILE", True, False
    w.since_t[a] = w.t0 - 14 * 365 * DAY
    w.digital_since_t[a] = float(w.t0 - 9 * 365 * DAY)
    w.residency[a], w.kyc[a], w.protection[a] = "CY", "LOW", "STANDARD"
    w.self_declared[a], w.prev_victim[a], w.renter[a], w.expat[a] = False, False, False, False
    w.trusted_contact[a] = None
    w.name[a] = "Andreas Constantinou"
    # Student, 20: account opened 9 days before Maria's payment (requested_at = end of history + 14:05).
    opened = t1 + 14 * HOUR - 9 * DAY
    opened -= opened % DAY
    w.age[s], w.female[s], w.employment[s], w.band[s] = 20, False, "STUDENT", 0
    w.income[s] = 700.0
    w.channel[s], w.digital[s], w.web_user[s] = "MOBILE", True, False
    w.since_t[s] = opened
    w.digital_since_t[s] = float(opened)
    w.residency[s], w.kyc[s], w.protection[s] = "CY", "LOW", "STANDARD"
    w.self_declared[s], w.prev_victim[s], w.renter[s], w.expat[s] = False, False, False, False
    w.trusted_contact[s] = None
    w.name[s] = "Nikos Ioannou"
    w.start_t = np.maximum(w.since_t, w.t0)


def _accounts(w: World, rng: np.random.Generator) -> None:
    p = w.params.population
    n = w.n
    taken: set[str] = set()
    cur = np.zeros(n, np.int64)
    sav = np.full(n, -1, np.int64)
    has_sav = rng.random(n) < np.array([p.savings_share[x] for x in w.persona])
    has_sav[0], has_sav[1], has_sav[2] = True, True, False
    sav_amt = np.array([p.savings_median_eur[x] for x in w.persona]) * np.exp(rng.normal(0, 0.9, n))
    it = iter(random_ids(rng, "acc_", 2 * n, taken))
    demo_acc = {"maria": DEMO_PERSONAS["maria"].account_id, "andreas": DEMO_PERSONAS["andreas"].account_id,
                "mule_student": DEMO_PERSONAS["mule_student"].account_id}
    for i in range(n):
        persona = w.persona[i]
        biz = persona in ("sme", "business_owner")
        acc_type = "BUSINESS" if biz else "CURRENT"
        a_id = demo_acc[w.demo[i]] if w.demo[i] else next(it)
        scale = w.revenue[i] if biz else w.income[i]
        init = float(np.round(scale * rng.uniform(0.4, 2.0) + rng.uniform(50, 400), 2))
        if w.demo[i] == "mule_student":
            init = 0.0
        if w.demo[i] == "maria":
            init = 2650.0
        if w.demo[i] == "andreas":
            init = 120000.0
        if persona == "sme":
            limit = 50000.0
        elif biz:
            limit = 100000.0 if w.demo[i] == "andreas" else 20000.0
        else:
            limit = float(rng.choice([2000.0, 5000.0, 10000.0], p=[0.2, 0.6, 0.2]))
        cur[i] = _add_account(w, i, a_id, acc_type, init, limit, rng)
        if has_sav[i]:
            s_id = MARIA_SAVINGS_ACCOUNT_ID if w.demo[i] == "maria" else next(it)
            amt = 55000.0 if w.demo[i] == "maria" else float(np.round(max(sav_amt[i], 200.0), 2))
            sav[i] = _add_account(w, i, s_id, "SAVINGS", amt, limit, rng)
    w.cur_acc, w.sav_acc = cur, sav


def _add_account(w: World, i: int, a_id: str, acc_type: str, init: float, limit: float,
                 rng: np.random.Generator) -> int:
    P = w.parties
    j = len(w.aid)
    w.aid.append(a_id)
    w.acc_cust.append(i)
    w.acc_type.append(acc_type)
    since = int(w.since_t[i])
    if since < w.t0 and not w.demo[i]:
        opened = since + int(rng.uniform(0, min(3 * 365 * DAY, w.t0 - since - DAY)))
    else:
        opened = since
    w.acc_opened_t.append(opened - opened % DAY)
    w.acc_limit.append(limit)
    w.acc_init.append(init)
    party = int(P.add([w.name[i]], [P.boc], "COMPANY" if w.persona[i] == "sme" else "PERSON", "boc_account", [j])[0])
    w.acc_party.append(party)
    return j


def _shared_parties(w: World) -> None:
    """Shared external counterparties: utilities, pharmacies, employers, institutions, exchanges, EMIs."""
    P = w.parties
    rng = stream(w.seed, "shared-parties")
    cy_banks = [i for i, b in enumerate(P.banks) if b.country == "CY" and b.type == "BANK" and b.weight > 0]
    cy_w = np.array([P.banks[i].weight for i in cy_banks])
    cy_w = cy_w / cy_w.sum()

    def cy(nn: int) -> np.ndarray:
        return np.array(cy_banks)[rng.choice(len(cy_banks), nn, p=cy_w)]

    n = w.n
    sh: dict[str, np.ndarray] = {}
    sh["utility"] = P.add(list(R.UTILITIES), cy(len(R.UTILITIES)), "COMPANY", "utility")
    n_ph = max(4, n // 40)
    ph_names = [R.PHARMACIES[i % 3].format(s=R.SURNAMES[int(x)]) for i, x in enumerate(rng.integers(0, len(R.SURNAMES), n_ph))]
    sh["pharmacy"] = P.add(ph_names, cy(n_ph), "COMPANY", "pharmacy")
    sh["acquirer"] = P.add(list(R.MERCHANT_ACQUIRERS), cy(len(R.MERCHANT_ACQUIRERS)), "COMPANY", "acquirer")
    sh["employer"] = P.add(R.company_names(rng, max(5, n // 15)), cy(max(5, n // 15)), "COMPANY", "employer")
    sh["social"] = P.add(["Social Insurance Services"], cy(1), "COMPANY", "social")
    sh["tax"] = P.add(["Tax Department"], cy(1), "COMPANY", "tax")
    sh["atm"] = P.add(["BoC ATM"], [P.boc], "COMPANY", "atm")
    sh["loans"] = P.add(["BoC Consumer Loans"], [P.boc], "COMPANY", "loans")
    vasp = P.by_type("CRYPTO_VASP")
    sh["vasp"] = P.add([P.banks[b].name for b in vasp for _ in range(2)], [b for b in vasp for _ in range(2)], "COMPANY", "vasp")
    n_sup = max(10, n // 6)
    foreign_banks = [i for i, b in enumerate(P.banks) if b.country in ("GR", "DE", "GB") and b.type == "BANK"]
    sup_banks = np.where(rng.random(n_sup) < 0.15, rng.choice(foreign_banks, n_sup), cy(n_sup))
    w.supplier_pool = P.add(R.company_names(rng, n_sup), sup_banks, "COMPANY", "supplier")
    sh["client"] = P.add(R.company_names(rng, max(10, n // 6)), cy(max(10, n // 6)), "COMPANY", "client")
    sh["dealer"] = P.add([f"{x} Motors Ltd" for x in rng.choice(R.COMPANY_A, max(4, n // 100))], cy(max(4, n // 100)), "COMPANY", "dealer")
    sh["realestate"] = P.add([f"{x} Properties Ltd" for x in rng.choice(R.COMPANY_A, max(4, n // 100))], cy(max(4, n // 100)), "COMPANY", "realestate")
    brokers = [i for i, b in enumerate(P.banks) if b.country in ("DE", "GB", "MT", "LT") and b.type in ("BANK", "NEOBANK")]
    sh["broker"] = P.add(R.foreign_company_names(rng, 6), rng.choice(brokers, 6), "COMPANY", "broker")
    w.shared = sh
