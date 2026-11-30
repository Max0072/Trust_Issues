"""Honest customer behaviour: incomes, spending, payees, honest "fraud-like" payments."""

from __future__ import annotations

import numpy as np

from datalab.synth.core import (
    CT, DAY, HOUR, MIN, PAYEE_ESTABLISHED, PAYEE_NEW_HONEST, PT, Ops, hour_times, lograndom, stream,
)
from datalab.synth.population import World
from datalab.synth import refdata as R


# --- Schedules ----------------------------------------------------------------


# Neobanks and EMIs with a confirmed directory record (ref.institution.*): Revolut, N26, Wise, Paysera, bunq.
FINTECH_CODES = ("LT:32500", "DE:10011001", "BE:967", "LT:35000", "NL:BUNQ")


def poisson_times(rng: np.random.Generator, rows: np.ndarray, rate_per_day: np.ndarray | float,
                  start: np.ndarray, end: np.ndarray, lo: float = 8, hi: float = 21) -> tuple[np.ndarray, np.ndarray]:
    """A Poisson stream of events per row: (row index, moment)."""
    rows = np.asarray(rows, np.int64)
    start = np.asarray(start, np.int64)
    end = np.asarray(end, np.int64)
    dur = np.maximum(end - start, 0)
    k = rng.poisson(np.asarray(rate_per_day, float) * dur / DAY)
    idx = np.repeat(np.arange(len(rows)), k)
    t = start[idx] + (rng.random(len(idx)) * dur[idx]).astype(np.int64)
    t = hour_times(rng, t - t % DAY, lo, hi)
    keep = (t >= start[idx]) & (t < end[idx])
    return rows[idx[keep]], t[keep]


def monthly_times(rng: np.random.Generator, rows: np.ndarray, start: np.ndarray, end: np.ndarray,
                  lo: float = 7, hi: float = 20, period_days: float = 30.4, jitter_days: float = 1.5,
                  first: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Regular events once every period_days, with jitter."""
    rows = np.asarray(rows, np.int64)
    start = np.asarray(start, np.int64)
    end = np.asarray(end, np.int64)
    if len(rows) == 0:
        return rows, np.zeros(0, np.int64)
    span = int(np.max(end - start)) if len(rows) else 0
    kmax = int(span / (period_days * DAY)) + 2
    f = start + (rng.random(len(rows)) * period_days * DAY).astype(np.int64) if first is None else first
    grid = f[:, None] + (np.arange(kmax) * period_days * DAY).astype(np.int64)[None, :]
    grid = grid + rng.normal(0, jitter_days * DAY, grid.shape).astype(np.int64)
    rr = np.repeat(np.arange(len(rows)), kmax)
    t = grid.ravel()
    t = hour_times(rng, t - t % DAY, lo, hi)
    keep = (t >= start[rr]) & (t < end[rr])
    return rows[rr[keep]], t[keep]


def _round_some(rng: np.random.Generator, x: np.ndarray, share: float, step: float = 10.0) -> np.ndarray:
    r = rng.random(len(x)) < share
    out = np.round(x, 2)
    out[r] = np.maximum(step, np.round(x[r] / step) * step)
    return out


# --- Main builder --------------------------------------------------------------


def honest_ops(w: World, ops: Ops) -> dict[str, np.ndarray]:
    """All honest operations. Returns helper structures (friends etc.) for other stages."""
    hp = w.params.honest
    P = w.parties
    rng = stream(w.seed, "honest")
    n = w.n
    pool = w.random_pool()
    end = np.full(n, w.t1, np.int64)
    start = w.start_t.astype(np.int64)
    persona = w.persona
    cur = w.cur_acc
    cur_party = np.array([w.acc_party[a] for a in cur], np.int64)
    retail = pool[w.ctype[pool] == "RETAIL"]
    sme = pool[persona[pool] == "sme"]
    bo = pool[persona[pool] == "business_owner"]
    pens = pool[persona[pool] == "pensioner"]
    stud = pool[persona[pool] == "student"]
    empl = pool[(persona[pool] == "employee")]
    cy_banks = [i for i, b in enumerate(P.banks) if b.country == "CY" and b.type == "BANK" and b.weight > 0]
    cy_w = np.array([P.banks[i].weight for i in cy_banks])
    cy_w = cy_w / cy_w.sum()

    fintech = [i for i, b in enumerate(P.banks) if b.code in FINTECH_CODES]

    def cy(k: int) -> np.ndarray:
        out = np.array(cy_banks, np.int64)[rng.choice(len(cy_banks), k, p=cy_w)]
        if hp.person_payee_fintech_share > 0 and fintech and k:  # some honest payees are at neobanks and EMIs
            m = rng.random(k) < hp.person_payee_fintech_share
            out[m] = np.array(fintech, np.int64)[rng.integers(0, len(fintech), int(m.sum()))]
        return out

    def digital_flag(rows: np.ndarray, share: float = 1.0) -> np.ndarray:
        return w.digital[rows] & (rng.random(len(rows)) < share)

    # 1. Incomes --------------------------------------------------------------
    sal = empl[~w.unemployed[empl]]
    emp_of = w.shared["employer"][rng.integers(0, len(w.shared["employer"]), n)]
    r, t = monthly_times(rng, sal, start[sal], end[sal], 8, 11, jitter_days=0.8)
    ops.add("salary", t=t, src_party=emp_of[r], dst=cur[r], amount=np.round(w.income[r] * rng.uniform(0.97, 1.03, len(r)), 2),
            ptype=PT["SEPA_CT"], cat=CT["SALARY"], remit=ops.remit(["Salary"] * len(r)))
    une = empl[w.unemployed[empl]]
    r, t = monthly_times(rng, une, start[une], end[une], 8, 11, jitter_days=0.5)
    ops.add("benefit", t=t, src_party=w.shared["social"][0], dst=cur[r], amount=np.round(w.income[r], 2),
            ptype=PT["SEPA_CT"], cat=CT["OTHER"], remit=ops.remit(["Unemployment benefit"] * len(r)))
    pen = np.concatenate([pens, [w.idx("maria")]])
    r, t = monthly_times(rng, pen, start[pen], end[pen], 7, 10, jitter_days=0.3)
    ops.add("pension", t=t, src_party=w.shared["social"][0], dst=cur[r], amount=np.round(w.income[r], 2),
            ptype=PT["SEPA_CT"], cat=CT["PENSION"], remit=ops.remit(["Pension"] * len(r)))
    # students: parents (external or BoC customers) and side jobs
    parents_ext = P.add(R.person_names(rng, len(stud)), cy(len(stud)), "PERSON", "parent")
    r, t = monthly_times(rng, np.arange(len(stud)), start[stud], end[stud], 9, 20)
    ops.add("allowance", t=t, src_party=parents_ext[r], dst=cur[stud[r]], amount=_round_some(rng, w.income[stud[r]] * rng.uniform(0.4, 0.6, len(r)), 0.7, 50),
            cat=CT["TRANSFER"], remit=ops.remit([None] * len(r)))
    pt_job = stud[rng.random(len(stud)) < 0.4]
    r, t = monthly_times(rng, pt_job, start[pt_job], end[pt_job], 8, 11)
    ops.add("student_job", t=t, src_party=emp_of[r], dst=cur[r], amount=np.round(w.income[r] * rng.uniform(0.35, 0.55, len(r)), 2),
            ptype=PT["SEPA_CT"], cat=CT["SALARY"], remit=ops.remit(["Salary"] * len(r)))
    # business: clients pay (self-employed and SME; an SME has 10–40 regular payers)
    for group, kmin, kmax, r_lo, r_hi in ((bo, 4, 15, 0.5, 2.5), (sme, hp.sme_regular_payers[0], hp.sme_regular_payers[1], 0.2, 1.2)):
        if len(group) == 0:
            continue
        k = rng.integers(kmin, kmax + 1, len(group))
        rows = np.repeat(np.arange(len(group)), k)
        payer_pool = w.shared["client"]
        payer = payer_pool[rng.integers(0, len(payer_pool), len(rows))]
        rate = rng.uniform(r_lo, r_hi, len(rows)) / 30.4
        cust = group[rows]
        rate_sum = np.bincount(rows, weights=rate, minlength=len(group))
        rr, t = poisson_times(rng, np.arange(len(rows)), rate, start[cust], end[cust], 8, 18)
        c = cust[rr]
        share_rev = np.where(w.tourism[c], 0.6, 1.0)
        amt = w.revenue[c] * share_rev / (rate_sum[rows[rr]] * 30.4) * np.exp(rng.normal(0, 0.45, len(rr)))
        ops.add("client_income", t=t, src_party=payer[rr], dst=cur[c], amount=np.round(amt, 2), ptype=PT["SEPA_CT"],
                cat=CT["OTHER"], remit=ops.remit([f"INV-{x}" for x in rng.integers(1000, 99999, len(rr))]))
    tour = sme[w.tourism[sme]]
    rr, t = poisson_times(rng, tour, hp.tourism_new_senders_per_week / 7, start[tour], end[tour], 6, 23)
    if len(rr):
        fb = [i for i, b in enumerate(P.banks) if b.country in ("GB", "DE", "GR", "PL", "RO") and b.type in ("BANK", "NEOBANK")]
        guests = P.add(R.foreign_names(rng, len(rr)), rng.choice(fb, len(rr)), "PERSON", "guest")
        amt = lograndom(rng, 150, 3000, len(rr))
        ops.add("tourism_guest", t=t, src_party=guests, dst=cur[rr], amount=_round_some(rng, amt, 0.5, 10),
                cat=CT["OTHER"], remit=ops.remit([rng.choice(["Booking deposit", "Villa rental", None, "Reservation"]) for _ in rr]))

    # 2. Card spending and cash -----------------------------------------------
    budget = np.where(np.isin(persona, ["sme"]), w.revenue * 0.02, w.income * rng.uniform(0.85, 1.05, n))
    # number of purchases: card budget / average ticket (Central Bank of Cyprus fact), the same average ticket for all
    card_rate = np.maximum(budget * hp.card_budget_share / hp.card_avg_ticket_eur, 1.0) / 30.4
    rows = pool
    r, t = poisson_times(rng, rows, card_rate[rows], start[rows], end[rows], 8, 22)
    # mix of POS (€38) and online (€129): lognormal with mean = the average ticket
    amt = hp.card_avg_ticket_eur * np.exp(rng.normal(-0.75 ** 2 / 2, 0.75, len(r)))
    ops.add("card", t=t, src=cur[r], dst_party=w.shared["acquirer"][rng.integers(0, 3, len(r))], amount=np.round(np.maximum(amt, 1.0), 2),
            ptype=PT["CARD"], cat=np.where(rng.random(len(r)) < 0.6, CT["GROCERIES"], CT["OTHER"]))
    rows = pool[w.ctype[pool] == "RETAIL"]
    r, t = poisson_times(rng, rows, hp.atm_per_month / 30.4, start[rows], end[rows], 8, 22)
    # withdrawal: €390 on average (Central Bank of Cyprus), per customer proportional to budget (mean over all = 390)
    mean_budget = float(np.mean(budget[rows])) if len(rows) else 1.0
    scale = np.clip(budget[r] / mean_budget, 0.15, 3.0)
    amt = np.maximum(20, np.round(hp.atm_avg_eur * scale * np.exp(rng.normal(-0.5 ** 2 / 2, 0.5, len(r))) / 20) * 20)
    ops.add("atm", t=t, src=cur[r], dst_party=w.shared["atm"][0], amount=amt, ptype=PT["CARD"], cat=CT["CASH_WITHDRAWAL"], flex=True,
            round100=True, min_amt=20.0)

    # 3. Utilities -------------------------------------------------------------
    rows = retail
    k_util = rng.integers(2, 4, len(rows))
    rr = np.repeat(np.arange(len(rows)), k_util)
    util = w.shared["utility"][rng.integers(0, len(w.shared["utility"]), len(rr))]
    cust = rows[rr]
    digital = w.digital[cust] & (rng.random(len(rr)) < hp.digital_utilities_share)
    base_amt = rng.uniform(30, 150, len(rr))
    i2, t = monthly_times(rng, np.arange(len(rr)), start[cust], end[cust], 9, 20, jitter_days=3)
    c = cust[i2]
    ops.add("utilities", t=t, src=cur[c], dst_party=util[i2], amount=np.round(base_amt[i2] * rng.uniform(0.8, 1.25, len(i2)), 2),
            cat=CT["UTILITIES"], digital=digital[i2],
            remit=ops.remit([f"Bill {x}" for x in rng.integers(100000, 999999, len(i2))]))

    # 4. Rent -----------------------------------------------------------------
    rent = retail[w.renter[retail]]
    boc_landlord_pool = pool[np.isin(persona[pool], ["pensioner", "business_owner", "employee"])]
    is_boc = rng.random(len(rent)) < 0.3
    landlord = np.where(is_boc, cur_party[boc_landlord_pool[rng.integers(0, len(boc_landlord_pool), len(rent))]],
                        P.add(R.person_names(rng, len(rent)), cy(len(rent)), "PERSON", "landlord"))
    landlord_cust = np.array([w.acc_cust[P.acc[int(x)]] if P.acc[int(x)] >= 0 else -1 for x in landlord], np.int64)
    landlord = np.where(landlord_cust == rent, P.add(R.person_names(rng, len(rent)), cy(len(rent)), "PERSON", "landlord"), landlord)
    rent_amt = np.clip(w.income[rent] * rng.uniform(0.25, 0.38, len(rent)), 350, 1800)
    dig = w.digital[rent] & (rng.random(len(rent)) < 0.45)
    i2, t = monthly_times(rng, np.arange(len(rent)), start[rent], end[rent], 8, 12, jitter_days=1)
    ops.add("rent", t=t, src=cur[rent[i2]], dst_party=landlord[i2], dst=_acc_of(w, landlord[i2]), amount=np.round(rent_amt[i2], 0),
            cat=CT["RENT"], digital=dig[i2], remit=ops.remit(["Rent"] * len(i2)))

    # 5. Friends: outgoing P2P ---------------------------------------------------
    kf = 8
    friends = np.full((n, kf), -1, np.int64)
    p2p_pool = pool[w.ctype[pool] == "RETAIL"]
    for i in range(kf):
        boc_f = rng.random(n) < hp.p2p_friend_boc_share
        cand = cur_party[p2p_pool[rng.integers(0, len(p2p_pool), n)]]
        ext = P.add(R.person_names(rng, n), cy(n), "PERSON", "friend")
        friends[:, i] = np.where(boc_f, cand, ext)
    for i in range(n):  # no transfers to oneself
        own = cur_party[i]
        friends[i][friends[i] == own] = -1
    p2p_rate = np.array([hp.p2p_per_month[x] for x in persona]) / 30.4
    rows = p2p_pool
    r, t = poisson_times(rng, rows, p2p_rate[rows], start[rows], end[rows], 9, 23)
    kf_i = rng.integers(3, kf + 1, n)
    col = (rng.random(len(r)) * kf_i[r]).astype(int)
    dst_party = friends[r, col]
    ok = dst_party >= 0
    r, t, dst_party = r[ok], t[ok], dst_party[ok]
    new_friend = rng.random(len(r)) < 0.08
    nf = P.add(R.person_names(rng, int(new_friend.sum())), cy(int(new_friend.sum())), "PERSON", "friend")
    dst_party = dst_party.copy()
    dst_party[new_friend] = nf
    amt = _round_some(rng, lograndom(rng, 10, 300, len(r)), hp.round_amount_p2p, 5)
    ops.add("p2p", t=t, src=cur[r], dst_party=dst_party, dst=_acc_of(w, dst_party), amount=amt, cat=CT["TRANSFER"],
            digital=w.digital[r], channel=np.where(w.digital[r], -1, 2), payee_mode=np.where(new_friend, PAYEE_NEW_HONEST, PAYEE_ESTABLISHED),
            remit=ops.remit([rng.choice([None, None, "dinner", "thanks", "birthday", "tickets", "rent share", "gift"]) for _ in r]))
    # incoming from friends for students (data-spec: they continue after recruitment too) and "chipping in"
    rr, t = poisson_times(rng, stud, hp.student_incoming_friends_per_month / 30.4, start[stud], end[stud], 10, 23)
    src_f = P.add(R.person_names(rng, len(rr)), cy(len(rr)), "PERSON", "friend")
    ops.add("student_in", t=t, src_party=src_f, dst=cur[rr], amount=_round_some(rng, lograndom(rng, 5, 150, len(rr)), 0.6, 5),
            cat=CT["TRANSFER"], remit=ops.remit([rng.choice([None, "dinner", "pizza", "share"]) for _ in rr]))
    many = stud[rng.random(len(stud)) < hp.student_many_senders_share]
    rr, t = poisson_times(rng, many, 2.0 / 7, start[many], end[many], 10, 23)
    src_f = P.add(R.person_names(rng, len(rr)), cy(len(rr)), "PERSON", "friend")
    ops.add("student_many", t=t, src_party=src_f, dst=cur[rr], amount=_round_some(rng, lograndom(rng, 5, 80, len(rr)), 0.6, 5),
            cat=CT["TRANSFER"], remit=ops.remit([rng.choice([None, "trip", "party", "share", "books"]) for _ in rr]))

    # 6. Savings --------------------------------------------------------------
    has_sav = pool[(w.sav_acc[pool] >= 0)]
    dep = has_sav[rng.random(len(has_sav)) < hp.savings_deposit_share]
    r, t = monthly_times(rng, dep, start[dep], end[dep], 9, 21, jitter_days=2)
    amt = np.round(w.income[r] * rng.uniform(0.03, 0.12, len(r)) / 10) * 10 + 10
    ops.add("savings_deposit", t=t, src=cur[r], dst=w.sav_acc[r], src_party=cur_party[r],
            dst_party=np.array([w.acc_party[a] for a in w.sav_acc[r]], np.int64), amount=amt, cat=CT["OWN_TRANSFER"],
            ptype=PT["INTERNAL"], digital=w.digital[r] & (rng.random(len(r)) < 0.7))
    r, t = poisson_times(rng, has_sav, hp.savings_withdraw_per_month / 30.4, start[has_sav], end[has_sav], 9, 21)
    ops.add("savings_withdraw", t=t, src=w.sav_acc[r], dst=cur[r], src_party=np.array([w.acc_party[a] for a in w.sav_acc[r]], np.int64),
            dst_party=cur_party[r], share=rng.uniform(0.05, 0.4, len(r)), round100=True, cat=CT["OWN_TRANSFER"], ptype=PT["INTERNAL"],
            digital=w.digital[r] & (rng.random(len(r)) < 0.7), min_amt=50.0)

    # 7. Pharmacies for pensioners -----------------------------------------------
    k = rng.integers(1, 3, len(pens))
    rr = np.repeat(np.arange(len(pens)), k)
    ph = w.shared["pharmacy"][rng.integers(0, len(w.shared["pharmacy"]), len(rr))]
    cust = pens[rr]
    i2, t = poisson_times(rng, np.arange(len(rr)), 1.2 / 30.4, start[cust], end[cust], 9, 19)
    c = cust[i2]
    ops.add("pharmacy", t=t, src=cur[c], dst_party=ph[i2], amount=np.round(lograndom(rng, 10, 120, len(i2)), 2),
            cat=CT["OTHER"], digital=digital_flag(c, 0.7), channel=-1)

    # 8. Business: suppliers, salaries, taxes -----------------------------------------
    sme_party = cur_party[sme] if len(sme) else np.zeros(0, np.int64)
    supplier_links: dict[int, list[tuple[int, float]]] = {}
    for group, kmin, kmax, share_lo, share_hi, r_lo, r_hi in ((bo, 5, 15, 0.5, 0.7, 0.2, 1.0), (sme, 10, 40, 0.4, 0.55, 0.1, 0.6)):
        if len(group) == 0:
            continue
        k = rng.integers(kmin, kmax + 1, len(group))
        rows = np.repeat(np.arange(len(group)), k)
        cust = group[rows]
        internal = (rng.random(len(rows)) < 0.15) & (len(sme_party) > 0)
        sup = np.where(internal, sme_party[rng.integers(0, max(1, len(sme_party)), len(rows))] if len(sme_party) else -1,
                       w.supplier_pool[rng.integers(0, len(w.supplier_pool), len(rows))])
        sup = np.where(sup == cur_party[cust], w.supplier_pool[rng.integers(0, len(w.supplier_pool), len(rows))], sup)
        rate = rng.uniform(r_lo, r_hi, len(rows)) / 30.4
        rate_sum = np.bincount(rows, weights=rate, minlength=len(group))
        rr, t = poisson_times(rng, np.arange(len(rows)), rate, start[cust], end[cust], 8, 18)
        c = cust[rr]
        spend = w.revenue[c] * rng.uniform(share_lo, share_hi, len(group))[rows[rr]]
        amt = spend / (rate_sum[rows[rr]] * 30.4) * np.exp(rng.normal(0, 0.35, len(rr)))
        _supplier_ops(w, ops, rng, rr, c, sup[rr], t, amt, (rows, cust, sup))
        typical = np.bincount(rr, weights=amt, minlength=len(rows)) / np.maximum(1, np.bincount(rr, minlength=len(rows)))
        for j in np.flatnonzero(np.bincount(rr, minlength=len(rows)) > 0):
            supplier_links.setdefault(int(cust[j]), []).append((int(sup[j]), float(typical[j])))
    # salaries to SME employees
    if len(sme):
        k = rng.integers(2, 16, len(sme))
        rows = np.repeat(np.arange(len(sme)), k)
        staff = P.add(R.person_names(rng, len(rows)), cy(len(rows)), "PERSON", "staff")
        cust = sme[rows]
        pay = np.clip(w.revenue[cust] * rng.uniform(0.15, 0.3, len(rows)) / k[rows], 900, 4000)
        i2, t = monthly_times(rng, np.arange(len(rows)), start[cust], end[cust], 9, 14, jitter_days=0.5)
        ops.add("payroll", t=t, src=cur[cust[i2]], dst_party=staff[i2], amount=np.round(pay[i2] * rng.uniform(0.98, 1.02, len(i2)), 2),
                cat=CT["SALARY"], digital=w.digital[cust[i2]], remit=ops.remit(["Salary"] * len(i2)))
    biz = np.concatenate([bo, sme])
    i2, t = monthly_times(rng, biz, start[biz], end[biz], 9, 16, jitter_days=2)
    ops.add("tax", t=t, src=cur[i2], dst_party=w.shared["tax"][0], amount=np.round(w.revenue[i2] * rng.uniform(0.04, 0.09, len(i2)), 2),
            cat=CT["OTHER"], digital=w.digital[i2], flex=True,
            remit=ops.remit([rng.choice(["VAT payment", "Income tax instalment", "Tax payment"]) for _ in i2]))
    i2, t = monthly_times(rng, biz, start[biz], end[biz], 9, 16, jitter_days=2)
    ops.add("social_ins", t=t, src=cur[i2], dst_party=w.shared["social"][0], amount=np.round(w.revenue[i2] * rng.uniform(0.01, 0.03, len(i2)), 2),
            cat=CT["OTHER"], digital=w.digital[i2], flex=True, remit=ops.remit(["Social insurance contribution"] * len(i2)))

    # 9. Large first payments (car, deposit) ----------------------------------------
    _large_first(w, ops, rng, retail, cur_party)
    # 10. Honest small transfers to exchanges, EMIs, abroad -----------------------------
    _small_crypto(w, ops, rng, pool)
    # 11. Expats send money to family -------------------------------------------------
    ex = pool[w.expat[pool]]
    if len(ex):
        fam_banks = np.array([rng.choice(P.by_country(c)) for c in w.expat_country[ex]], np.int64)
        fam = P.add(R.foreign_names(rng, len(ex)), fam_banks, "PERSON", "family")
        i2, t = monthly_times(rng, np.arange(len(ex)), start[ex], end[ex], 10, 22, jitter_days=4)
        c = ex[i2]
        lo_, hi_ = hp.expat_remittance_amount
        ops.add("expat", t=t, src=cur[c], dst_party=fam[i2], amount=_round_some(rng, rng.uniform(lo_, hi_, len(i2)), 0.7, 50),
                cat=CT["TRANSFER"], digital=w.digital[c], remit=ops.remit([rng.choice(["family support", None, "for mom", "school fees"]) for _ in i2]),
                flex=True)
    # 12. Honest investors -------------------------------------------------------
    inv_pool = pool[np.isin(persona[pool], ["employee", "business_owner"]) & w.digital[pool]]
    inv = inv_pool[rng.random(len(inv_pool)) < hp.honest_investor_share]
    if len(inv):
        br = w.shared["broker"][rng.integers(0, len(w.shared["broker"]), len(inv))]
        i2, t = poisson_times(rng, np.arange(len(inv)), 0.8 / 30.4, start[inv], end[inv], 9, 23)
        c = inv[i2]
        new = rng.random(len(inv)) < 0.3
        ops.add("investor", t=t, src=cur[c], dst_party=br[i2], amount=_round_some(rng, lograndom(rng, 200, 5000, len(i2)), 0.8, 100),
                cat=CT["OTHER"], digital=True, flex=True, payee_mode=np.where(new[i2], PAYEE_NEW_HONEST, PAYEE_ESTABLISHED),
                remit=ops.remit([rng.choice(["investment account top-up", "Brokerage deposit", None, "Trading account"]) for _ in i2]))
    # 13. Purchases from private individuals ------------------------------------------
    mk = pool[(w.ctype[pool] == "RETAIL") & w.digital[pool]]
    r, t = poisson_times(rng, mk, hp.marketplace_per_month / 30.4, start[mk], end[mk], 9, 23)
    if len(r):
        emi = P.by_type("EMI")
        banks = np.where(rng.random(len(r)) < 0.2, rng.choice(emi, len(r)), cy(len(r)))
        boc_seller = rng.random(len(r)) < 0.25
        seller = np.where(boc_seller, cur_party[p2p_pool[rng.integers(0, len(p2p_pool), len(r))]],
                          P.add(R.person_names(rng, len(r)), banks, "PERSON", "seller"))
        seller = np.where(seller == cur_party[r], P.add(R.person_names(rng, len(r)), cy(len(r)), "PERSON", "seller"), seller)
        ops.add("marketplace", t=t, src=cur[r], dst_party=seller, dst=_acc_of(w, seller), amount=_round_some(rng, lograndom(rng, 20, 800, len(r)), 0.6, 10),
                cat=CT["TRANSFER"], digital=True, flex=True, payee_mode=PAYEE_NEW_HONEST,
                remit=ops.remit([rng.choice([None, "order", "deposit", "bike", "sofa", "phone", "tickets"]) for _ in r]))
    # 14. Honest fast move of salary to an exchange ----------------------------------------
    cp = empl[rng.random(len(empl)) < hp.honest_crypto_passthrough_share]
    if len(cp):
        v = w.shared["vasp"][rng.integers(0, len(w.shared["vasp"]), len(cp))]
        i2, t = monthly_times(rng, np.arange(len(cp)), start[cp], end[cp], 12, 22, jitter_days=1)
        c = cp[i2]
        ops.add("crypto_saver", t=t, src=cur[c], dst_party=v[i2], share=rng.uniform(0.3, 0.8, len(i2)), round100=True, min_amt=50.0,
                cat=CT["OTHER"], digital=w.digital[c], remit=ops.remit([rng.choice([None, "BTC purchase", "top up"]) for _ in i2]))
    # 15. Honest limit increase --------------------------------------------------------
    lr_rows, lr_t = poisson_times(rng, pool, hp.limit_raise_per_month / 30.4, start[pool], end[pool], 9, 22)
    for c, tt in zip(lr_rows, lr_t):
        a = int(cur[c])
        w.acc_limit_changed[a] = max(w.acc_limit_changed.get(a, 0), int(tt))

    _demo_ops(w, ops, rng, cur_party)
    return {"friends": friends, "cur_party": cur_party, "supplier_links": supplier_links}


def _acc_of(w: World, parties: np.ndarray) -> np.ndarray:
    acc = np.asarray(w.parties.acc, np.int64)
    return acc[np.asarray(parties, np.int64)]


def _supplier_ops(w: World, ops: Ops, rng: np.random.Generator, rr: np.ndarray, c: np.ndarray, sup: np.ndarray,
                  t: np.ndarray, amt: np.ndarray, links: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Payments to suppliers; some suppliers honestly change banks (a new IBAN under the same name)."""
    hp = w.params.honest
    P = w.parties
    cur = w.cur_acc
    rows, cust, sups = links
    change = rng.random(len(rows)) < hp.supplier_iban_change_share
    change_t = w.t0 + (rng.random(len(rows)) * (w.t1 - w.t0)).astype(np.int64)
    cy_other = [i for i, b in enumerate(P.banks) if b.country == "CY" and b.type == "BANK" and b.code != "CY:002"]
    new_party = np.full(len(rows), -1, np.int64)
    for j in np.flatnonzero(change):
        if P.acc[int(sups[j])] >= 0:
            change[j] = False
            continue
        new_party[j] = P.add_same_name(int(sups[j]), int(rng.choice(cy_other)), P.name[int(sups[j])], "supplier_new_iban")
    # rr: index of the (customer, supplier) relation for each operation
    switched = change[rr] & (t >= change_t[rr])
    dst_party = np.where(switched, new_party[rr], sup)
    first_switched = np.zeros(len(rr), bool)
    seen: set[int] = set()
    order = np.argsort(t, kind="stable")
    for i in order:
        if switched[i] and rr[i] not in seen:
            seen.add(int(rr[i]))
            first_switched[i] = True
    vop = np.where(first_switched & (rng.random(len(rr)) < hp.supplier_iban_change_vop_close), 1, -1)
    ops.add("supplier", t=t, src=cur[c], dst_party=dst_party, dst=_acc_of(w, dst_party), amount=np.round(amt, 2),
            cat=CT["SUPPLIER"], digital=w.digital[c], flex=True, min_amt=100.0,
            payee_mode=np.where(switched, PAYEE_NEW_HONEST, PAYEE_ESTABLISHED), vop=vop,
            vop_override=vop == 1, pasted=np.where(switched, 1, -1),
            remit=ops.remit([f"INV {x}" for x in rng.integers(10000, 999999, len(rr))]))


def _large_first(w: World, ops: Ops, rng: np.random.Generator, retail: np.ndarray, cur_party: np.ndarray) -> None:
    """A large first payment to a new payee: a car, a flat deposit, renovation."""
    hp = w.params.honest
    P = w.parties
    elig = retail[w.digital[retail]]
    rate = hp.large_first_payment_per_100_per_45d / 100 / 45
    r, t = poisson_times(rng, elig, rate, w.start_t[elig] + 7 * DAY, np.full(len(elig), w.t1), 9, 19)
    if len(r) == 0:
        return
    kind = rng.choice(["car_dealer", "car_private", "flat_deposit", "renovation"], len(r), p=[0.35, 0.2, 0.3, 0.15])
    cy_other = [i for i, b in enumerate(P.banks) if b.country == "CY" and b.type == "BANK" and b.weight > 0]
    pay_party = np.empty(len(r), np.int64)
    for j, k in enumerate(kind):
        if k == "car_dealer":
            pay_party[j] = w.shared["dealer"][rng.integers(0, len(w.shared["dealer"]))]
        elif k == "flat_deposit":
            pay_party[j] = (w.shared["realestate"][rng.integers(0, len(w.shared["realestate"]))] if rng.random() < 0.5
                            else P.add(R.person_names(rng, 1), [int(rng.choice(cy_other))], "PERSON", "seller")[0])
        else:
            pay_party[j] = P.add(R.person_names(rng, 1) if k == "car_private" else R.company_names(rng, 1),
                                 [int(rng.choice(cy_other))], "PERSON" if k == "car_private" else "COMPANY", "seller")[0]
    cur = w.cur_acc
    sav = w.sav_acc
    group = (np.arange(len(r)) + 10_000_000).astype(np.int64)
    # moving savings before the purchase
    mv = (sav[r] >= 0) & (rng.random(len(r)) < hp.large_first_savings_move_share)
    if mv.any():
        tm = t[mv] - rng.uniform(5 * MIN, 3 * DAY, mv.sum()).astype(np.int64)
        ops.add("large_savings_move", t=tm, src=sav[r[mv]], dst=cur[r[mv]],
                src_party=np.array([w.acc_party[a] for a in sav[r[mv]]], np.int64), dst_party=cur_party[r[mv]],
                share=rng.uniform(0.5, 1.0, mv.sum()), round100=True, cat=CT["OWN_TRANSFER"], ptype=PT["INTERNAL"], digital=True,
                min_amt=100.0)
    loan = rng.random(len(r)) < hp.large_first_loan_share
    if loan.any():
        tl = t[loan] - rng.uniform(1 * HOUR, 5 * DAY, loan.sum()).astype(np.int64)
        ops.add("large_loan", t=tl, src_party=w.shared["loans"][0], dst=cur[r[loan]],
                amount=np.round(lograndom(rng, 3000, 25000, loan.sum()), -2), cat=CT["LOAN_DISBURSEMENT"], ptype=PT["INTERNAL"])
    # a €1 test before the large payment
    test = rng.random(len(r)) < hp.large_first_test_transfer_share
    if test.any():
        ops.add("large_test", t=t[test] - rng.uniform(2 * MIN, 30 * MIN, test.sum()).astype(np.int64), src=cur[r[test]],
                dst_party=pay_party[test], amount=1.0, cat=CT["TRANSFER"], digital=True, payee_mode=PAYEE_NEW_HONEST,
                session_group=group[test], remit=ops.remit(["test"] * int(test.sum())))
    # limit raised before the payment
    lim = rng.random(len(r)) < 0.5
    for c, tt in zip(r[lim], t[lim]):
        a = int(cur[c])
        w.acc_limit_changed[a] = max(w.acc_limit_changed.get(a, 0), int(tt - rng.uniform(5 * MIN, 2 * DAY)))
    lo, hi = hp.large_first_balance_share
    remit = {"car_dealer": ["car purchase", None, "Invoice car"], "car_private": ["car", None, "car payment"],
             "flat_deposit": ["deposit apartment", "reservation deposit", None], "renovation": ["renovation", None, "advance payment"]}
    ops.add("large_first", t=t, src=cur[r], dst_party=pay_party, dst=_acc_of(w, pay_party), share=rng.uniform(lo, hi, len(r)),
            round100=rng.random(len(r)) < 0.7, cat=np.where(np.isin(kind, ["car_dealer", "renovation"]), CT["OTHER"], CT["TRANSFER"]),
            digital=True, payee_mode=PAYEE_NEW_HONEST, min_amt=2000.0, session_group=np.where(test, group, -1),
            limit_sess=(lim & (rng.random(len(r)) < 0.3)).astype(int),
            remit=ops.remit([remit[k][int(rng.integers(0, 3))] for k in kind]))


def _small_crypto(w: World, ops: Ops, rng: np.random.Generator, pool: np.ndarray) -> None:
    hp = w.params.honest
    P = w.parties
    elig = pool[np.isin(w.persona[pool], ["employee", "student"]) & w.digital[pool]]
    users = elig[rng.random(len(elig)) < hp.small_crypto_share]
    if len(users) == 0:
        return
    in_eval = rng.random(len(users)) < hp.small_crypto_start_in_eval_share
    eval_start = w.t1 - w.params.period.eval_days * DAY
    st = np.where(in_eval, eval_start + (rng.random(len(users)) * 40 * DAY).astype(np.int64),
                  np.maximum(w.start_t[users], w.t0 + (rng.random(len(users)) * (eval_start - w.t0)).astype(np.int64)))
    kind = rng.choice(["vasp", "emi", "foreign"], len(users), p=[0.5, 0.3, 0.2])
    dest = np.empty(len(users), np.int64)
    emi = P.by_type("EMI") + P.by_type("NEOBANK")
    foreign = [i for i, b in enumerate(P.banks) if b.country in ("GB", "DE", "GR") and b.type == "BANK"]
    for j, k in enumerate(kind):
        if k == "vasp":
            dest[j] = w.shared["vasp"][rng.integers(0, len(w.shared["vasp"]))]
        elif k == "emi":  # own EMI account in one's own name
            dest[j] = P.add([w.name[int(users[j])]], [int(rng.choice(emi))], "PERSON", "own_emi")[0]
        else:
            dest[j] = P.add(R.person_names(rng, 1), [int(rng.choice(foreign))], "PERSON", "friend_abroad")[0]
    rate = rng.uniform(*hp.small_crypto_per_month, len(users)) / 30.4
    i2, t = poisson_times(rng, np.arange(len(users)), rate, st, np.full(len(users), w.t1), 9, 23)
    c = users[i2]
    lo, hi = hp.small_crypto_amount
    ops.add("small_crypto", t=t, src=w.cur_acc[c], dst_party=dest[i2], amount=_round_some(rng, lograndom(rng, lo, hi, len(i2)), 0.6, 10),
            cat=CT["OTHER"], digital=True, flex=True, min_amt=20.0, payee_mode=PAYEE_NEW_HONEST,
            remit=ops.remit([rng.choice([None, None, "top up", "BTC", "savings"]) for _ in i2]))


def _demo_ops(w: World, ops: Ops, rng: np.random.Generator, cur_party: np.ndarray) -> None:
    """Demo persona scenarios (MODULES.md, "sources/generator")."""
    P = w.parties
    t0, t1 = w.t0, w.t1
    # Maria: exactly 5 payees over 180 days: 3 utilities and 2 pharmacies, ≤ €300.
    m = w.idx("maria")
    a = w.cur_acc[m]
    utils = w.shared["utility"][:3]
    pharm = P.add(["Pharmacy Kyriakou", "Pharmacy Ioannou"], [P.bank_by_code["CY:005"], P.bank_by_code["CY:018"]], "COMPANY", "pharmacy")
    ds = int(w.digital_since_t[m])
    for u in utils:
        r, t = monthly_times(rng, np.array([m]), np.array([t0]), np.array([t1]), 9, 13, jitter_days=2)
        ops.add("maria_utilities", t=t, src=a, dst_party=int(u), amount=np.round(rng.uniform(40, 160, len(t)), 2), cat=CT["UTILITIES"],
                digital=t >= ds, channel=np.where(t >= ds, 0, 2), ptype=PT["SEPA_CT"],
                remit=ops.remit([f"Bill {x}" for x in rng.integers(100000, 999999, len(t))]))
    for ph in pharm:
        r, t = poisson_times(rng, np.array([m]), 1.4 / 30.4, np.array([t0]), np.array([t1]), 9, 13)
        ops.add("maria_pharmacy", t=t, src=a, dst_party=int(ph), amount=np.round(rng.uniform(15, 95, len(t)), 2), cat=CT["OTHER"],
                digital=t >= ds, channel=np.where(t >= ds, 0, 2), ptype=PT["SEPA_CT"])
    r, t = poisson_times(rng, np.array([m]), 10 / 30.4, np.array([t0]), np.array([t1]), 9, 13)
    ops.add("maria_card", t=t, src=a, dst_party=w.shared["acquirer"][0], amount=np.round(rng.uniform(5, 45, len(t)), 2), ptype=PT["CARD"], cat=CT["GROCERIES"])
    r, t = poisson_times(rng, np.array([m]), 2 / 30.4, np.array([t0]), np.array([t1]), 9, 13)
    ops.add("maria_atm", t=t, src=a, dst_party=w.shared["atm"][0], amount=np.round(rng.uniform(40, 100, len(t)), -1), ptype=PT["CARD"], cat=CT["CASH_WITHDRAWAL"])
    # SAFE_ACCOUNT control case: a few hours before the end of history Maria, instructed by the "bank",
    # moves her savings to the current account (data-spec "SAFE_ACCOUNT indicators": moving savings);
    # without this a 48,000 request with a balance of ~2,650 is impossible and outside the world's distribution
    if w.sav_acc[m] >= 0:
        s = int(w.sav_acc[m])
        ops.add("maria_savings_move", t=np.array([int(t1 - 3 * HOUR)]), src=s, dst=a, src_party=w.acc_party[s],
                dst_party=int(cur_party[m]), amount=np.array([50000.0]), cat=CT["OWN_TRANSFER"], ptype=PT["INTERNAL"],
                digital=True)

    # Andreas: incoming payments from clients, regular €5–60k transfers to regular suppliers.
    an = w.idx("andreas")
    a = w.cur_acc[an]
    clients = w.shared["client"][rng.integers(0, len(w.shared["client"]), 8)]
    for cl in clients:
        r, t = poisson_times(rng, np.array([an]), 2.0 / 30.4, np.array([t0]), np.array([t1]), 9, 17)
        ops.add("andreas_income", t=t, src_party=int(cl), dst=a, amount=np.round(rng.uniform(2500, 9000, len(t)), 2), ptype=PT["SEPA_CT"], cat=CT["OTHER"],
                remit=ops.remit([f"INV-{x}" for x in rng.integers(1000, 9999, len(t))]))
    cy005 = P.bank_by_code["CY:005"]
    usual = P.add(["Kition Olive Supplies Ltd"], [cy005], "COMPANY", "supplier")[0]
    w.shared["andreas_usual"] = np.array([usual])
    others = w.supplier_pool[rng.choice(len(w.supplier_pool), 11, replace=False)]
    r, t = monthly_times(rng, np.array([an]), np.array([t0]), np.array([t1]), 9, 13, period_days=14, jitter_days=1)
    ops.add("andreas_usual", t=t, src=a, dst_party=int(usual), amount=np.round(rng.uniform(10000, 14000, len(t)), 2), cat=CT["SUPPLIER"],
            digital=True, channel=0, ptype=PT["SEPA_CT"], remit=ops.remit([f"INV {x}" for x in rng.integers(10000, 99999, len(t))]))
    for s in others:
        r, t = poisson_times(rng, np.array([an]), 0.25 / 30.4, np.array([t0]), np.array([t1]), 9, 17)
        ops.add("andreas_suppliers", t=t, src=a, dst_party=int(s), amount=np.round(lograndom(rng, 5000, 60000, len(t)), 2), cat=CT["SUPPLIER"],
                digital=True, channel=0, flex=True, min_amt=1000.0, remit=ops.remit([f"INV {x}" for x in rng.integers(10000, 99999, len(t))]))
    r, t = monthly_times(rng, np.array([an]), np.array([t0]), np.array([t1]), 9, 13)
    ops.add("andreas_tax", t=t, src=a, dst_party=w.shared["tax"][0], amount=np.round(rng.uniform(3000, 7000, len(t)), 2), cat=CT["OTHER"],
            digital=True, channel=0, ptype=PT["SEPA_CT"], flex=True, remit=ops.remit(["VAT payment"] * len(t)))
    r, t = poisson_times(rng, np.array([an]), 14 / 30.4, np.array([t0]), np.array([t1]), 8, 22)
    ops.add("andreas_card", t=t, src=a, dst_party=w.shared["acquirer"][1], amount=np.round(lograndom(rng, 8, 250, len(t)), 2), ptype=PT["CARD"], cat=CT["OTHER"])

    # Student mule (demo): account opened 9 days ago, 2 small inflows (≤ €300) before Maria's payment.
    s = w.idx("mule_student")
    a = w.cur_acc[s]
    opened = int(w.since_t[s])
    friends = P.add(["Marios Savva", "Christos Loizou"], [P.bank_by_code["CY:005"], P.bank_by_code["CY:018"]], "PERSON", "friend")
    tt = np.array([opened + 3 * DAY + 15 * HOUR + 12 * MIN, opened + 6 * DAY + 19 * HOUR + 40 * MIN], np.int64)
    ops.add("student_demo_in", t=tt, src_party=friends, dst=a, amount=np.array([120.0, 250.0]), cat=CT["TRANSFER"],
            remit=ops.remit([None, "rent share"]))
