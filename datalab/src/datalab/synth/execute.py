"""Executing operations in time order (the balance never goes negative) and building the upload-form entities."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from ti.contracts.entities import arrow_schema

from datalab.synth.core import (
    CATS, CH, CHANNELS, CT, DAY, HOUR, MIN, PAYEE_ESTABLISHED, PAYEE_NEW_EARLIER, PAYEE_NEW_HONEST,
    PAYEE_NEW_IN_SESSION, PROCS, PT, PTYPES, SCHEMES, VO, VOPS, random_ids, stream,
)
from datalab.synth.devices import MOBILE, WEB, Devices
from datalab.synth.fraud import MulePlan, ptype_for
from datalab.synth.population import INCOME_BANDS, World

REJECTED, EXECUTED, CANCELLED, DROPPED = 0, 1, 2, 3
FRAUD_LABEL_BY_SCHEME = {
    "SAFE_ACCOUNT": "FRAUD_SAFE_ACCOUNT", "INVESTMENT": "FRAUD_INVESTMENT", "ROMANCE": "FRAUD_ROMANCE",
    "INVOICE": "FRAUD_INVOICE", "PURCHASE": "FRAUD_OTHER", "OTHER": "FRAUD_OTHER",
}
NON_PAYEE_CATS = {CT["OWN_TRANSFER"], CT["CASH_WITHDRAWAL"], CT["LOAN_DISBURSEMENT"]}


@dataclass
class Executed:
    f: dict[str, np.ndarray]
    status: np.ndarray
    amount: np.ndarray
    bal_src: np.ndarray
    bal_dst: np.ndarray
    final_balance: list[float]
    cust: np.ndarray
    dev: np.ndarray
    req_t: np.ndarray
    session_of: np.ndarray
    sessions: dict[str, Any]
    payees: dict[str, Any]
    first_of_pair: np.ndarray
    payment_id: np.ndarray
    tx_debit_id: np.ndarray
    tx_credit_id: np.ndarray
    observed: dict[str, np.ndarray] = field(default_factory=dict)
    ses_ids: np.ndarray | None = None
    mule_after: np.ndarray | None = None


def _filter(w: World, f: dict[str, np.ndarray], plan: MulePlan) -> np.ndarray:
    opened = np.asarray(w.acc_opened_t, np.int64)
    t = f["t"]
    keep = (t >= w.t0) & (t < w.t1)
    s, d = f["src"], f["dst"]
    keep &= (s < 0) | (t >= opened[np.maximum(s, 0)])
    keep &= (d < 0) | (t >= opened[np.maximum(d, 0)])
    keep &= (s >= 0) | (d >= 0)
    # the mule account is frozen after confirmation: no more outgoing operations
    if len(plan.acc):
        frozen = np.full(len(w.aid), np.inf)
        frozen[plan.acc] = plan.detect_t
        keep &= (s < 0) | (t < frozen[np.maximum(s, 0)])
    return keep


def execute(w: World, f: dict[str, np.ndarray], d: Devices, plan: MulePlan) -> Executed:
    rng = stream(w.seed, "execute")
    rq = stream(w.seed, "request-fields")  # a separate seed for request fields (VoP, session), per data-spec
    hp = w.params.honest
    bs = w.params.bank_score
    P = w.parties
    keep = _filter(w, f, plan)
    f = {k: v[keep] for k, v in f.items()}
    n = len(f["t"])
    acc_cust = np.asarray(w.acc_cust, np.int64)
    acc_party = np.asarray(w.acc_party, np.int64)
    party_acc = np.asarray(P.acc, np.int64)
    s, dd = f["src"], f["dst"]
    f["src_party"] = np.where((f["src_party"] < 0) & (s >= 0), acc_party[np.maximum(s, 0)], f["src_party"])
    f["dst_party"] = np.where((f["dst_party"] < 0) & (dd >= 0), acc_party[np.maximum(dd, 0)], f["dst_party"])
    cust = np.where(s >= 0, acc_cust[np.maximum(s, 0)], np.where(dd >= 0, acc_cust[np.maximum(dd, 0)], -1))
    dig = f["digital"] & (s >= 0)
    f["digital"] = dig

    # "auto" payment type: decided by the payee
    auto = f["ptype"] == -2
    instant = rq.random(n) < hp.instant_share
    for i in np.flatnonzero(auto):
        f["ptype"][i] = ptype_for(w, int(f["dst_party"][i]), bool(instant[i]))

    # channel and device of digital orders
    is_sme = w.persona[np.maximum(cust, 0)] == "sme"
    web_p = np.where(is_sme, 0.6, np.where(w.web_user[np.maximum(cust, 0)], 0.3, 0.0))
    want_web = rq.random(n) < web_p
    dev = np.full(n, -1, np.int64)
    for i in np.flatnonzero(dig):
        c = int(cust[i])
        if f["dev_override"][i] >= 0:
            dev[i] = f["dev_override"][i]
            if f["channel"][i] < 0:
                f["channel"][i] = CH["WEB"] if d.platform[dev[i]] == "WEB" else CH["MOBILE"]
            continue
        ch = int(f["channel"][i])
        if ch < 0:
            ch = CH["WEB"] if (want_web[i] and d.has_kind(c, WEB)) or not d.has_kind(c, MOBILE) else CH["MOBILE"]
        kind = WEB if ch == CH["WEB"] else MOBILE
        dev[i] = d.device_at(c, kind, int(f["t"][i]))
        if dev[i] >= 0 and d.platform[dev[i]] == "WEB":
            ch = CH["WEB"]
        elif dev[i] >= 0:
            ch = CH["MOBILE"]
        f["channel"][i] = ch
    no_dev = dig & (dev < 0)
    f["digital"] = dig = dig & ~no_dev

    # honest noise: calls, remote access, VoP, the bank's fraud score, cancellations
    honest = dig & (f["scheme"] < 0)
    own = f["cat"] == CT["OWN_TRANSFER"]
    mobile = f["channel"] == CH["MOBILE"]
    f["call"] = np.where(honest & mobile & (rq.random(n) < hp.on_call_share), 1, f["call"])
    f["remote"] = np.where(honest & (rq.random(n) < hp.remote_access_share), 1, f["remote"])
    f["screen"] = np.where(honest & mobile & (rq.random(n) < hp.screen_sharing_share), 1, f["screen"])
    f["pwd"] = np.where(honest & (rq.random(n) < hp.password_reset_share), 1, f["pwd"])
    f["ip_abroad"] = dig & (rq.random(n) < hp.abroad_ip_share)
    country = np.array([b.country for b in P.banks], object)[np.asarray(P.bank, np.int64)[np.maximum(f["dst_party"], 0)]]
    internal = party_acc[np.maximum(f["dst_party"], 0)] >= 0
    euro = np.isin(country, list(P.euro)) | internal
    auto_vop = dig & (f["vop"] < 0)
    # the VoP result is a property of the (customer, payee) pair: the name in the payee list stays the same
    pair_key = cust.astype(np.int64) * (len(P.name) + 1) + f["dst_party"]
    uniq, inv = np.unique(pair_key, return_inverse=True)
    u = rq.random(len(uniq))[inv]
    # honest VoP mismatches: more frequent for business payers (SME, BUSINESS accounts) than in retail
    acc_type = np.array(w.acc_type, object)
    biz_payer = (s >= 0) & (acc_type[np.maximum(s, 0)] == "BUSINESS")
    no_p = np.where(biz_payer, hp.vop_business["NO_MATCH"], hp.vop_retail["NO_MATCH"])
    close_p = np.where(biz_payer, hp.vop_business["CLOSE_MATCH"], hp.vop_retail["CLOSE_MATCH"])
    vop = np.where(u < no_p, VO["NO_MATCH"], np.where(u < no_p + close_p, VO["CLOSE_MATCH"], VO["MATCH"]))
    vop = np.where(own, VO["MATCH"], vop)
    vop = np.where(euro, vop, VO["NOT_AVAILABLE"])
    f["vop"] = np.where(auto_vop, vop, f["vop"])
    mismatch = auto_vop & np.isin(f["vop"], [VO["CLOSE_MATCH"], VO["NO_MATCH"]])
    # the customer decides only on the pair's first payment; after that the payee is known, so they confirm
    first_mm = np.zeros(n, bool)
    seen_pairs: set[int] = set()
    for i in np.lexsort((np.arange(n), f["t"]))[mismatch[np.lexsort((np.arange(n), f["t"]))]]:
        k = int(pair_key[i])
        if k not in seen_pairs:
            seen_pairs.add(k)
            first_mm[i] = True
    proceed = (rq.random(n) < hp.vop_override_share) | ~first_mm
    f["vop_override"] = np.where(mismatch, proceed | f["mule_out"], f["vop_override"])
    f["cancel"] = f["cancel"] | (mismatch & ~proceed & ~f["mule_out"])
    f["cancel"] = f["cancel"] | (honest & ~own & (rq.random(n) < hp.honest_cancel_share))
    need_score = dig & np.isnan(f["bank_score"]) & (f["scheme"] < 0)
    avail = rq.random(n) < bs.available_share
    u = rq.random(n)
    hs = np.where(u < bs.honest_noise_share, rq.uniform(0, bs.honest_noise_max, n),
                  np.where(u < bs.honest_noise_share + bs.honest_tail_share, rq.uniform(0.1, 0.6, n), 0.0))
    f["bank_score"] = np.where(need_score & avail, np.round(hs, 4), f["bank_score"])

    # execution in time order
    order = np.lexsort((np.arange(n), f["t"]))
    status = np.full(n, DROPPED, np.int64)
    amount = np.full(n, np.nan)
    bal_src = np.full(n, np.nan)
    bal_dst = np.full(n, np.nan)
    B = list(w.acc_init)
    src_l, dst_l = s.tolist(), dd.tolist()
    am_l, sh_l, cap_l = f["amount"].tolist(), f["share"].tolist(), f["cap"].tolist()
    fl_l, fu_l, mn_l = f["flex"].tolist(), f["flex_u"].tolist(), f["min_amt"].tolist()
    rd_l, cn_l = f["round100"].tolist(), f["cancel"].tolist()
    st_l, amt_l, bs_l, bd_l = status.tolist(), amount.tolist(), bal_src.tolist(), bal_dst.tolist()
    floor = math.floor
    for i in order.tolist():
        si, di = src_l[i], dst_l[i]
        a = am_l[i]
        if si >= 0:
            b = B[si]
            if a != a:
                a = sh_l[i] * b
                c = cap_l[i]
                if c == c and a > c:
                    a = c
                if rd_l[i] and a >= 200:
                    a = floor(a / 100) * 100.0
                a = floor(a * 100) / 100
            if a <= 0:
                continue
            if cn_l[i]:
                st_l[i], amt_l[i] = CANCELLED, a
                continue
            if a > b + 1e-9:
                if fl_l[i]:
                    a2 = floor(b * fu_l[i] * 100) / 100
                    if rd_l[i] and a2 >= 200:
                        a2 = floor(a2 / 100) * 100.0
                    if a2 >= mn_l[i]:
                        a = a2
                    else:
                        st_l[i], amt_l[i] = REJECTED, a
                        continue
                else:
                    st_l[i], amt_l[i] = REJECTED, a
                    continue
            if a < mn_l[i] and not math.isnan(sh_l[i]):
                continue
            B[si] = round(b - a, 2)
            bs_l[i] = B[si]
        else:
            if a != a or a <= 0:
                continue
        if di >= 0:
            B[di] = round(B[di] + a, 2)
            bd_l[i] = B[di]
        st_l[i], amt_l[i] = EXECUTED, a
    status = np.array(st_l, np.int64)
    amount = np.array(amt_l, float)
    bal_src = np.array(bs_l, float)
    bal_dst = np.array(bd_l, float)
    # non-digital unexecuted operations leave no trace
    gone = (status == DROPPED) | (~dig & (status != EXECUTED))
    status[gone] = DROPPED

    # moments: the order is 2 s before the posting
    req_t = f["t"] - 2

    # sessions
    is_pay = dig & (status != DROPPED)
    pay_idx = np.flatnonzero(is_pay)
    keys: dict[tuple[int, int], int] = {}
    session_of = np.full(n, -1, np.int64)
    for i in pay_idx:
        g = int(f["session_group"][i])
        k = (int(cust[i]), g) if g >= 0 else (-1, int(i))
        j = keys.get(k)
        if j is None:
            j = len(keys)
            keys[k] = j
        session_of[i] = j
    ns = len(keys)
    lead = np.where(np.isnan(f["login_lead"]), rq.uniform(20, 12 * MIN, n), f["login_lead"])
    login = np.full(ns, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(login, session_of[pay_idx], (req_t[pay_idx] - lead[pay_idx]).astype(np.int64))
    ses_cust = np.zeros(ns, np.int64)
    ses_dev = np.zeros(ns, np.int64)
    ses_cust[session_of[pay_idx]] = cust[pay_idx]
    ses_dev[session_of[pay_idx]] = dev[pay_idx]

    # payee list: customer–IBAN pairs from outgoing transfers (incl. unexecuted ones)
    payable = (s >= 0) & (status != DROPPED) & (f["ptype"] != PT["CARD"]) & ~np.isin(f["cat"], list(NON_PAYEE_CATS))
    own_dst = (f["dst"] >= 0) & (acc_cust[np.maximum(f["dst"], 0)] == cust)
    payable &= ~own_dst
    first_of_pair = np.zeros(n, bool)
    pair_first: dict[tuple[int, int], int] = {}
    for i in order.tolist():
        if not payable[i]:
            continue
        k = (int(cust[i]), int(f["dst_party"][i]))
        if k not in pair_first:
            pair_first[k] = i
            first_of_pair[i] = True
    pr_cust = np.array([k[0] for k in pair_first], np.int64)
    pr_party = np.array([k[1] for k in pair_first], np.int64)
    pr_first = np.array(list(pair_first.values()), np.int64)
    created = np.zeros(len(pr_first), np.int64)
    mode = f["payee_mode"][pr_first]
    t_first = req_t[pr_first]
    since = w.since_t[pr_cust]
    in_ses_honest = rng.random(len(pr_first)) < hp.new_payee_added_in_session
    ses = session_of[pr_first]
    login_first = np.where(ses >= 0, login[np.maximum(ses, 0)], t_first - 5 * MIN)
    frac = rng.uniform(0.2, 0.9, len(pr_first))
    in_session_t = (login_first + frac * (t_first - login_first)).astype(np.int64)
    est_old = (w.t0 - rng.uniform(1, 700, len(pr_first)) * DAY).astype(np.int64)
    est_new = (t_first - rng.uniform(1 * HOUR, 10 * DAY, len(pr_first))).astype(np.int64)
    est = np.where(since < w.t0, np.maximum(est_old, since), np.maximum(est_new, since))
    earlier = np.maximum((t_first - rng.uniform(30 * MIN, 3 * DAY, len(pr_first))).astype(np.int64), since)
    earlier_h = np.maximum((t_first - rng.uniform(1 * HOUR, 7 * DAY, len(pr_first))).astype(np.int64), since)
    digital_first = dig[pr_first]
    created = np.where(mode == PAYEE_ESTABLISHED, est,
              np.where(mode == PAYEE_NEW_IN_SESSION, np.where(digital_first, in_session_t, earlier),
              np.where(mode == PAYEE_NEW_EARLIER, earlier,
                       np.where(in_ses_honest & digital_first, in_session_t, earlier_h))))
    created = np.minimum(created, t_first)
    # Some pairs pay without a record in the payee list: the IBAN is typed or pasted into the
    # "one-off transfer" form and the payee is not saved. Then all of the pair's payments, both first and repeat,
    # go without a payees record (the minutes_since_payee_added feature is empty). A separate random stream:
    # the rest of the world does not change because of it.
    fp = w.params.fraud
    p_no_record = np.where(mode == PAYEE_ESTABLISHED, hp.no_payee_record_established,
                  np.where(mode == PAYEE_NEW_HONEST, hp.no_payee_record_new, fp.no_payee_record_share))
    has_record = stream(w.seed, "payee-record").random(len(pr_first)) >= p_no_record
    payees = {"cust": pr_cust[has_record], "party": pr_party[has_record], "first": pr_first[has_record],
              "created": created[has_record]}
    added_in_session = np.zeros(ns, bool)
    pasted_truth = np.where(f["pasted"] >= 0, f["pasted"], 0).astype(bool)
    new_pair = first_of_pair.copy()
    new_pair[pr_first] = mode != PAYEE_ESTABLISHED
    honest_paste = (f["pasted"] < 0) & new_pair & (rng.random(n) < hp.iban_pasted_new_payee)
    pasted_truth |= honest_paste
    pasted_truth &= first_of_pair | (f["pasted"] == 1) & f["mule_out"]
    for i, c_t in zip(payees["first"].tolist(), payees["created"].tolist()):  # no record means nothing was added
        if session_of[i] >= 0 and c_t >= login[session_of[i]]:
            added_in_session[session_of[i]] = True

    # observed session signals: the SDK is not everywhere, "unknown" = null
    plat = np.array(d.platform, object)
    sdk = np.array(d.sdk, bool)
    s_mobile = plat[ses_dev] != "WEB"
    # where the SDK sees a call, remote access and screen sharing: Android with the SDK; with sdk.ios_signals also iOS
    # with the SDK
    s_android = (s_mobile if w.params.sdk.ios_signals else plat[ses_dev] == "ANDROID") & sdk[ses_dev]
    s_paste_known = (s_mobile & sdk[ses_dev]) | (~s_mobile & (rq.random(ns) < w.params.sdk.web_paste_known_share))

    def agg(col: np.ndarray) -> np.ndarray:
        out = np.zeros(ns, bool)
        np.logical_or.at(out, session_of[pay_idx], col[pay_idx].astype(bool))
        return out

    observed = {
        "call": agg(f["call"]), "remote": agg(f["remote"]), "screen": agg(f["screen"]), "pasted": agg(pasted_truth),
        "pwd": agg(f["pwd"]), "limit": agg(f["limit_sess"]), "abroad": agg(f["ip_abroad"]),
        "android": s_android, "paste_known": s_paste_known, "added": added_in_session,
    }
    sessions = {"cust": ses_cust, "dev": ses_dev, "login": login}

    # identifiers
    idr = stream(w.seed, "ids")
    payment_id = np.full(n, None, object)
    payment_id[pay_idx] = random_ids(idr, "pmt_", len(pay_idx))
    exe = status == EXECUTED
    tx_debit_id = np.full(n, None, object)
    deb = np.flatnonzero(exe & (s >= 0))
    tx_debit_id[deb] = random_ids(idr, "tx_", len(deb))
    tx_credit_id = np.full(n, None, object)
    cre = np.flatnonzero(exe & (dd >= 0))
    taken = set(tx_debit_id[deb].tolist())
    tx_credit_id[cre] = random_ids(idr, "tx_", len(cre), taken)
    return Executed(f=f, status=status, amount=amount, bal_src=bal_src, bal_dst=bal_dst, final_balance=B, cust=cust,
                    dev=dev, req_t=req_t, session_of=session_of, sessions=sessions, payees=payees,
                    first_of_pair=first_of_pair, payment_id=payment_id, tx_debit_id=tx_debit_id,
                    tx_credit_id=tx_credit_id, observed=observed)


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------


def _ts(sec: np.ndarray, mask: np.ndarray | None = None) -> pa.Array:
    sec = np.asarray(sec, dtype=np.float64)
    bad = np.isnan(sec) if mask is None else (mask | np.isnan(sec))
    vals = np.where(bad, 0, sec).astype(np.int64) * 1_000_000
    return pa.array(vals, type=pa.int64(), mask=bad).cast(pa.timestamp("us", tz="UTC"))


def _date(sec: np.ndarray) -> pa.Array:
    days = (np.asarray(sec, np.int64) // DAY).astype(np.int32)
    return pa.array(days, type=pa.int32()).cast(pa.date32())


def table(entity: str, cols: dict[str, Any]) -> pa.Table:
    schema = arrow_schema(entity, stored=False, columns=list(cols))
    arrays = []
    for fld in schema:
        v = cols[fld.name]
        if isinstance(v, pa.Array):
            arrays.append(v.cast(fld.type))
        else:
            arrays.append(pa.array(v, type=fld.type, from_pandas=True))
    return pa.Table.from_arrays(arrays, schema=schema)


def _sorted(tab: pa.Table, key: str) -> pa.Table:
    return tab.sort_by([("event_time", "ascending"), (key, "ascending")])


def _nb(values: np.ndarray, known: np.ndarray) -> list[bool | None]:
    return [bool(v) if k else None for v, k in zip(values, known)]


def build_entities(w: World, ex: Executed, d: Devices, remits: list[str]) -> dict[str, pa.Table]:
    P = w.parties
    f = ex.f
    n = len(f["t"])
    banks = P.banks
    p_iban = np.array(P.iban, object)
    p_name = np.array(P.name, object)
    p_bank = np.asarray(P.bank, np.int64)
    bank_bic = np.array([b.bic for b in banks], object)
    bank_country = np.array([b.country for b in banks], object)
    bank_type = np.array([b.type for b in banks], object)
    p_ntype = np.array(P.name_type, object)
    aid = np.array(w.aid, object)
    cid = np.array(w.cid, object)
    remit_arr = np.array(list(remits) + [None], object)
    remit_txt = remit_arr[np.where(f["remit"] >= 0, f["remit"], len(remits))]
    out: dict[str, pa.Table] = {}

    # customers
    out["customers"] = _sorted(table("customers", {
        "customer_id": cid, "customer_type": w.ctype, "age": w.age, "customer_since": _date(w.since_t),
        "residency_country": w.residency, "kyc_risk_rating": w.kyc, "employment_status": w.employment,
        "income_band_monthly_eur": np.array(INCOME_BANDS, object)[w.band], "primary_channel": w.channel,
        "digital_since": pa.array(np.where(np.isnan(w.digital_since_t), 0, w.digital_since_t // DAY).astype(np.int32),
                                  mask=np.isnan(w.digital_since_t)).cast(pa.date32()),
        "self_declared_vulnerability": w.self_declared, "protection_mode": w.protection,
        "trusted_contact_id": w.trusted_contact, "previous_fraud_victim": w.prev_victim, "display_name": w.name,
        "event_time": _ts(w.since_t), "known_at": _ts(w.since_t),
    }), "customer_id")

    # accounts: a snapshot at the end of the period (as in the sample); balance as of known_at
    lim = np.array([w.acc_limit_changed.get(a, np.nan) for a in range(len(w.aid))], float)
    lim = np.where(lim < w.t1, lim, np.nan)
    opened = np.asarray(w.acc_opened_t, np.int64)
    out["accounts"] = _sorted(table("accounts", {
        "account_id": aid, "customer_id": cid[np.asarray(w.acc_cust)], "iban": p_iban[np.asarray(w.acc_party)],
        "account_type": np.array(w.acc_type, object), "currency": np.full(len(aid), "EUR", object),
        "balance": np.round(np.array(ex.final_balance, float), 2), "opened_at": _date(opened),
        "daily_limit": np.array(w.acc_limit, float), "limit_changed_at": _ts(lim),
        "event_time": _ts(opened), "known_at": _ts(np.full(len(aid), w.t1 - 1)),
    }), "account_id")

    # devices
    ld = np.array(d.link_dev, np.int64)
    lc = np.array(d.link_cust, np.int64)
    seen = np.array(d.link_seen, np.int64)
    seen = np.minimum(seen, w.t1 - 60)
    pairs = {}
    for j, (a, b) in enumerate(zip(ld.tolist(), lc.tolist())):
        pairs.setdefault((a, b), j)
    sel = np.array(sorted(pairs.values()), np.int64)
    dev_ids = np.array(d.dev_id, object)
    out["devices"] = _sorted(table("devices", {
        "device_id": dev_ids[ld[sel]], "customer_id": cid[lc[sel]], "first_seen_at": _ts(seen[sel]),
        "platform": np.array(d.platform, object)[ld[sel]], "is_trusted": np.array(d.link_trusted, bool)[sel],
        "remote_access_detected": [None] * len(sel), "ip_hash": np.array(d.link_ip, object)[sel],
        "event_time": _ts(seen[sel]), "known_at": _ts(seen[sel]),
    }), "device_id")

    # sessions
    ss = ex.sessions
    ns = len(ss["login"])
    ob = ex.observed
    ses_ids = np.array(random_ids(stream(w.seed, "session-ids"), "ses_", ns), object)
    res = w.residency[ss["cust"]]
    abroad_c = np.where(ob["abroad"], np.where(res == "GR", "DE", "GR"), res)
    out["sessions"] = _sorted(table("sessions", {
        "session_id": ses_ids, "customer_id": cid[ss["cust"]], "device_id": dev_ids[ss["dev"]],
        "login_at": _ts(ss["login"]), "payee_added_in_session": ob["added"],
        "iban_pasted": _nb(ob["pasted"], ob["paste_known"]), "limit_changed_in_session": ob["limit"],
        "password_reset_last_7d": ob["pwd"], "on_active_call": _nb(ob["call"], ob["android"]),
        "remote_access_active": _nb(ob["remote"], ob["android"]), "screen_sharing_active": _nb(ob["screen"], ob["android"]),
        "ip_country": abroad_c, "vpn_or_proxy": [None] * ns, "session_duration_s": [None] * ns, "amount_pasted": [None] * ns,
        "event_time": _ts(ss["login"]), "known_at": _ts(ss["login"]),
    }), "session_id")

    # payees: a snapshot at known_at = created_at (there were no payments yet at that time)
    pe = ex.payees
    # the customer's own accounts are also payees, with is_own_account (data-spec "payees"); they are created when
    # the second account is opened. Without them, transfers to oneself look like "payee without a record", an
    # honesty signal that does not exist online (a new IBAN from the session has no record either)
    acc_cust_a = np.asarray(w.acc_cust, np.int64)
    by_cust: dict[int, list[int]] = {}
    for a in range(len(w.aid)):
        by_cust.setdefault(int(acc_cust_a[a]), []).append(a)
    own_c, own_p, own_t = [], [], []
    for c, accs in by_cust.items():
        for a in accs:
            for b in accs:
                if a != b:
                    own_c.append(c)
                    own_p.append(int(w.acc_party[b]))
                    own_t.append(max(opened[a], opened[b]))
    pcust = np.concatenate([np.asarray(pe["cust"], np.int64), np.asarray(own_c, np.int64)])
    pparty = np.concatenate([np.asarray(pe["party"], np.int64), np.asarray(own_p, np.int64)])
    pcreated = np.concatenate([np.asarray(pe["created"], np.int64), np.asarray(own_t, np.int64)])
    pown = np.concatenate([np.zeros(len(pe["cust"]), bool), np.ones(len(own_c), bool)])
    m = len(pcust)
    pb = p_bank[pparty]
    out["payees"] = _sorted(table("payees", {
        "payee_id": np.array(random_ids(stream(w.seed, "payee-ids"), "pye_", m), object), "customer_id": cid[pcust],
        "iban": p_iban[pparty], "name": p_name[pparty], "bank_bic": bank_bic[pb], "bank_country": bank_country[pb],
        "institution_type": bank_type[pb], "first_paid_at": _ts(np.full(m, np.nan)), "payments_count": np.zeros(m, np.int64),
        "total_paid_eur": np.zeros(m), "is_own_account": pown, "created_at": _ts(pcreated),
        "name_type": p_ntype[pparty], "event_time": _ts(pcreated), "known_at": _ts(pcreated),
    }), "payee_id")

    # transactions: a posting for each side that is a BoC account
    exe = ex.status == EXECUTED
    fraud_lab = _fraud_labels(f, ex.mule_after)
    rows_d = np.flatnonzero(exe & (f["src"] >= 0))
    rows_c = np.flatnonzero(exe & (f["dst"] >= 0))
    cat = f["cat"]
    credit_cat = np.where(np.isin(cat, [CT["SUPPLIER"], CT["RENT"], CT["UTILITIES"]]), CT["OTHER"], cat)
    ch = np.where(f["digital"], f["channel"], np.where(f["channel"] == CH["BRANCH"], CH["BRANCH"], -1))
    chan = np.array(CHANNELS + (None,), object)
    cats = np.array(CATS + (None,), object)
    ptypes = np.array(PTYPES, object)
    tx_cols: dict[str, list[Any]] = {}

    def side(rows: np.ndarray, debit: bool) -> dict[str, Any]:
        acc = f["src"][rows] if debit else f["dst"][rows]
        cp = f["dst_party"][rows] if debit else f["src_party"][rows]
        c = cat[rows] if debit else credit_cat[rows]
        return {
            "transaction_id": (ex.tx_debit_id if debit else ex.tx_credit_id)[rows],
            "account_id": aid[acc], "booking_datetime": f["t"][rows], "direction": np.full(len(rows), "DEBIT" if debit else "CREDIT", object),
            "amount": ex.amount[rows], "currency": np.full(len(rows), "EUR", object), "amount_eur": ex.amount[rows],
            "counterparty_iban": p_iban[cp], "counterparty_name": p_name[cp], "payment_type": ptypes[f["ptype"][rows]],
            "category": cats[np.where(c >= 0, c, len(CATS))],
            "channel": chan[np.where(ch[rows] >= 0, ch[rows], 3)] if debit else np.full(len(rows), None, object),
            "remittance_info": remit_txt[rows], "fraud_label": fraud_lab[rows],
            "device_id": np.where(f["digital"][rows] & debit, dev_ids[np.maximum(ex.dev[rows], 0)], None),
            "balance_after": (ex.bal_src if debit else ex.bal_dst)[rows],
        }
    a, b = side(rows_d, True), side(rows_c, False)
    for k in a:
        tx_cols[k] = np.concatenate([np.asarray(a[k], object if a[k].dtype == object else a[k].dtype), np.asarray(b[k], a[k].dtype)])
    tt = tx_cols.pop("booking_datetime").astype(np.int64)
    tx_cols["booking_datetime"] = _ts(tt)
    tx_cols["event_time"] = _ts(tt)
    tx_cols["known_at"] = _ts(tt)
    out["transactions"] = _sorted(table("transactions", tx_cols), "transaction_id")

    # payments: digital orders, including cancelled and rejected ones
    pr = np.flatnonzero(ex.session_of >= 0)
    outcome = np.array(["REJECTED", "EXECUTED", "CANCELLED_BY_CUSTOMER", None], object)[ex.status[pr]]
    vops = np.array(VOPS, object)
    out["payments"] = _sorted(table("payments", {
        "payment_id": ex.payment_id[pr], "customer_id": cid[ex.cust[pr]], "debtor_account_id": aid[f["src"][pr]],
        "amount": ex.amount[pr], "currency": np.full(len(pr), "EUR", object), "amount_eur": ex.amount[pr],
        "creditor_iban": p_iban[f["dst_party"][pr]], "creditor_name": p_name[f["dst_party"][pr]],
        "creditor_bic": bank_bic[p_bank[f["dst_party"][pr]]], "remittance_info": remit_txt[pr],
        "payment_type": ptypes[f["ptype"][pr]], "vop_result": vops[f["vop"][pr]], "vop_overridden": f["vop_override"][pr],
        "channel": chan[f["channel"][pr]], "device_id": dev_ids[ex.dev[pr]], "session_id": ses_ids[ex.session_of[pr]],
        "requested_at": _ts(ex.req_t[pr]), "mode": [None] * len(pr), "bank_fraud_score": f["bank_score"][pr],
        "outcome": outcome, "transaction_id": ex.tx_debit_id[pr],
        "event_time": _ts(ex.req_t[pr]), "known_at": _ts(ex.req_t[pr]),
    }), "payment_id")
    ex.ses_ids = ses_ids
    return out


def _fraud_labels(f: dict[str, np.ndarray], mule_after: np.ndarray | None = None) -> np.ndarray:
    lab = np.full(len(f["t"]), "LEGIT", object)
    sch = f["scheme"]
    fraud_main = (sch >= 0) & (f["proc"] == PROCS.index("fraud")) if "fraud" in PROCS else np.zeros(len(sch), bool)
    names = np.array([FRAUD_LABEL_BY_SCHEME[s] for s in SCHEMES], object)
    lab[fraud_main] = names[sch[fraud_main]]
    ext = f["ext_scheme"] >= 0
    lab[ext] = names[f["ext_scheme"][ext]]
    lab[f["mule_out"]] = "FRAUD_OTHER"
    if mule_after is not None:
        lab[mule_after] = "FRAUD_OTHER"
    return lab
