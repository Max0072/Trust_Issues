"""Features of one payment over an online slice — in Python, without DuckDB.

This is a port of :func:`ti.features.sql.payment_features_sql` (the ``reference=True`` formula:
customer and supplier history via a join of the payment with the customer's events) to a single
request ``q`` and the data slice the online store already hands to SQL
(:meth:`InMemoryOnlineStore._slice`). SQL remains the only definition of the features: the offline
table is computed only by it, and this module must give the same result as SQL on the same slice
(tests/features/test_point.py compares both computations on all payments of the sample and on
series of synthetic requests). Why: executing the feature SQL in DuckDB costs ~100 ms per request
(binding and optimizing a plan of hundreds of operators) regardless of slice size; here it is a
fraction of a millisecond.

Each block below is named after the SQL CTE it replicates; SQL three-valued logic rules (NULL in a
comparison is not TRUE, ``count``/``min``/``max`` skip NULL, NULL in a struct is greater than any
value) are followed explicitly. Cases where SQL depends on row order or on rules not replicated
here (several customer / account / device rows at a moment, NaN in amounts, remittance text
outside ASCII, Greek and Cyrillic) are not computed: the function raises :class:`Unsupported`, and
the store computes such a snapshot with SQL.

Imports only ti.contracts and ti.features.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Sequence

from ti.contracts import INCOME_BAND_UPPER_EUR, IncomeBand
from ti.features.definitions import (
    CALL_DETECTION_PLATFORMS,
    CRYPTO_INSTITUTIONS,
    EXCLUDED_OUTCOMES,
    HISTORY_DAYS,
    NEW_SENDERS_HOURS,
    PAYEE_GROWTH_MIN_PAYMENTS,
    PAYEE_RECORD_ESTABLISHED_DAYS,
    PAYEE_REPEAT_DAYS,
    RECENT_DAYS,
    REMITTANCE_KEYWORDS,
    REMITTANCE_NONE,
    SAVINGS_ACCOUNT_TYPES,
    SENDERS_SHORT_DAYS,
    SPLIT_HOURS,
)

NAN = math.nan
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_US = timedelta(microseconds=1)
_INCOME_UPPER = {b.value: float(v) for b, v in INCOME_BAND_UPPER_EUR.items()}
_INCOME_RANK = {b.value: float(b.rank) for b in IncomeBand}

Row = Mapping[str, Any]


class Unsupported(Exception):
    """A slice this module does not handle: the snapshot is computed by SQL."""


# ---------------------------------------------------------------------------
# SQL primitives
# ---------------------------------------------------------------------------


def _ts(v: datetime | date | None) -> datetime | None:
    """``x::TIMESTAMPTZ`` in a UTC session: DATE becomes midnight UTC."""
    if v is None or isinstance(v, datetime):
        return v
    return datetime(v.year, v.month, v.day, tzinfo=timezone.utc)


def _epoch(t: datetime) -> float:
    """DuckDB ``epoch(ts)``: microseconds / 1e6 (DOUBLE)."""
    return ((t - _EPOCH) // _US) / 1e6


def _between(later: datetime | None, earlier: datetime | date | None, unit: float) -> float:
    """``nz((epoch(later) - epoch(earlier)) / unit)``."""
    earlier = _ts(earlier)
    if later is None or earlier is None:
        return NAN
    return (_epoch(later) - _epoch(earlier)) / unit


def _days(later: datetime | None, earlier: datetime | date | None) -> float:
    return _between(later, earlier, 86400.0)


def _hours(later: datetime | None, earlier: datetime | date | None) -> float:
    return _between(later, earlier, 3600.0)


def _minutes(later: datetime | None, earlier: datetime | date | None) -> float:
    return _between(later, earlier, 60.0)


def _b2f(v: bool | None) -> float:
    """``b2f``: TRUE → 1.0, FALSE → 0.0, NULL → NaN."""
    if v is None:
        return NAN
    return 1.0 if v else 0.0


def _ne(a: Any, b: Any) -> bool | None:
    """``a <> b`` with NULL."""
    if a is None or b is None:
        return None
    return a != b


def _nz(v: Any) -> float:
    return NAN if v is None else float(v)


def _div(num: Any, den: Any) -> float | None:
    """``div``: num / den when den > 0 (in DuckDB NaN > 0 also takes the division branch), else
    NaN."""
    if den is None:
        return NAN
    if not (den > 0 or (isinstance(den, float) and math.isnan(den))):
        return NAN
    if num is None:
        return None
    return float(num) / den


def _coalesce(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _struct_key(values: Sequence[Any]) -> tuple:
    """DuckDB struct ordering: field by field left to right, NULL greater than any value.
    VARCHAR compares by UTF-8 bytes — that is code point order, as with Python str."""
    return tuple((1,) if v is None else (0, v) for v in values)


def _quantile_cont(values: Iterable[float | None], q: float) -> float | None:
    """``quantile_cont`` (linear interpolation; NULLs are skipped)."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    rn = (len(v) - 1) * q
    lo, hi = math.floor(rn), math.ceil(rn)
    if lo == hi:
        return v[lo]
    return v[lo] + (rn - lo) * (v[hi] - v[lo])


def _sql_round(v: float) -> int:
    """``CAST(round(v) AS BIGINT)``: round half away from zero."""
    a = abs(v)
    r = math.floor(a)
    if a - r >= 0.5:
        r += 1
    return int(-r if v < 0 else r)


def _check_finite(values: Iterable[Any]) -> None:
    """NaN in amounts: DuckDB sorts NaN as the largest value, Python sorted/max do not."""
    for x in values:
        if isinstance(x, float) and math.isnan(x):
            raise Unsupported("NaN in history amounts")


def _asof(rows: Iterable[Row], t: datetime, key: str = "known_at") -> list[Row]:
    """ASOF JOIN ``key <= t`` rows: all rows with the largest ``key`` not after ``t``."""
    best: datetime | None = None
    out: list[Row] = []
    for r in rows:
        k = r[key]
        if k is None or k > t:
            continue
        if best is None or k > best:
            best, out = k, [r]
        elif k == best:
            out.append(r)
    return out


# --- remittance text ------------------------------------------------------------

_LOWER_SAFE_BLOCKS = ((0x0370, 0x03FF), (0x0400, 0x04FF))
"""Greek and Cyrillic: lowercase letters from Python and utf8proc (lower in DuckDB) match,
except final sigma (Σ → ς in Python, σ in DuckDB) — a string with Σ goes to SQL."""


def _lower_like_duckdb(s: str) -> str:
    if s.isascii():
        return s.lower()
    for ch in s:
        if ch.isascii() or ch.lower() == ch:
            continue
        o = ord(ch)
        if ch == "Σ" or not any(a <= o <= b for a, b in _LOWER_SAFE_BLOCKS) or len(ch.lower()) != 1:
            raise Unsupported("remittance info: lower() outside ASCII, Greek and Cyrillic")
    return s.lower()


def _blank(s: str | None) -> bool:
    """``s IS NULL OR trim(s) = ''`` (trim in DuckDB strips only spaces)."""
    return s is None or s.strip(" ") == ""


def remittance_group(s: str | None) -> str:
    """:func:`ti.features.definitions.remittance_group_sql`."""
    if _blank(s):
        return REMITTANCE_NONE
    low = _lower_like_duckdb(s)  # type: ignore[arg-type]
    for group, words in REMITTANCE_KEYWORDS:
        if any(w in low for w in words):
            return group
    return REMITTANCE_NONE


# ---------------------------------------------------------------------------
# out_all for a single order
# ---------------------------------------------------------------------------


def payment_out_row(p: Row) -> list[dict[str, Any]]:
    """:func:`ti.features.sql.out_all_sql` for a payments entity of a single order without
    transactions (recording a decision online): zero or one out_all row."""
    outcome = p.get("outcome")
    if outcome is not None and outcome in EXCLUDED_OUTCOMES:
        return []
    return [{
        "src": "pmt",
        "ref_id": p["payment_id"],
        "customer_id": p["customer_id"],
        "account_id": p["debtor_account_id"],
        "event_time": p["requested_at"],
        "known_at": p["known_at"],
        "amount_eur": p["amount_eur"],
        "iban": p["creditor_iban_hash"],
        "country": p["creditor_country"],
        "category": None,
        "payment_type": p["payment_type"],
        "balance_before": None,
        "is_own": False,  # coalesce(NULL, '') = 'OWN_TRANSFER'
        "is_transfer": True,
        "sup_id": p.get("supplier_id_hash"),
        "sup_name": p.get("supplier_name_hash"),
        "executed": bool(outcome == "EXECUTED" or p.get("transaction_id") is not None),
        "device_id": p.get("device_id"),
    }]


# ---------------------------------------------------------------------------
# Payment features
# ---------------------------------------------------------------------------


def payment_record(
    q: Row,
    tables: Mapping[str, Sequence[Row]],
    out_all: Sequence[Row],
    *,
    has_remittance: bool,
    has_trusted_contact: bool,
) -> dict[str, Any]:
    """A :func:`ti.features.sql.payment_features_sql` row for one request ``q`` over the slice.

    ``tables`` are the slice's entity rows (customers, accounts, devices, sessions, payees,
    transactions, labels; stored columns), ``out_all`` are the slice's out_all rows. The result is
    a dict with the same keys as the SQL row (numbers — float/NaN, categories — str/None,
    flags — bool).
    """
    t: datetime = q["t"]
    pid = q["payment_id"]
    cid = q["customer_id"]
    qiban = q["iban"]
    amount = q["amount_eur"]
    if t is None or pid is None or cid is None:
        raise Unsupported("request without a timestamp, payment_id or customer")
    if amount is None or math.isnan(amount) or 1 + amount <= 0:
        raise Unsupported("amount outside the domain of ln(1 + amount_eur)")
    accounts = tables["accounts"]
    payees = tables["payees"]
    transactions = tables["transactions"]

    # own_pairs
    own_pairs: dict[tuple[str, str], datetime | None] = {}

    def _own(key: tuple[Any, Any], s: datetime | None) -> None:
        cur = own_pairs.get(key)
        if key not in own_pairs:
            own_pairs[key] = s
        elif s is not None and (cur is None or s < cur):
            own_pairs[key] = s

    for a in accounts:
        if a["iban_hash"] is not None:
            _own((a["customer_id"], a["iban_hash"]), a["event_time"])
    for p in payees:
        if p["is_own_account"] is True and p["iban_hash"] is not None:
            _own((p["customer_id"], p["iban_hash"]), p["known_at"])

    def not_own(own_since: datetime | None) -> bool:
        return own_since is None or own_since > t

    # ev
    ev: list[dict[str, Any]] = []
    for o in out_all:
        if o["is_own"] is False and o["is_transfer"] is True:
            e = dict(o)
            c, i = o["customer_id"], o["iban"]
            e["own_since"] = own_pairs.get((c, i)) if c is not None and i is not None else None
            ev.append(e)

    # cust
    cust_rows = [c for c in tables["customers"]
                 if c["customer_id"] == cid and c["known_at"] is not None and c["known_at"] <= t]
    if len(cust_rows) > 1:
        raise Unsupported("multiple customer rows at the moment")
    c = cust_rows[0] if cust_rows else None
    res = c["residency_country"] if c is not None else None

    # da: debtor account
    da_rows = [a for a in accounts if a["account_id"] == q["debtor_account_id"]
               and a["event_time"] is not None and a["event_time"] <= t]
    if len(da_rows) > 1:
        raise Unsupported("multiple debtor account rows")
    da = da_rows[0] if da_rows else None

    # pacc
    pacc = None
    if qiban is not None:
        cands = [a for a in accounts if a["iban_hash"] == qiban
                 and a["event_time"] is not None and a["event_time"] <= t]
        if any(a["account_id"] is None for a in cands):
            raise Unsupported("recipient account without account_id")
        if cands:
            first = min(a["account_id"] for a in cands)
            tied = {a["customer_id"] for a in cands if a["account_id"] == first}
            if len(tied) > 1:
                raise Unsupported("ambiguous recipient account")
            pacc = {"payee_account_id": first, "payee_customer_id": next(iter(tied))}

    # tx_bal / bal
    bal_balance = bal_known = None
    debtor_tx = [x for x in transactions if x["account_id"] == q["debtor_account_id"]
                 and q["debtor_account_id"] is not None]
    latest = _asof(debtor_tx, t)
    if latest:
        top = max(latest, key=lambda x: _struct_key((x["event_time"], x["transaction_id"], x["balance_after"])))
        bal_balance, bal_known = top["balance_after"], top["known_at"]

    # payees_d (group by customer_id, iban_hash, known_at → max struct) / prow
    def payees_d_row(customer: Any, iban: Any) -> Row | None:
        if customer is None or iban is None:
            return None
        rows = _asof((p for p in payees if p["customer_id"] == customer and p["iban_hash"] == iban), t)
        if not rows:
            return None
        return max(rows, key=lambda p: _struct_key((
            p["payee_id"], p["institution_type"], p["name_type"], p["created_at"], p["is_own_account"],
            p["supplier_id_hash"], p["supplier_name_hash"])))

    prow = payees_d_row(cid, qiban)

    # qsup
    sid = _coalesce(q["sup_id"], prow["supplier_id_hash"] if prow else None)
    sname = _coalesce(q["sup_name"], prow["supplier_name_hash"] if prow else None)

    # supplier (reference): SE → SM → sib → sagg / snow
    sib: dict[Any, list] = {}  # iban → [first_et, n]
    if sid is not None or sname is not None:
        se = [e for e in ev if e["customer_id"] == cid and e["event_time"] is not None and e["event_time"] < t
              and e["known_at"] is not None and e["known_at"] <= t and e["ref_id"] is not None
              and e["ref_id"] != pid and e["executed"] is True and not_own(e["own_since"])]
        se_pr: dict[Any, Row | None] = {}
        for e in se:
            if e["iban"] is not None and e["iban"] not in se_pr:
                se_pr[e["iban"]] = payees_d_row(cid, e["iban"])
        for e in se:
            r = se_pr.get(e["iban"]) if e["iban"] is not None else None
            e_sid = _coalesce(e["sup_id"], r["supplier_id_hash"] if r else None)
            if sid is not None and e_sid is not None:
                match = e_sid == sid
            else:
                e_sn = _coalesce(e["sup_name"], r["supplier_name_hash"] if r else None)
                match = sname is not None and e_sn is not None and e_sn == sname
            if match:
                cur = sib.get(e["iban"])
                if cur is None:
                    sib[e["iban"]] = [e["event_time"], 1]
                else:
                    cur[0] = min(cur[0], e["event_time"])
                    cur[1] += 1
    n_pay_sup = sum(v[1] for v in sib.values()) if sib else None
    sup_first = min(v[0] for v in sib.values()) if sib else None
    ib_first = [v[0] for k, v in sib.items() if k is not None]
    n_ibans = len(ib_first) if sib else None
    changed_at = max(ib_first) if len(ib_first) >= 2 else None
    snow = qiban is not None and qiban in sib

    # payees_any / pany
    pany_it = None
    if qiban is not None:
        rows = _asof((p for p in payees if p["iban_hash"] == qiban), t)
        if rows:
            pany_it = max(rows, key=lambda p: _struct_key((p["customer_id"], p["payee_id"], p["institution_type"])))[
                "institution_type"]

    # pbank: all payees records of the payee's bank (any customers), known at t, of one type
    # from CRYPTO_INSTITUTIONS
    pbank_it = None
    qbank = q["payee_bank_code"]
    if qbank is not None:
        bank_types = {p["institution_type"] for p in payees if p.get("bank_code") == qbank
                      and p["known_at"] is not None and p["known_at"] <= t}
        if len(bank_types) == 1 and next(iter(bank_types)) in CRYPTO_INSTITUTIONS:
            pbank_it = next(iter(bank_types))

    # dev / ses
    dev_rows = [d for d in tables["devices"] if d["device_id"] == q["device_id"] and d["customer_id"] == cid
                and q["device_id"] is not None and d["known_at"] is not None and d["known_at"] <= t]
    if len(dev_rows) > 1:
        raise Unsupported("multiple device rows")
    dev = dev_rows[0] if dev_rows else None
    # dev_run / dhist: the customer's first operation from the device, known at t, if before t
    dev_first: datetime | None = None
    if q["device_id"] is not None:
        ets = [o["event_time"] for o in out_all
               if o["customer_id"] == cid and o.get("device_id") == q["device_id"]
               and o["known_at"] is not None and o["known_at"] <= t and o["event_time"] is not None]
        if ets and min(ets) < t:
            dev_first = min(ets)
    dev_seen = [x for x in (dev["first_seen_at"] if dev else None, dev_first) if x is not None]
    ses_rows = [s for s in tables["sessions"] if s["session_id"] == q["session_id"] and q["session_id"] is not None
                and s["known_at"] is not None and s["known_at"] <= t]
    if len(ses_rows) > 1:
        raise Unsupported("multiple session rows")
    s = ses_rows[0] if ses_rows else None

    # H
    h_lo = t - timedelta(days=HISTORY_DAYS)
    H = [e for e in ev if e["customer_id"] == cid and e["event_time"] is not None
         and h_lo < e["event_time"] < t and e["known_at"] is not None and e["known_at"] <= t
         and e["ref_id"] is not None and e["ref_id"] != pid and not_own(e["own_since"])]
    _check_finite(e["amount_eur"] for e in H)
    _check_finite(e["balance_before"] for e in H)

    # ev_pf / pairs / pf
    r_lo = t - timedelta(days=RECENT_DAYS)
    pair_ibans = {e["iban"] for e in H if e["iban"] is not None and e["event_time"] > r_lo}
    if qiban is not None:
        pair_ibans.add(qiban)
    pf: dict[Any, datetime | None] = {}
    if pair_ibans:
        by_iban: dict[Any, list[Row]] = {}
        for e in ev:
            if e["customer_id"] == cid and e["iban"] in pair_ibans:
                by_iban.setdefault(e["iban"], []).append(e)
        for iban in pair_ibans:
            rows = _asof(by_iban.get(iban, ()), t)
            if not rows or not not_own(rows[0]["own_since"]):
                pf[iban] = None
                continue
            k = rows[0]["known_at"]
            ets = [e["event_time"] for e in by_iban[iban]
                   if e["known_at"] is not None and e["known_at"] <= k and e["event_time"] is not None]
            pf[iban] = min(ets) if ets else None

    # hist_join
    hist: dict[str, Any] | None = None
    if H:
        hour_t = t.hour
        s_lo = t - timedelta(hours=SPLIT_HOURS)
        p_lo = t - timedelta(days=PAYEE_REPEAT_DAYS)
        amts = [e["amount_eur"] for e in H if e["amount_eur"] is not None]
        bal_shares = [e["amount_eur"] / e["balance_before"] for e in H
                      if e["balance_before"] is not None and e["balance_before"] > 0 and e["amount_eur"] is not None]
        same_payee = [e for e in H if qiban is not None and e["iban"] == qiban]
        split = [e for e in H if e["event_time"] >= s_lo and pf.get(e["iban"]) is not None and pf[e["iban"]] > s_lo]
        split_amts = [e["amount_eur"] for e in split if e["amount_eur"] is not None]
        hist = {
            "n_pay": len(H),
            "n_payees": len({e["iban"] for e in H if e["iban"] is not None}),
            "p95": _quantile_cont(amts, 0.95),
            "max_amt": max(amts) if amts else None,
            "out_30": sum(1 for e in H if e["event_time"] > r_lo),
            "same_hour": sum(1 for e in H if e["event_time"].hour == hour_t),
            "n_foreign": sum(1 for e in H if e["country"] is not None and res is not None and e["country"] != res),
            "max_bal_share": max(bal_shares) if bal_shares else None,
            "n_supplier": sum(1 for e in H if e["category"] == "SUPPLIER"),
            "n_cat": sum(1 for e in H if e["category"] is not None),
            "payee_60": sum(1 for e in same_payee if e["event_time"] > p_lo),
            "payee_median": _quantile_cont((e["amount_eur"] for e in same_payee), 0.5),
            "payee_n": len(same_payee),
            "new_payees_30": len({e["iban"] for e in H if e["iban"] is not None and e["event_time"] > r_lo
                                  and pf.get(e["iban"]) is not None and pf[e["iban"]] > r_lo}),
            "split_amt": math.fsum(split_amts) if split_amts else None,
            "split_payees": len({e["iban"] for e in split}),
            "split_has_q": qiban is not None and any(e["iban"] == qiban for e in split),
        }
    hv = hist or {}

    # ps_win / ps_own / psend
    psend = None
    if qiban is not None:
        w7_lo = t - timedelta(days=SENDERS_SHORT_DAYS)
        w30_lo = t - timedelta(days=RECENT_DAYS)
        old_hi = t - timedelta(hours=NEW_SENDERS_HOURS)
        s7: set = set()
        s30: set = set()
        sold: set = set()
        o7: set = set()
        o30: set = set()
        oold: set = set()
        for e in ev:
            k = e["known_at"]
            if e["iban"] != qiban or k is None or not (w30_lo <= k < t):
                continue
            sender = e["customer_id"]
            own = e["own_since"] is not None and e["own_since"] <= t
            if sender is not None:
                s30.add(sender)
                if k >= w7_lo:
                    s7.add(sender)
                if k < old_hi:
                    sold.add(sender)
            if own and sender is not None:
                o30.add(sender)
                if k >= w7_lo:
                    o7.add(sender)
                if k < old_hi:
                    oold.add(sender)
        psend = {
            "senders_7d": len(s7) - len(o7),
            "senders_30d": len(s30) - len(o30),
            "new_senders_48h": (len(s30) - len(o30)) - (len(sold) - len(oold)),
        }

    # cev / chist
    acc_by_id: dict[Any, list[Row]] = {}
    for a in accounts:
        acc_by_id.setdefault(a["account_id"], []).append(a)
    cev_first: datetime | None = None
    cev_seen = False

    def _cev(et: datetime | None, k: datetime | None) -> None:
        nonlocal cev_first, cev_seen
        if k is None or k > t:
            return
        cev_seen = True
        if et is not None and (cev_first is None or et < cev_first):
            cev_first = et

    for x in transactions:
        for a in acc_by_id.get(x["account_id"], ()):
            if a["customer_id"] == cid:
                _cev(x["event_time"], x["known_at"])
    for o in out_all:
        if o["src"] == "pmt" and o["customer_id"] == cid:
            _cev(o["event_time"], o["known_at"])
    chist_first = cev_first if cev_seen else None

    # own_ib / mm
    own_ib: dict[Any, datetime] = {}  # iban → min(event_time); a group without event_time is not joined
    for a in accounts:
        if a["customer_id"] == cid and a["iban_hash"] is not None and a["event_time"] is not None:
            cur = own_ib.get(a["iban_hash"])
            if cur is None or a["event_time"] < cur:
                own_ib[a["iban_hash"]] = a["event_time"]
    tx_by_acc: dict[Any, list[Row]] = {}
    for x in transactions:
        tx_by_acc.setdefault(x["account_id"], []).append(x)
    mm_lo = t - timedelta(days=7)
    mm_rows = 0
    savings: list[float] = []
    loans: list[float] = []
    min_bal: float | None = None
    for a in accounts:
        if a["customer_id"] != cid:
            continue
        for x in tx_by_acc.get(a["account_id"], ()):
            et, k = x["event_time"], x["known_at"]
            if et is None or k is None or not (mm_lo < et < t) or k > t:
                continue
            mm_rows += 1
            cp = x["counterparty_iban_hash"]
            since = own_ib.get(cp) if cp is not None else None
            own_match = since is not None and since <= t
            amt = x["amount_eur"]
            _check_finite((amt, x["balance_after"]))
            if (a["account_type"] in SAVINGS_ACCOUNT_TYPES and x["direction"] == "DEBIT"
                    and (x["category"] == "OWN_TRANSFER" or own_match) and amt is not None):
                savings.append(amt)
            if x["direction"] == "CREDIT" and x["category"] == "LOAN_DISBURSEMENT" and amt is not None:
                loans.append(amt)
            if a["account_type"] is not None and a["account_type"] != "LOAN" and x["balance_after"] is not None:
                min_bal = x["balance_after"] if min_bal is None else min(min_bal, x["balance_after"])
    mm ={"savings_moved": math.fsum(savings) if savings else None,
          "loan_in": math.fsum(loans) if loans else None,
          "min_balance": min_bal} if mm_rows else None

    # lab / lab_run / wl
    wl_label = first_mule = None
    if pacc is not None:
        groups: dict[datetime, list[Row]] = {}
        for r in tables["labels"]:
            if r["subject_type"] == "ACCOUNT" and r["subject_id"] == pacc["payee_account_id"] and r["known_at"] is not None:
                groups.setdefault(r["known_at"], []).append(r)
        if groups:
            lab = {k: max(rows, key=lambda r: _struct_key((
                None if r["label"] is None else r["label"] == "MULE", r["label"])))["label"]
                for k, rows in groups.items()}
            ks = [k for k in lab if k <= t]
            if ks:
                k = max(ks)
                wl_label = lab[k]
                mules = [m for m, label in lab.items() if label == "MULE" and m <= k]
                first_mule = min(mules) if mules else None

    # ---------------------------------------------------------------- final row
    cpf = pf.get(qiban) if qiban is not None else None
    record_established = (prow is not None and prow["created_at"] is not None
                          and prow["created_at"] <= t - timedelta(days=PAYEE_RECORD_ESTABLISHED_DAYS))
    institution = _coalesce(prow["institution_type"] if prow else None, pany_it, pbank_it,
                            "BANK" if pacc is not None else None, "UNKNOWN")
    cv = c or {}
    dv = da or {}
    sv = s or {}
    payee_country = q["payee_country"]
    rem = q["remittance_info"]
    cur_new24 = cpf is None or cpf > t - timedelta(hours=SPLIT_HOURS)
    mule_bound = first_mule if wl_label == "MULE" and first_mule is not None else t

    if da is not None and dv["known_at"] is not None and dv["known_at"] <= t and (
            bal_known is None or dv["known_at"] >= bal_known):
        balance = dv["balance"]
    else:
        balance = bal_balance
    limit_cands = [x for x in (
        dv.get("limit_changed_at") if dv.get("limit_changed_at") is not None and dv["limit_changed_at"] <= t else None,
        sv.get("login_at") if sv.get("limit_changed_in_session") is True else None,
    ) if x is not None]
    limit_at = max(limit_cands) if limit_cands else None

    undefined = sid is None and sname is None
    n_pay = n_pay_sup or 0
    if undefined:
        sup_known = sup_cnt = sup_days = sup_ibans = sup_new = sup_changed = NAN
    else:
        sup_known = 1.0 if n_pay > 0 else 0.0
        sup_cnt = float(n_pay)
        sup_days = _days(t, sup_first)
        sup_ibans = float(n_ibans or 0)
        sup_changed = _days(t, changed_at)
    if undefined or qiban is None:
        sup_new = NAN
    elif n_pay == 0:
        sup_new = 0.0
    else:
        sup_new = 0.0 if snow else 1.0

    if payee_country is None or res is None:
        first_foreign = NAN
    elif payee_country == res:
        first_foreign = 0.0
    else:
        first_foreign = 1.0 if (hv.get("n_foreign") or 0) == 0 else 0.0

    if c is None:
        has_tc = NAN
        savings_7d = loan_7d = NAN
    else:
        has_tc = 1.0 if cv["trusted_contact_id"] is not None else 0.0
        savings_7d = float((mm or {}).get("savings_moved") or 0)
        mmv = mm or {}
        loan_7d = float((mmv.get("loan_in") or 0) + max(0, -(mmv.get("min_balance") or 0)))
    if not has_trusted_contact:
        has_tc = NAN

    platform = dev["platform"] if dev is not None else None
    return {
        "payment_id": pid,
        "customer_id": cid,
        "debtor_account_id": q["debtor_account_id"],
        "payee_account_id": pacc["payee_account_id"] if pacc else None,
        "payee_iban_hash": qiban,
        "as_of": t,
        # facts
        "fact_amount_eur": float(amount),
        "fact_customer_type": _coalesce(cv.get("customer_type"), "RETAIL"),
        "fact_protection_mode": _coalesce(cv.get("protection_mode"), "STANDARD"),
        "fact_is_own_account": bool((pacc is not None and pacc["payee_customer_id"] is not None
                                     and pacc["payee_customer_id"] == cid)
                                    or (prow is not None and prow["is_own_account"] is True)),
        "fact_payee_is_internal": pacc is not None,
        "fact_payee_account_id": pacc["payee_account_id"] if pacc else None,
        "fact_payee_on_watchlist": wl_label == "MULE",
        "fact_payee_established": cpf is not None and cpf < mule_bound,
        "fact_payee_institution_type": institution,
        "fact_payee_country_differs": _ne(payee_country, res),
        "fact_payee_mule_score": None,
        "fact_has_trusted_contact": c is not None and cv["trusted_contact_id"] is not None,
        # payment
        "amount_eur_log": math.log(1 + amount),
        "amount_x_p95": _div(amount, hv.get("p95")),
        "amount_vs_max": _div(amount, hv.get("max_amt")),
        "amount_share_of_balance": _div(amount, balance),
        "amount_vs_income": _div(amount, _INCOME_UPPER.get(cv.get("income_band_monthly_eur"))),
        "is_round_amount": _b2f(_sql_round(amount * 100) % 10000 == 0),
        "payment_type": q["payment_type"],
        "currency_differs": _b2f(_ne(q["currency"], dv.get("currency"))),
        "remittance_keywords": remittance_group(rem) if has_remittance else None,
        "remittance_empty": _b2f(_blank(rem)) if has_remittance else NAN,
        "remittance_name_mismatch": NAN,
        "channel": q["channel"],
        "channel_unusual": _b2f(_ne(q["channel"], cv.get("primary_channel"))),
        "hour_vs_usual": _div(hv.get("same_hour"), hv.get("n_pay")),
        "minutes_since_login": _minutes(t, sv.get("login_at")),
        # payee
        "payee_is_new": _b2f(not (cpf is not None and cpf < t) and not record_established),
        "minutes_since_payee_added": _minutes(t, prow["created_at"] if prow else None),
        "payee_prior_payments_60d": float(hv.get("payee_60") or 0),
        "payee_prior_payments_180d": float(hv.get("payee_n") or 0),
        "days_since_first_payment_to_payee": _days(t, cpf) if cpf is not None and cpf < t else NAN,
        "payee_amount_growth": (_div(amount, hv.get("payee_median"))
                                if (hv.get("payee_n") or 0) >= PAYEE_GROWTH_MIN_PAYMENTS else None),
        "payee_institution_type": institution,
        "payee_bank_code": q["payee_bank_code"],
        "payee_country": payee_country,
        "payee_country_differs": _b2f(_ne(payee_country, res)),
        "first_foreign_180d": first_foreign,
        "vop_result": q["vop_result"],
        "vop_overridden": _b2f(q["vop_overridden"]),
        "payee_name_type": prow["name_type"] if prow else None,
        "payee_boc_senders_7d": float(psend["senders_7d"] if psend else 0),
        "payee_boc_senders_30d": float(psend["senders_30d"] if psend else 0),
        "payee_new_senders_48h": float(psend["new_senders_48h"] if psend else 0),
        "payee_mule_score": NAN,
        # supplier
        "supplier_known": sup_known,
        "supplier_prior_payments_count": sup_cnt,
        "supplier_days_since_first_payment": sup_days,
        "supplier_distinct_ibans_count": sup_ibans,
        "iban_new_for_known_supplier": sup_new,
        "supplier_iban_changed_days_ago": sup_changed,
        # customer
        "age": _nz(cv.get("age")),
        "protection_mode": cv.get("protection_mode"),
        "self_declared_vulnerability": _b2f(cv.get("self_declared_vulnerability")),
        "previous_fraud_victim": _b2f(cv.get("previous_fraud_victim")),
        "digital_days": _days(t, cv.get("digital_since")),
        "customer_type": cv.get("customer_type"),
        "employment_status": cv.get("employment_status"),
        "income_band": _nz(_INCOME_RANK.get(cv.get("income_band_monthly_eur"))),
        "kyc_risk_rating": cv.get("kyc_risk_rating"),
        "customer_tenure_days": _days(t, cv.get("customer_since")),
        "account_age_days": _days(t, dv.get("opened_at")),
        "has_trusted_contact": has_tc,
        # history
        "history_days": 0.0 if chist_first is None else _days(t, chist_first),
        "n_payees_180d": float(hv.get("n_payees") or 0),
        "n_payments_180d": float(hv.get("n_pay") or 0),
        "p95_amount": _nz(hv.get("p95")),
        "out_count_30d": float(hv.get("out_30") or 0),
        "new_payees_30d": float(hv.get("new_payees_30") or 0),
        "max_balance_share_hist": _nz(hv.get("max_bal_share")),
        "supplier_share": _div(hv.get("n_supplier"), hv.get("n_cat")),
        # money movement
        "savings_moved_7d": savings_7d,
        "loan_or_overdraft_7d": loan_7d,
        "amount_to_new_payees_24h": float((hv.get("split_amt") or 0) + (amount if cur_new24 else 0)),
        "count_to_new_payees_24h": float((hv.get("split_payees") or 0)
                                         + (1 if cur_new24 and not hv.get("split_has_q") else 0)),
        # session and device
        "device_age_hours": _hours(t, min(dev_seen) if dev_seen else None),
        "device_platform": platform,
        "device_is_trusted": _b2f(dev["is_trusted"] if dev else None),
        "on_active_call": _b2f(sv.get("on_active_call")),
        "call_detection_available": NAN if platform is None else (1.0 if platform in CALL_DETECTION_PLATFORMS else 0.0),
        "remote_access_active": _b2f(sv.get("remote_access_active")),
        "screen_sharing_active": _b2f(sv.get("screen_sharing_active")),
        "limit_raised_hours_ago": _hours(t, limit_at),
        "password_reset_7d": _b2f(sv.get("password_reset_last_7d")),
        "payee_added_in_session": _b2f(sv.get("payee_added_in_session")),
        "iban_pasted": _b2f(sv.get("iban_pasted")),
        "ip_country_differs": _b2f(_ne(sv.get("ip_country"), res)),
        "vpn_or_proxy": _b2f(sv.get("vpn_or_proxy")),
        "session_duration_s": _nz(sv.get("session_duration_s")),
        "amount_pasted": _b2f(sv.get("amount_pasted")),
        # external scores
        "bank_fraud_score": _nz(q["bank_fraud_score"]),
        "sender_mule_score": NAN,
        # auxiliary
        "_has_customer": c is not None,
        "_has_account": da is not None,
        "_has_device": dev is not None,
        "_has_session": s is not None,
    }
