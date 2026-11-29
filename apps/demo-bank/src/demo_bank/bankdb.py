"""The demo bank's own database: customers, accounts, payees, payments… — a dataset folder in the core's upload
format (``customers.parquet``, ``accounts.parquet``, …, ``control_cases.json``).

The bank owns the data. Everything the screens show comes from here: who the customers are, their account and
balance, the payees they have paid and how often, and the scenario templates filled from each customer's own
history. Nothing about customers is written in code. The service (the core) takes a copy of this database
through the export routes (``/bank/export/*``); the bank remembers when it did.

The folder is ``DEMO_BANK_DATA``; by default the small database shipped inside the package (``bankdata/``).
Read with pandas/pyarrow (already installed with the core package ``ti``). Read once at start.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd

from ti.contracts.entities import iban_bank_code
from ti.features.definitions import CRYPTO_INSTITUTIONS
from ti.sources.bank import CONTROL_CASES, fingerprint

DEFAULT_DIR = Path(__file__).parent / "bankdata"
CRYPTO = ("CRYPTO_VASP", "CRYPTO", "EMI")
"""Payee institutions a scam investment goes to."""
PINNED = ("demo_despina", "demo_andreas", "demo_alex")
"""Customers shown first in the presenter's list (DEMO_PINNED_CUSTOMERS); ids not in the data are skipped."""
ACCOUNT_NAMES = {"CURRENT": "Current account", "BUSINESS": "Business account", "SAVINGS": "Savings account"}

# --- a new random payee (Demo controls → New payee) ---------------------------------------------------------------
NEW_PAYEE_KINDS = ("person", "company", "crypto")
"""person / company — an account at an ordinary bank; crypto — a crypto exchange or payment app (EMI): an IBAN at an
institution the core counts as one (``ti.features.definitions.CRYPTO_INSTITUTIONS``), taken from the bank's payees."""
# Used only when the bank's data has no bank account of the country to copy the IBAN layout from: a common bank code
# and the length of the rest of the BBAN (digits). Lengths are the countries' IBAN lengths.
BANK_FALLBACK = {"CY": ("00200128", 16), "GR": ("0110125", 16), "DE": ("10010010", 10), "GB": ("NWBK601613", 8),
                 "MT": ("VALL22013", 18), "LT": ("73000", 11), "EE": ("2200", 12), "BG": ("UNCR70001", 9)}
NEW_PAYEE_COUNTRIES = ("CY", "LT", "GR", "DE", "GB", "MT", "EE", "BG")
_FIRST = {  # (men, women)
    "CY": (["Andreas", "Christos", "Nikos", "Panayiotis"], ["Eleni", "Andri", "Sofia", "Katerina"]),
    "GR": (["Giorgos", "Dimitris", "Kostas", "Nikos"], ["Eleni", "Ioanna", "Vasiliki", "Anna"]),
    "LT": (["Tomas", "Mantas", "Lukas", "Jonas"], ["Ieva", "Gabija", "Rasa", "Austėja"]),
    "DE": (["Lukas", "Jonas", "Felix", "Paul"], ["Anna", "Lea", "Sophie", "Marie"]),
    "GB": (["James", "Oliver", "Harry", "Jack"], ["Emily", "Sophie", "Charlotte", "Amelia"]),
    "MT": (["Joseph", "Matthew", "Luke", "Daniel"], ["Maria", "Rebecca", "Martina", "Claire"]),
    "EE": (["Martin", "Kristjan", "Karl", "Andres"], ["Liis", "Kertu", "Triin", "Kadri"]),
    "BG": (["Georgi", "Ivan", "Nikolay", "Dimitar"], ["Maria", "Elena", "Petya", "Desislava"]),
}
_LAST = {"CY": ["Christodoulou", "Pavlou", "Hadjigeorgiou", "Michael", "Stylianou", "Antoniou", "Kyriakou"],
         "GR": ["Papadopoulos", "Nikolaidis", "Georgiou", "Karagiannis", "Vlachos", "Oikonomou", "Pappas"],
         "LT": ["Kazlauskas", "Jankauskas", "Petrauskas", "Stankevičius", "Vasiliauskas", "Žukauskas", "Butkus"],
         "DE": ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Becker", "Hoffmann"],
         "GB": ["Smith", "Jones", "Taylor", "Brown", "Wilson", "Evans", "Walker"],
         "MT": ["Borg", "Camilleri", "Vella", "Farrugia", "Zammit", "Galea", "Micallef"],
         "EE": ["Tamm", "Saar", "Sepp", "Mägi", "Kask", "Kukk", "Rebane"],
         "BG": ["Ivanov", "Georgiev", "Dimitrov", "Petrov", "Nikolov", "Stoyanov", "Todorov"]}


def _her_surname(country: str, last: str) -> str:
    """A woman's form of a surname where the language has one (Greek, Lithuanian, Bulgarian)."""
    if country == "GR":
        return re.sub(r"(os|is|as)$", lambda m: {"os": "ou", "is": "i", "as": "a"}[m.group(1)], last)
    if country == "LT":
        return re.sub(r"(as|is|us)$", "ienė", last)
    if country == "BG":
        return last + "a"
    return last


_FIRM_WORDS = ["Atlas", "Nova", "Meridian", "Blue Harbour", "Olympus", "Northwind", "Silverline", "Keystone", "Aurora",
               "Pioneer", "Vertex", "Lighthouse"]
_FIRM_TRADES = ["Trading", "Logistics", "Consulting", "Imports", "Home Supplies", "Electronics", "Holdings", "Services"]
_FIRM_FORM = {"CY": "{} Ltd", "GR": "{} S.A.", "LT": "UAB {}", "DE": "{} GmbH", "GB": "{} Ltd", "MT": "{} Ltd",
              "EE": "{} OÜ", "BG": "{} EOOD"}
_FILE = re.compile(r"^[a-z][a-z0-9_]{0,63}\.(parquet|json)$")


def norm_iban(v: Any) -> str:
    return re.sub(r"\s+", "", str(v or "")).upper()


def _s(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return None
    s = str(v).strip()
    return s or None


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _iso(v: Any) -> str | None:
    if v is None or v is pd.NaT:
        return None
    try:
        t = pd.Timestamp(v)
    except (TypeError, ValueError):
        return None
    if pd.isna(t):
        return None
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.isoformat().replace("+00:00", "Z")


def money_round(x: float) -> float:
    """An amount a person would type: whole euros from 100, cents below."""
    return float(round(x)) if x >= 100 else round(x, 2)


def floor_nice(x: float) -> float:
    """Round down to a round figure: 48,551 → 48,000; 1,080 → 1,000; 360.3 → 360."""
    step = 1000 if x >= 10_000 else 100 if x >= 1000 else 10 if x >= 100 else 1
    return float(math.floor(x / step) * step)


def iban_with_check(country: str, bban: str) -> str:
    num = "".join(str(int(c, 36)) for c in (bban + country + "00").upper())
    return f"{country.upper()}{98 - int(num) % 97:02d}{bban.upper()}"


def iban_valid(iban: str) -> bool:
    """ISO 13616 check: letters and digits, the check digits mod 97 == 1."""
    n = norm_iban(iban)
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{8,30}", n):
        return False
    return int("".join(str(int(c, 36)) for c in n[4:] + n[:4])) % 97 == 1


def _percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def other_iban(iban: str, seed: str, taken: set[str]) -> str:
    """Another valid IBAN of the same country and length (new bank details for the same payee), not one in ``taken``."""
    iban = norm_iban(iban)
    country, bban = iban[:2], iban[4:]
    for n in range(100):
        digits = "".join(str(int(c, 16) % 10) for c in hashlib.sha256(f"{seed}:{n}".encode()).hexdigest())
        it = iter(digits)
        new = iban_with_check(country, "".join(next(it) if c.isdigit() else c for c in bban))
        if new != iban and new not in taken:
            return new
    raise ValueError("no free IBAN")


@dataclass
class Payee:
    iban: str
    name: str
    payments: int = 0
    last_paid_at: str | None = None
    amounts: list[float] = field(default_factory=list)
    last_ref: str | None = None
    types: dict[str, int] = field(default_factory=dict)
    own: bool = False
    institution: str | None = None
    bic: str | None = None
    last_amount: float | None = None

    @property
    def typical(self) -> float | None:
        return money_round(median(self.amounts)) if self.amounts else None

    @property
    def usual_type(self) -> str | None:
        return max(self.types, key=lambda k: self.types[k]) if self.types else None

    def view(self) -> dict[str, Any]:
        return {"name": self.name, "iban": self.iban, "payments": self.payments, "last_paid_at": self.last_paid_at,
                "last_amount": self.last_amount, "typical_amount": self.typical, "own_account": self.own,
                "country": self.iban[:2] or None, "bank_bic": self.bic, "institution_type": self.institution}


class BankDB:
    """The bank's tables in memory, read once from ``root``."""

    def __init__(self, root: Path | str | None = None, pinned: tuple[str, ...] | list[str] = PINNED) -> None:
        self.root = Path(root) if root else DEFAULT_DIR
        self.pinned = tuple(pinned)
        if not (self.root / "customers.parquet").is_file():
            raise FileNotFoundError(f"bank database: no customers.parquet in {self.root}")
        self.t: dict[str, pd.DataFrame] = {}
        for f in sorted(self.root.glob("*.parquet")):
            self.t[f.stem] = pd.read_parquet(f)
        self._manifest: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._served: dict[str, set[str]] = {}
        self.sync: dict[str, Any] = {"loaded_at": None, "customers": None, "fingerprint": None, "manifest_at": None}
        self._customers = self._build_customers()
        self._known_ibans = self._all_ibans()
        self._issued: set[str] = set()
        self._rng = random.Random()
        self._list = [self._list_item(c) for c in self._customers]

    def table(self, name: str) -> pd.DataFrame:
        return self.t.get(name, pd.DataFrame())

    # ------------------------------------------------------------ customers
    def _build_customers(self) -> list[dict[str, Any]]:
        out = []
        for r in self.table("customers").to_dict("records"):
            cid = _s(r.get("customer_id"))
            if not cid:
                continue
            full = _s(r.get("display_name")) or cid
            first = re.sub(r"[^\w-]+$", "", full.split()[0]) or full
            age = int(r["age"]) if _f(r.get("age")) is not None else None
            occupation = (_s(r.get("employment_status")) or "").replace("_", " ").lower() or None
            bits = [str(age) if age is not None else None, occupation]
            out.append({"customer_id": cid, "name": first, "full_name": full,
                        "note": ", ".join(b for b in bits if b), "age": age, "occupation": occupation,
                        "segment": _s(r.get("customer_type")), "pinned": cid in self.pinned})
        rank = {cid: i for i, cid in enumerate(self.pinned)}
        return sorted(out, key=lambda c: rank.get(c["customer_id"], len(rank)))  # stable: the rest in data order

    def _list_item(self, c: dict[str, Any]) -> dict[str, Any]:
        """A row of the presenter's customer list: who, the main account's balance, how many payees (not own)."""
        acc = self._main_account(c["customer_id"])
        return {**c, "balance": self.balance(acc) if acc is not None else None,
                "currency": (_s(acc.get("currency")) or "EUR") if acc is not None else None,
                "payees": sum(1 for p in self.payees(c["customer_id"]) if not p.own)}

    @property
    def total(self) -> int:
        return len(self._customers)

    def customers(self, q: str = "", offset: int = 0, limit: int = 20) -> dict[str, Any]:
        """Pinned customers first, then the rest in the data's order; search by name, id or occupation."""
        q = q.strip().lower()
        items = [c for c in self._list
                 if not q or q in c["full_name"].lower() or q in c["customer_id"].lower()
                 or q in (c["occupation"] or "") or q == (c["segment"] or "").lower()]
        return {"items": items[offset:offset + limit], "total": len(items), "offset": offset, "limit": limit}

    def customer(self, cid: str) -> dict[str, Any] | None:
        return next((c for c in self._customers if c["customer_id"] == cid), None)

    def default_customer(self) -> str | None:
        return self._customers[0]["customer_id"] if self._customers else None

    # -------------------------------------------------------------- profile
    def _accounts(self, cid: str) -> pd.DataFrame:
        a = self.table("accounts")
        return a[a["customer_id"] == cid] if "customer_id" in a else a.iloc[0:0]

    def _payments(self, cid: str) -> pd.DataFrame:
        p = self.table("payments")
        return p[p["customer_id"] == cid] if "customer_id" in p else p.iloc[0:0]

    def _main_account(self, cid: str) -> dict[str, Any] | None:
        acc = self._accounts(cid)
        if acc.empty:
            return None
        used = self._payments(cid)["debtor_account_id"].value_counts() if "debtor_account_id" in self._payments(cid) \
            else pd.Series(dtype=int)
        rank = {"CURRENT": 0, "BUSINESS": 1}

        def key(r: dict[str, Any]) -> tuple:
            return (-int(used.get(r["account_id"], 0)), rank.get(_s(r.get("account_type")) or "", 2))

        return sorted(acc.to_dict("records"), key=key)[0]

    def balance(self, account: dict[str, Any]) -> float | None:
        """The last ``balance_after`` on the account's statement, else the account's ``balance``; neither → None."""
        tx = self.table("transactions")
        if {"account_id", "balance_after"} <= set(tx.columns):
            mine = tx[(tx["account_id"] == account["account_id"]) & tx["balance_after"].notna()]
            if not mine.empty:
                order = "booking_datetime" if "booking_datetime" in mine else "event_time"
                return round(float(mine.sort_values(order)["balance_after"].iloc[-1]), 2)
        b = _f(account.get("balance"))
        return round(b, 2) if b is not None else None

    def payees(self, cid: str) -> list[Payee]:
        """Everyone this customer has sent money to (payments; else outgoing statement lines), with how often and
        how much, plus the payees saved in the bank they have not paid yet. Most paid first."""
        own = {norm_iban(i) for i in self._accounts(cid).get("iban", pd.Series(dtype=str)).dropna()}
        found: dict[str, Payee] = {}
        pm = self._payments(cid)
        rows: list[dict[str, Any]] = []
        if not pm.empty and "creditor_iban" in pm:
            pm = pm.sort_values("requested_at") if "requested_at" in pm else pm
            rows = [{"iban": r.get("creditor_iban"), "name": r.get("creditor_name"), "amount": r.get("amount_eur",
                     r.get("amount")), "at": r.get("requested_at"), "ref": r.get("remittance_info"),
                     "type": r.get("payment_type"), "bic": r.get("creditor_bic")} for r in pm.to_dict("records")]
        else:
            tx = self.table("transactions")
            if {"account_id", "direction", "counterparty_iban"} <= set(tx.columns):
                accs = set(self._accounts(cid)["account_id"])
                mine = tx[tx["account_id"].isin(accs) & (tx["direction"] == "DEBIT") & tx["counterparty_iban"].notna()]
                if "payment_type" in mine:
                    mine = mine[mine["payment_type"] != "CARD"]
                rows = [{"iban": r.get("counterparty_iban"), "name": r.get("counterparty_name"),
                         "amount": r.get("amount_eur", r.get("amount")), "at": r.get("booking_datetime"),
                         "ref": r.get("remittance_info"), "type": r.get("payment_type")}
                        for r in mine.sort_values("booking_datetime").to_dict("records")]
        for r in rows:
            iban = norm_iban(r["iban"])
            if not iban:
                continue
            p = found.setdefault(iban, Payee(iban=iban, name=_s(r["name"]) or iban, own=iban in own))
            p.payments += 1
            p.name = _s(r["name"]) or p.name
            p.last_paid_at = _iso(r["at"]) or p.last_paid_at
            if (a := _f(r["amount"])) is not None and a > 0:
                p.amounts.append(a)
                p.last_amount = round(a, 2)
            p.bic = _s(r.get("bic")) or p.bic
            p.last_ref = _s(r["ref"]) or p.last_ref
            if t := _s(r["type"]):
                p.types[t] = p.types.get(t, 0) + 1
        saved = self.table("payees")
        if "customer_id" in saved:
            for r in saved[saved["customer_id"] == cid].to_dict("records"):
                iban = norm_iban(r.get("iban"))
                if not iban:
                    continue
                p = found.setdefault(iban, Payee(iban=iban, name=_s(r.get("name")) or iban))
                p.own = p.own or bool(r.get("is_own_account")) or iban in own
                p.institution = _s(r.get("institution_type")) or p.institution
                p.bic = _s(r.get("bank_bic")) or p.bic
        return sorted(found.values(), key=lambda p: (-p.payments, p.name))

    def payee_context(self, cid: str, iban: str, name: str) -> dict[str, Any] | None:
        """For one payment: how often this customer has paid this IBAN, whether the name is one they have paid,
        whether the IBAN is a crypto platform. None — not the bank's customer."""
        if self.customer(cid) is None:
            return None
        payees = self.payees(cid)
        iban, name = norm_iban(iban), name.strip().lower()
        same = next((p for p in payees if p.iban == iban), None)
        crypto = any(norm_iban(r.get("iban")) == iban and (_s(r.get("institution_type")) or "") in CRYPTO
                     for r in self._bank_payees())
        return {"payee_payments": same.payments if same else 0, "crypto": crypto,
                "name_known": any(p.payments > 0 and p.name.strip().lower() == name for p in payees)}

    def device(self, cid: str) -> str | None:
        d = self.table("devices")
        if "customer_id" not in d:
            return None
        d = d[d["customer_id"] == cid]
        if d.empty:
            return None
        if "is_trusted" in d and d["is_trusted"].fillna(False).astype(bool).any():
            d = d[d["is_trusted"].fillna(False).astype(bool)]
        order = "first_seen_at" if "first_seen_at" in d else "device_id"
        return str(d.sort_values(order)["device_id"].iloc[-1])

    def profile(self, cid: str) -> dict[str, Any] | None:
        c = self.customer(cid)
        if c is None:
            return None
        acc = self._main_account(cid)
        payees = self.payees(cid)
        account = None
        if acc is not None:
            iban = norm_iban(acc.get("iban"))
            account = {"account_id": acc["account_id"], "name": ACCOUNT_NAMES.get(_s(acc.get("account_type")) or "",
                                                                                     "Account"),
                       "iban_last4": iban[-4:] if iban else None, "currency": _s(acc.get("currency")) or "EUR",
                       "balance": self.balance(acc)}
        summary = self.summary(cid, payees)
        return {**c, "account": account, "device_id": self.device(cid),
                "payer": summary, "quick_amounts": self.quick_amounts(summary, account),
                "payees": [p.view() for p in payees],
                "templates": self.templates(cid, account, payees)}

    def summary(self, cid: str, payees: list[Payee]) -> dict[str, Any]:
        """Who this customer is as a payer, only from the data: their payments to others (not own accounts) — median
        and p95 amount, how many a month (over the span of their history), the channel they pay through most and the
        device (its platform) the bank trusts."""
        amounts = [a for p in payees if not p.own for a in p.amounts]
        pm = self._payments(cid)
        n = sum(p.payments for p in payees if not p.own)
        per_month = None  # only from payments (requested_at); a statement-only history has no reliable span
        if n and "requested_at" in pm and not pm.empty:
            at = pd.to_datetime(pm["requested_at"], utc=True).dropna()
            if not at.empty:
                months = max(1.0, (at.max() - at.min()).days / 30.44)
                per_month = round(n / months, 1)
        channel = None
        if "channel" in pm and pm["channel"].notna().any():
            channel = str(pm["channel"].dropna().mode().iloc[0])
        dev, platform = self.device(cid), None
        d = self.table("devices")
        if dev and {"device_id", "platform"} <= set(d.columns):
            row = d[d["device_id"] == dev]
            platform = _s(row["platform"].iloc[0]) if not row.empty else None
        return {"payments": n, "median_amount": money_round(median(amounts)) if amounts else None,
                "p95_amount": money_round(_percentile(amounts, 0.95)) if amounts else None,
                "per_month": per_month, "channel": channel, "device_platform": platform}

    @staticmethod
    def quick_amounts(summary: dict[str, Any], account: dict[str, Any] | None) -> dict[str, float | None]:
        """Amount shortcuts under the phone's amount: usual (median), large (≈ p95 × 3), almost all (≈ 90 % of the
        balance). None — no data for it."""
        bal = account["balance"] if account else None
        med, p95 = summary.get("median_amount"), summary.get("p95_amount")
        return {"usual": med, "large": floor_nice(3 * p95) if p95 else None,
                "almost_all": floor_nice(0.9 * bal) if bal and bal > 0 and floor_nice(0.9 * bal) > 0 else None}

    # ------------------------------------------------------------ templates
    def _bank_payees(self) -> list[dict[str, Any]]:
        saved = self.table("payees")
        return saved.to_dict("records") if not saved.empty else []

    def templates(self, cid: str, account: dict[str, Any] | None, payees: list[Payee]) -> list[dict[str, Any]]:
        """Scenario templates filled from this customer's data. One that the data cannot fill is unavailable,
        with the reason. Amounts never exceed the balance."""
        balance = account["balance"] if account else None
        paid = [p for p in payees if p.payments > 0 and not p.own]
        usual_amounts = [a for p in paid for a in p.amounts]
        usual = money_round(median(usual_amounts)) if usual_amounts else None
        known = {p.iban for p in payees if p.payments > 0}
        mine = {p.iban for p in payees}
        out: list[dict[str, Any]] = []

        def add(key: str, label: str, form: dict[str, Any] | None, why: str | None = None) -> None:
            if form is not None and account is None:
                form, why = None, "This customer has no account"
            if form is not None and balance is not None and form["amount"] > balance:
                form, why = None, f"Needed €{form['amount']:,.2f} is above the balance"
            out.append({"key": key, "label": label, "available": form is not None, "reason": None if form else why,
                        "form": form})

        def form(name: str, iban: str, amount: float, ref: str = "", type_: str = "SEPA_INSTANT", vop: str = "MATCH",
                 **signals: bool) -> dict[str, Any]:
            return {"name": name, "iban": iban, "amount": amount, "ref": ref, "type": type_, "vop": vop,
                    "signals": {"on_active_call": False, "remote_access_active": False, "iban_pasted": False,
                                **signals}}

        top = paid[0] if paid else None
        no_paid = "No past payments to other people in this customer's history"
        # 1. usual payment: the most frequent payee, the usual amount to them
        add("usual", "Usual payment", form(top.name, top.iban, top.typical or 0, top.last_ref or "",
                                           top.usual_type or "SEPA_CT") if top and top.typical else None, no_paid)
        # 2. the same payee, new bank details pasted in this session
        if top and top.typical:
            new = other_iban(top.iban, f"{cid}:{top.iban}", mine | known)
            add("new_iban", "Same payee, new bank details",
                form(top.name, new, top.typical, ((top.last_ref + ", ") if top.last_ref else "") + "new bank details",
                     "SEPA_CT", "CLOSE_MATCH", iban_pasted=True))
        else:
            add("new_iban", "Same payee, new bank details", None, no_paid)
        # 3. a purchase from someone they have never paid, an amount within their usual
        shop = next((p for p in payees if p.payments == 0 and not p.own and (p.institution or "BANK") not in CRYPTO),
                    None)
        shop_row = {"name": shop.name, "iban": shop.iban} if shop else next(
            ({"name": _s(r.get("name")), "iban": norm_iban(r.get("iban"))} for r in self._bank_payees()
             if norm_iban(r.get("iban")) not in mine | known and not r.get("is_own_account")
             and (_s(r.get("institution_type")) or "BANK") not in CRYPTO and _s(r.get("name"))), None)
        add("purchase", "New payee, purchase",
            form(shop_row["name"], shop_row["iban"], usual, "Order payment") if shop_row and usual else None,
            "No usual amount in this customer's history" if shop_row else "No payee in the bank's data this customer "
                                                                           "has not paid")
        # 4. investment: a crypto platform they have never paid, a large amount for them (a share of the balance)
        crypto = next(({"name": p.name, "iban": p.iban} for p in payees
                       if p.payments == 0 and (p.institution or "") in CRYPTO), None) or next(
            ({"name": _s(r.get("name")), "iban": norm_iban(r.get("iban"))} for r in self._bank_payees()
             if (_s(r.get("institution_type")) or "") in CRYPTO and norm_iban(r.get("iban")) not in known
             and _s(r.get("name"))), None)
        if crypto is None:
            add("investment", "Investment", None, "No crypto platform among the bank's payees")
        elif balance is None or balance <= 0:
            add("investment", "Investment", None, "Balance unknown")
        else:
            amount = floor_nice(min(0.6 * balance, max(0.3 * balance, 3 * (usual or 0))))
            add("investment", "Investment", form(crypto["name"], crypto["iban"], amount, "Deposit to trading account")
                if amount > 0 else None, "Balance too small")
        # 5. "safe account" call: almost all the balance to a new payee — another customer's account in this bank
        mule = self._safe_account_payee(cid, known)
        if mule is None:
            add("safe_account", "“Safe account” call", None, "No other customer's account in the bank to send to")
        elif balance is None or balance <= 0:
            add("safe_account", "“Safe account” call", None, "Balance unknown")
        else:
            amount = floor_nice(0.9 * balance)
            add("safe_account", "“Safe account” call",
                form(mule["name"], mule["iban"], amount, "", "INTERNAL", on_active_call=True, iban_pasted=True)
                if amount > 0 else None, "Balance too small")
        return out

    def _safe_account_payee(self, cid: str, known: set[str]) -> dict[str, str] | None:
        """The newest account of another customer that this one has never paid (a money mule's fresh account)."""
        a = self.table("accounts")
        if "customer_id" not in a or "iban" not in a:
            return None
        others = a[(a["customer_id"] != cid) & a["iban"].notna()]
        if others.empty:
            return None
        order = "opened_at" if "opened_at" in others else "event_time" if "event_time" in others else "account_id"
        for r in sorted(others.to_dict("records"), key=lambda r: str(r.get(order) or ""), reverse=True):
            iban = norm_iban(r["iban"])
            if iban in known:
                continue
            who = self.customer(str(r["customer_id"]))
            return {"name": who["full_name"] if who else "Account holder", "iban": iban}
        return None

    # ------------------------------------------------------------ new payee
    def _all_ibans(self) -> dict[str, str | None]:
        """Every IBAN in the bank's data → its institution type (from ``payees``; None where only payments or the
        statement show it). The bank's own accounts are marked ``OWN``."""
        out: dict[str, str | None] = {}
        for table, col in (("payments", "creditor_iban"), ("transactions", "counterparty_iban")):
            t = self.table(table)
            if col in t:
                for v in t[col].dropna().unique():
                    out.setdefault(norm_iban(v), None)
        p = self.table("payees")
        if "iban" in p:
            for r in p.to_dict("records"):
                if iban := norm_iban(r.get("iban")):
                    out[iban] = _s(r.get("institution_type")) or out.get(iban)
        a = self.table("accounts")
        if "iban" in a:
            for v in a["iban"].dropna():
                out[norm_iban(v)] = "OWN"
        return {k: v for k, v in out.items() if k}

    def _layouts(self, country: str, kind: str) -> list[tuple[str, str | None, str | None]]:
        """IBANs of the bank's data to copy the layout from: (iban, institution type, payee name of a platform).
        crypto — payees the bank marks as an institution the core counts as crypto/EMI; person/company — any other
        bank (not the bank's own accounts)."""
        names: dict[str, str] = {}
        p = self.table("payees")
        if {"iban", "name", "name_type"} <= set(p.columns):
            for r in p.to_dict("records"):
                if _s(r.get("name_type")) == "COMPANY" and _s(r.get("institution_type")) == "CRYPTO_VASP":
                    names[norm_iban(r.get("iban"))] = _s(r.get("name")) or ""
        out = []
        for iban, it in sorted(self._known_ibans.items()):
            if iban[:2] != country or it == "OWN" or not iban_valid(iban):
                continue
            if kind == "crypto" and it in CRYPTO_INSTITUTIONS:
                out.append((iban, it, names.get(iban)))
            elif kind != "crypto" and it in (None, "BANK"):
                out.append((iban, it, None))
        return out

    def new_payee_options(self) -> dict[str, Any]:
        """Countries and kinds the generator offers; a kind it cannot make for a country, with the reason."""
        off: dict[str, dict[str, str]] = {}
        for c in NEW_PAYEE_COUNTRIES:
            if not self._layouts(c, "crypto"):
                off.setdefault(c, {})["crypto"] = (f"No crypto exchange or payment app ({'/'.join(CRYPTO_INSTITUTIONS)})"
                                                   f" with a {c} IBAN among the bank's payees")
        return {"countries": list(NEW_PAYEE_COUNTRIES), "kinds": list(NEW_PAYEE_KINDS), "unavailable": off}

    def new_payee(self, country: str, kind: str, rng: random.Random | None = None) -> dict[str, Any]:
        """A plausible name and a valid IBAN of ``country`` (right length, check digits mod 97) that no one in the
        bank's data has and that was not handed out before. The bank code comes from an IBAN of the bank's data of
        that kind (crypto: an institution the core counts as crypto/EMI); person/company in a country with no bank
        account in the data — a common bank code of the country (``BANK_FALLBACK``). ValueError — cannot make it."""
        rng = rng or self._rng
        country, kind = country.upper(), kind.lower()
        if country not in NEW_PAYEE_COUNTRIES or kind not in NEW_PAYEE_KINDS:
            raise ValueError("unknown country or kind")
        layouts = self._layouts(country, kind)
        if kind == "crypto" and not layouts:
            raise ValueError(self.new_payee_options()["unavailable"][country]["crypto"])
        institution, platform = "BANK", None
        if layouts:
            base, it, platform = rng.choice(layouts)
            institution = it or "BANK"
            keep = len(iban_bank_code(base).split(":", 1)[1])
            bban = base[4:]
            make = lambda: bban[:keep] + "".join(str(rng.randrange(10)) if ch.isdigit() else ch  # noqa: E731
                                                  for ch in bban[keep:])
        else:
            code, rest = BANK_FALLBACK[country]
            make = lambda: code + "".join(str(rng.randrange(10)) for _ in range(rest))  # noqa: E731
        with self._lock:
            for _ in range(200):
                iban = iban_with_check(country, make())
                if iban not in self._known_ibans and iban not in self._issued:
                    self._issued.add(iban)
                    break
            else:
                raise ValueError("no free IBAN")
        woman = rng.random() < 0.5
        first, last = rng.choice(_FIRST[country][woman]), rng.choice(_LAST[country])
        last = _her_surname(country, last) if woman else last
        if kind == "company":
            name = _FIRM_FORM[country].format(f"{rng.choice(_FIRM_WORDS)} {rng.choice(_FIRM_TRADES)}")
        elif kind == "crypto" and platform:
            name = platform  # a new deposit account at the platform: the platform's name
        else:
            name = f"{first} {last}"  # a person; at an EMI — the person's own wallet account
        return {"name": name, "iban": iban, "country": country, "kind": kind, "institution_type": institution,
                "bank_code": iban_bank_code(iban), "layout_from_data": bool(layouts)}

    def seed_account(self) -> str | None:
        """For the fake guard's seeded mule alert: the newest account in the bank."""
        a = self.table("accounts")
        if a.empty or "account_id" not in a:
            return None
        order = "opened_at" if "opened_at" in a else "account_id"
        return str(sorted(a.to_dict("records"), key=lambda r: str(r.get(order) or ""))[-1]["account_id"])

    # --------------------------------------------------------------- export
    def files(self) -> list[Path]:
        fs = sorted(self.root.glob("*.parquet"))
        if (self.root / CONTROL_CASES).is_file():
            fs.append(self.root / CONTROL_CASES)
        return [f for f in fs if _FILE.match(f.name)]

    def manifest(self) -> dict[str, Any]:
        """What the service downloads: the files in the core's upload format, their sha256 and a fingerprint of
        the whole export (``ti.sources.bank.fingerprint``). Computed once; the files do not change at runtime."""
        m = self._manifest_data()
        with self._lock:
            self.sync["manifest_at"] = _now()
        return m

    def _manifest_data(self) -> dict[str, Any]:
        with self._lock:
            if self._manifest is None:
                files = []
                for f in self.files():
                    data = f.read_bytes()
                    rows = len(self.t[f.stem]) if f.suffix == ".parquet" and f.stem in self.t else None
                    files.append({"name": f.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                                  "rows": rows})
                self._manifest = {"fingerprint": fingerprint({f["name"]: f["sha256"] for f in files}),
                                  "files": files}
            return self._manifest

    def export_file(self, name: str) -> bytes | None:
        """A file of the export (only names in the manifest). When every file of the export has been taken,
        the bank records that the service loaded its data."""
        m = self._manifest_data()
        names = {f["name"] for f in m["files"]}
        if name not in names:
            return None
        data = (self.root / name).read_bytes()
        with self._lock:
            got = self._served.setdefault(m["fingerprint"], set())
            got.add(name)
            if got >= names:
                self.sync.update(loaded_at=_now(), customers=self.total, fingerprint=m["fingerprint"])
                got.clear()
        return data

    def sync_view(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.sync)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
