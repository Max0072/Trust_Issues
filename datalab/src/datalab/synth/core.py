"""World infrastructure: time, random number generators, counterparties, the operations buffer."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from datalab.synth.params import WorldParams
from datalab.synth.refdata import make_iban

DAY = 86400
HOUR = 3600
MIN = 60

PTYPES = ("SEPA_CT", "SEPA_INSTANT", "INTERNAL", "SWIFT", "CARD")
CATS = (
    "UTILITIES", "GROCERIES", "SALARY", "PENSION", "RENT", "TRANSFER", "SUPPLIER", "OTHER",
    "OWN_TRANSFER", "LOAN_DISBURSEMENT", "CASH_WITHDRAWAL",
)
CHANNELS = ("MOBILE", "WEB", "BRANCH")
VOPS = ("MATCH", "CLOSE_MATCH", "NO_MATCH", "NOT_AVAILABLE")
SCHEMES = ("SAFE_ACCOUNT", "INVESTMENT", "ROMANCE", "INVOICE", "PURCHASE", "OTHER")
PT = {n: i for i, n in enumerate(PTYPES)}
CT = {n: i for i, n in enumerate(CATS)}
CH = {n: i for i, n in enumerate(CHANNELS)}
VO = {n: i for i, n in enumerate(VOPS)}
SC = {n: i for i, n in enumerate(SCHEMES)}

# Payee mode (how the payee appeared in the customer's payee list).
PAYEE_ESTABLISHED, PAYEE_NEW_HONEST, PAYEE_NEW_IN_SESSION, PAYEE_NEW_EARLIER = 0, 1, 2, 3


def stream(seed: int, name: str) -> np.random.Generator:
    """An independent random number stream per component: changing one does not shift the others."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def hour_times(rng: np.random.Generator, day_start: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """A moment within the day: hour ~ normal in [lo, hi), minutes and seconds uniform."""
    n = len(day_start)
    mid, sd = (lo + hi) / 2, max(1.0, (hi - lo) / 4)
    h = np.clip(rng.normal(mid, sd, n), lo, hi - 1e-3)
    return (day_start + (h * HOUR).astype(np.int64) + rng.integers(0, 60, n)).astype(np.int64)


@dataclass
class Bank:
    code: str
    country: str
    bank_id: str
    bic: str
    name: str
    type: str
    weight: float


class Parties:
    """Counterparties: external ones (people, companies, institutions) and BoC accounts."""

    def __init__(self, params: WorldParams, seed: int) -> None:
        self.banks: list[Bank] = []
        for b in params.refdata.banks:
            country, bank_id = b["code"].split(":")
            self.banks.append(Bank(b["code"], country, bank_id, b["bic"], b["name"], b["type"], float(b["weight"])))
        self.bank_by_code = {b.code: i for i, b in enumerate(self.banks)}
        self.boc = self.bank_by_code["CY:002"]
        self.euro = set(params.refdata.euro_countries)
        self.sepa = set(params.refdata.sepa_countries)
        rng = stream(seed, "iban-serials")
        # Per-bank number counter: the bijection i → i·k mod 10^m gives unique "random" numbers.
        self._serial = {i: int(rng.integers(10_000, 1_000_000)) for i in range(len(self.banks))}
        self._mult = 7_919_311
        self.name: list[str] = []
        self.iban: list[str] = []
        self.bank: list[int] = []
        self.name_type: list[str] = []
        self.acc: list[int] = []
        self.kind: list[str] = []

    def by_type(self, t: str) -> list[int]:
        return [i for i, b in enumerate(self.banks) if b.type == t]

    def by_country(self, c: str) -> list[int]:
        return [i for i, b in enumerate(self.banks) if b.country == c]

    def _next_iban(self, bank: int) -> str:
        self._serial[bank] += 1
        b = self.banks[bank]
        num = (self._serial[bank] * self._mult) % 10**12
        return make_iban(b.country, b.bank_id, num)

    def add(self, names: list[str], banks: np.ndarray | list[int], name_type: str, kind: str,
            accs: list[int] | None = None) -> np.ndarray:
        start = len(self.name)
        for j, (nm, bk) in enumerate(zip(names, banks)):
            self.name.append(nm)
            self.iban.append(self._next_iban(int(bk)))
            self.bank.append(int(bk))
            self.name_type.append(name_type)
            self.acc.append(-1 if accs is None else accs[j])
            self.kind.append(kind)
        return np.arange(start, len(self.name), dtype=np.int64)

    def add_same_name(self, src_party: int, bank: int, name: str, kind: str) -> int:
        """A new IBAN under the same (or a similar) name: swapped payment details or an honest change of bank."""
        return int(self.add([name], [bank], self.name_type[src_party], kind)[0])

    def country(self, p: int) -> str:
        return self.banks[self.bank[p]].country

    def inst_type(self, p: int) -> str:
        return self.banks[self.bank[p]].type


# Operations buffer columns and their default values.
OP_DEFAULTS: dict[str, Any] = {
    "t": 0, "src": -1, "dst": -1, "src_party": -1, "dst_party": -1,
    "amount": np.nan, "share": np.nan, "cap": np.nan, "flex": False, "flex_u": 0.9, "min_amt": 1.0,
    "round100": False, "ptype": -2, "cat": -1, "channel": -1, "remit": -1,
    "digital": False, "dev_override": -1, "session_group": -1, "login_lead": np.nan,
    "payee_mode": PAYEE_ESTABLISHED, "call": 0, "remote": 0, "screen": 0, "pasted": -1, "pwd": 0,
    "limit_sess": 0, "vop": -1, "vop_override": False, "cancel": False, "bank_score": np.nan,
    "scheme": -1, "case": -1, "mule_out": False, "mule_idx": -1, "ext_scheme": -1, "ip_abroad": False,
    "honest_label": -1, "proc": -1,
}
OP_DTYPES: dict[str, Any] = {
    "t": np.int64, "src": np.int64, "dst": np.int64, "src_party": np.int64, "dst_party": np.int64,
    "amount": np.float64, "share": np.float64, "cap": np.float64, "flex": bool, "flex_u": np.float64,
    "min_amt": np.float64, "round100": bool, "ptype": np.int64, "cat": np.int64, "channel": np.int64,
    "remit": np.int64, "digital": bool, "dev_override": np.int64, "session_group": np.int64,
    "login_lead": np.float64, "payee_mode": np.int64, "call": np.int64, "remote": np.int64,
    "screen": np.int64, "pasted": np.int64, "pwd": np.int64, "limit_sess": np.int64, "vop": np.int64,
    "vop_override": bool, "cancel": bool, "bank_score": np.float64, "scheme": np.int64, "case": np.int64,
    "mule_out": bool, "mule_idx": np.int64, "ext_scheme": np.int64, "ip_abroad": bool,
    "honest_label": np.int64, "proc": np.int64,
}
PROCS: list[str] = []


def proc_id(name: str) -> int:
    if name not in PROCS:
        PROCS.append(name)
    return PROCS.index(name)


@dataclass
class Ops:
    """Operations buffer: every operation is a transfer src → dst (a BoC account or an external counterparty)."""

    chunks: list[dict[str, np.ndarray]] = field(default_factory=list)
    remits: list[str] = field(default_factory=list)
    _remit_idx: dict[str, int] = field(default_factory=dict)

    def remit(self, texts: list[str | None]) -> np.ndarray:
        out = np.full(len(texts), -1, dtype=np.int64)
        for i, s in enumerate(texts):
            if s is None:
                continue
            j = self._remit_idx.get(s)
            if j is None:
                j = len(self.remits)
                self.remits.append(s)
                self._remit_idx[s] = j
            out[i] = j
        return out

    def add(self, proc: str, **cols: Any) -> None:
        n = len(cols["t"])
        if n == 0:
            return
        chunk: dict[str, np.ndarray] = {}
        for k, v in cols.items():
            if k not in OP_DEFAULTS:
                raise KeyError(k)
            a = np.asarray(v)
            chunk[k] = np.full(n, a, dtype=OP_DTYPES[k]) if a.ndim == 0 else a.astype(OP_DTYPES[k])
        chunk["proc"] = np.full(n, proc_id(proc), dtype=np.int64)
        self.chunks.append(chunk)

    def frame(self) -> dict[str, np.ndarray]:
        total = sum(len(c["t"]) for c in self.chunks)
        out: dict[str, np.ndarray] = {}
        for k, d in OP_DEFAULTS.items():
            parts = [c[k] if k in c else np.full(len(c["t"]), d, dtype=OP_DTYPES[k]) for c in self.chunks]
            out[k] = np.concatenate(parts) if parts else np.zeros(0, dtype=OP_DTYPES[k])
        assert len(out["t"]) == total
        return out


def lograndom(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def pick(rng: np.random.Generator, options: dict[str, float], n: int) -> np.ndarray:
    keys = list(options)
    p = np.array([options[k] for k in keys], dtype=float)
    p = p / p.sum()
    return np.array(keys, dtype=object)[rng.choice(len(keys), n, p=p)]


def random_ids(rng: np.random.Generator, prefix: str, n: int, taken: set[str] | None = None) -> list[str]:
    """Random unique identifiers: they carry neither order nor label."""
    out: list[str] = []
    seen = set() if taken is None else taken
    while len(out) < n:
        vals = rng.integers(0, 2**48, n - len(out))
        for v in vals:
            s = f"{prefix}{int(v):012x}"
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out
