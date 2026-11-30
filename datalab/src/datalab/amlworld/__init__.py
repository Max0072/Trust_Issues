"""IBM AMLworld (HI/LI-Small…Large) → the Trust Issues upload contract (upload form).

Source: "IBM Transactions for Anti Money Laundering", licence CDLA-Sharing-1.0.
Purpose: training model 3 (mule) on open data.

What the adapter does
---------------------
* Picks the "home" banks (``home_banks``): their accounts become BoC accounts. Every posting
  involving a home account gives a ``transactions`` row for the home side (DEBIT for the sender, CREDIT
  for the receiver); a posting between two home accounts gives two rows.
* An account gets the ``MULE`` label if it took part in a posting with ``Is Laundering = 1``
  (``mule_rule``: ``any`` = either side, ``receiver`` = received, ``intermediary`` = both received
  and sent on). Accounts without such postings are ``NOT_MULE``; an account touched by a scheme but
  not passing the rule stays unlabelled. Label ``known_at`` is shifted by ``label_delay_days`` after the event,
  so that the label is not known at feature computation time.
* The source data has no ``balance_after``: the balance is reconstructed as the cumulative sum of postings
  from the minimal starting balance at which the account never goes negative.

What AMLworld lacks
-------------------
KYC, devices, sessions, payment orders and the payee list. Required KYC fields are filled
with one constant for everyone (``PLACEHOLDERS``): a constant feature carries no signal, and the model
does not use it. ``devices``, ``sessions``, ``payees``, ``payments`` are written empty.
Countries of external banks are assigned randomly by bank hash (``COUNTRY_WEIGHTS``); this is an assumption,
the data does not have them. All of the above goes into ``adapter_report.json``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import duckdb
import pandas as pd
import pyarrow as pa

from ti.contracts.entities import arrow_schema, write_entity

__all__ = ["convert", "make_iban", "PLACEHOLDERS", "FX_TO_EUR", "COUNTRY_WEIGHTS"]

# Constants in place of the missing KYC (the same for all customers).
PLACEHOLDERS: dict[str, Any] = {
    "age": 40,
    "residency_country": "CY",
    "kyc_risk_rating": "LOW",
    "employment_status": "EMPLOYED",
    "income_band_monthly_eur": "2500-5000",
    "primary_channel": "WEB",
    "protection_mode": "STANDARD",
}

# AMLworld currency name → (ISO 4217, rate to EUR). The rates are nominal (2022 level):
# they are only needed for a common amount scale.
FX_TO_EUR: dict[str, tuple[str, float]] = {
    "Euro": ("EUR", 1.0),
    "US Dollar": ("USD", 1.0),
    "UK Pound": ("GBP", 1.15),
    "Swiss Franc": ("CHF", 1.03),
    "Canadian Dollar": ("CAD", 0.76),
    "Australian Dollar": ("AUD", 0.68),
    "Yen": ("JPY", 0.0071),
    "Yuan": ("CNY", 0.144),
    "Rupee": ("INR", 0.0125),
    "Ruble": ("RUB", 0.0165),
    "Brazil Real": ("BRL", 0.19),
    "Mexican Peso": ("MXN", 0.05),
    "Saudi Riyal": ("SAR", 0.266),
    "Shekel": ("ILS", 0.29),
    "Bitcoin": ("BTC", 20000.0),
}

# External bank country: (country, share, BBAN length, bank code length). An adapter assumption.
COUNTRY_WEIGHTS: tuple[tuple[str, float, int, int], ...] = (
    ("CY", 0.55, 24, 3),
    ("GR", 0.10, 23, 3),
    ("DE", 0.10, 18, 8),
    ("LT", 0.08, 16, 5),
    ("FR", 0.05, 23, 5),
    ("ES", 0.04, 20, 4),
    ("BE", 0.03, 12, 3),
    ("AT", 0.03, 16, 5),
    ("EE", 0.02, 16, 2),
)
HOME_COUNTRY, HOME_BANK_CODE = "CY", "002"  # Bank of Cyprus

_RAW_COLUMNS = {
    "ts": "VARCHAR",
    "from_bank": "VARCHAR",
    "from_acct": "VARCHAR",
    "to_bank": "VARCHAR",
    "to_acct": "VARCHAR",
    "amt_recv": "DOUBLE",
    "cur_recv": "VARCHAR",
    "amt_paid": "DOUBLE",
    "cur_paid": "VARCHAR",
    "fmt": "VARCHAR",
    "is_laundering": "INTEGER",
}
_EMPTY_ENTITIES = ("devices", "sessions", "payees", "payments")


def _digits(seed: str, n: int) -> str:
    return str(int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 10**n).zfill(n)


def _unit(seed: str) -> float:
    return int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16) / 16**12


def _with_check(country: str, bban: str) -> str:
    numeric = bban + "".join(str(ord(ch) - 55) for ch in country) + "00"
    return f"{country}{98 - int(numeric) % 97:02d}{bban}"


def make_iban(bank: str, acct: str, home: bool) -> str:
    """A deterministic IBAN with a valid checksum. A home account is CY, bank code 002."""
    if home:
        return _with_check(HOME_COUNTRY, HOME_BANK_CODE + _digits(f"branch|{bank}", 5) + _digits(f"{bank}|{acct}", 16))
    u, acc = _unit(f"country|{bank}"), 0.0
    country, bban_len, code_len = COUNTRY_WEIGHTS[-1][0], COUNTRY_WEIGHTS[-1][2], COUNTRY_WEIGHTS[-1][3]
    for c, w, bl, cl in COUNTRY_WEIGHTS:
        acc += w
        if u < acc:
            country, bban_len, code_len = c, bl, cl
            break
    code = _digits(f"code|{bank}", code_len)
    if country == HOME_COUNTRY and code == HOME_BANK_CODE:
        code = "003"  # an external bank must not coincide with BoC
    return _with_check(country, code + _digits(f"{bank}|{acct}", bban_len - code_len))


def _pick_home_banks(con: duckdb.DuckDBPyConnection, home_banks: str) -> list[str]:
    counts = con.execute(
        """SELECT bank, count(DISTINCT acct) n FROM (
             SELECT from_bank bank, from_acct acct FROM raw UNION ALL SELECT to_bank, to_acct FROM raw)
           GROUP BY bank ORDER BY n DESC, bank"""
    ).fetchall()
    known = [b for b, _ in counts]
    if home_banks == "all":
        return known
    if home_banks.startswith("top:"):
        return known[: int(home_banks[4:])]
    wanted = [b.strip().lstrip("0") or "0" for b in home_banks.split(",") if b.strip()]
    missing = sorted(set(wanted) - set(known))
    if missing:
        raise ValueError(f"no such banks in the data: {missing}")
    return wanted


def convert(
    trans_csv: Path,
    out_dir: Path,
    *,
    accounts_csv: Path | None = None,
    home_banks: str = "top:20",
    mule_rule: Literal["any", "receiver", "intermediary"] = "any",
    label_delay_days: int = 14,
) -> dict[str, Any]:
    """Convert AMLworld to the upload form in ``out_dir``. Returns the report (the same as adapter_report.json).

    ``home_banks``: ``all``, ``top:N`` (the N banks with the most accounts) or comma-separated ids.
    """
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    con.execute("SET TimeZone = 'UTC'")
    cols = ", ".join(f"'{k}': '{v}'" for k, v in _RAW_COLUMNS.items())
    con.execute(
        f"""CREATE TABLE raw AS
            SELECT row_number() OVER () AS rn,
                   strptime(ts, '%Y/%m/%d %H:%M')::TIMESTAMP AT TIME ZONE 'UTC' AS ts,
                   coalesce(nullif(ltrim(from_bank, '0'), ''), '0') AS from_bank, from_acct,
                   coalesce(nullif(ltrim(to_bank, '0'), ''), '0') AS to_bank, to_acct,
                   amt_recv, cur_recv, amt_paid, cur_paid, fmt, is_laundering
            FROM read_csv(?, header = true, columns = {{{cols}}})""",
        [str(trans_csv)],
    )
    total_rows = con.execute("SELECT count(*) FROM raw").fetchone()[0]
    con.execute("DELETE FROM raw WHERE from_bank = to_bank AND from_acct = to_acct")  # postings to oneself
    used_rows = con.execute("SELECT count(*) FROM raw").fetchone()[0]

    unknown = [
        r[0]
        for r in con.execute("SELECT DISTINCT cur_paid FROM raw UNION SELECT DISTINCT cur_recv FROM raw").fetchall()
        if r[0] not in FX_TO_EUR
    ]
    if unknown:
        raise ValueError(f"no FX rate for currencies: {sorted(unknown)}")
    con.register("fx", pd.DataFrame([(k, iso, rate) for k, (iso, rate) in FX_TO_EUR.items()], columns=["cur", "iso", "rate"]))

    home = _pick_home_banks(con, home_banks)
    con.register("home", pd.DataFrame({"bank": home}))

    # Accounts of both sides and their IBANs.
    acct = con.execute(
        """SELECT bank, acct, bank IN (SELECT bank FROM home) AS is_home FROM (
             SELECT from_bank bank, from_acct acct FROM raw UNION SELECT to_bank, to_acct FROM raw)"""
    ).df()
    acct["iban"] = [make_iban(b, a, h) for b, a, h in zip(acct["bank"], acct["acct"], acct["is_home"])]
    acct["account_id"] = "acc_" + acct["bank"] + "_" + acct["acct"]
    if acct["iban"].duplicated().any():
        raise RuntimeError("synthetic IBAN collision")
    con.register("acct_df", acct)
    con.execute("CREATE TABLE acct AS SELECT * FROM acct_df")

    # Customers: Entity from the accounts file, otherwise one customer per account.
    if accounts_csv is not None:
        con.execute(
            """CREATE TABLE ent AS
               SELECT coalesce(nullif(ltrim(CAST("Bank ID" AS VARCHAR), '0'), ''), '0') AS bank,
                      CAST("Account Number" AS VARCHAR) AS acct,
                      CAST("Entity ID" AS VARCHAR) AS entity_id, CAST("Entity Name" AS VARCHAR) AS entity_name
               FROM read_csv(?, header = true, all_varchar = true)""",
            [str(accounts_csv)],
        )
    else:
        con.execute("CREATE TABLE ent (bank VARCHAR, acct VARCHAR, entity_id VARCHAR, entity_name VARCHAR)")
    con.execute(
        """CREATE TABLE own AS
           SELECT a.account_id, a.bank, a.acct, a.iban,
                  'cust_' || coalesce(e.entity_id, a.bank || '_' || a.acct) AS customer_id,
                  coalesce(e.entity_name, a.account_id) AS display_name,
                  CASE WHEN e.entity_name ILIKE 'Corporation%' THEN 'CORPORATE'
                       WHEN e.entity_name ILIKE 'Partnership%' OR e.entity_name ILIKE 'Sole Proprietorship%' THEN 'SME'
                       ELSE 'RETAIL' END AS customer_type
           FROM acct a LEFT JOIN (SELECT bank, acct, any_value(entity_id) entity_id, any_value(entity_name) entity_name
                                  FROM ent GROUP BY bank, acct) e USING (bank, acct)
           WHERE a.is_home"""
    )

    # Postings: one row per home side, the balance as a cumulative sum.
    leg = """SELECT r.rn, {n} AS leg, 'tx_' || r.rn || '_{s}' AS transaction_id, o.account_id, r.ts,
                    '{d}' AS direction, r.{amt} AS amount, f.iso AS currency, r.{amt} * f.rate AS amount_eur,
                    c.iban AS counterparty_iban, c.account_id AS counterparty_name, c.is_home AS cp_home,
                    r.fmt, r.is_laundering
             FROM raw r
             JOIN own o ON o.bank = r.{me}_bank AND o.acct = r.{me}_acct
             JOIN acct c ON c.bank = r.{cp}_bank AND c.acct = r.{cp}_acct
             JOIN fx f ON f.cur = r.{cur}"""
    con.execute(
        "CREATE TABLE legs AS "
        + leg.format(n=0, s="d", d="DEBIT", amt="amt_paid", cur="cur_paid", me="from", cp="to")
        + " UNION ALL "
        + leg.format(n=1, s="c", d="CREDIT", amt="amt_recv", cur="cur_recv", me="to", cp="from")
    )
    con.execute(
        """CREATE TABLE tx AS
           WITH s AS (
             SELECT *, sum(CASE WHEN direction = 'DEBIT' THEN -amount_eur ELSE amount_eur END)
                         OVER (PARTITION BY account_id ORDER BY ts, rn, leg) AS cum
             FROM legs)
           SELECT *, round(greatest(0, -min(cum) OVER (PARTITION BY account_id)) + cum, 2) AS balance_after FROM s"""
    )
    transactions = con.sql(
        """SELECT transaction_id, account_id, ts AS booking_datetime, direction, amount, currency,
                  round(amount_eur, 2) AS amount_eur, counterparty_iban, counterparty_name,
                  CASE WHEN fmt = 'Wire' THEN 'SWIFT' WHEN fmt = 'Credit Card' THEN 'CARD'
                       WHEN cp_home THEN 'INTERNAL' ELSE 'SEPA_CT' END AS payment_type,
                  CASE WHEN fmt = 'Cash' AND direction = 'DEBIT' THEN 'CASH_WITHDRAWAL' END AS category,
                  balance_after, ts AS event_time, ts AS known_at
           FROM tx ORDER BY ts, rn, leg"""
    ).to_arrow_table()

    t_min, t_max = con.execute("SELECT min(ts), max(ts) FROM raw").fetchone()
    opened = (t_min - timedelta(days=365)).date()
    con.execute("CREATE TABLE consts AS SELECT ?::DATE AS opened", [opened])

    accounts = con.sql(
        """SELECT o.account_id, o.customer_id, o.iban,
                  CASE WHEN o.customer_type = 'RETAIL' THEN 'CURRENT' ELSE 'BUSINESS' END AS account_type,
                  coalesce(s.currency, 'EUR') AS currency, coalesce(s.balance, 0.0) AS balance,
                  k.opened AS opened_at,
                  k.opened::TIMESTAMP AT TIME ZONE 'UTC' AS event_time, k.opened::TIMESTAMP AT TIME ZONE 'UTC' AS known_at
           FROM own o CROSS JOIN consts k
           LEFT JOIN (SELECT account_id, mode(currency) AS currency, arg_max(balance_after, (ts, rn, leg)) AS balance
                      FROM tx GROUP BY account_id) s USING (account_id)
           ORDER BY o.account_id"""
    ).to_arrow_table()

    ph = PLACEHOLDERS
    customers = con.sql(
        f"""SELECT customer_id, min(customer_type) AS customer_type, {ph['age']} AS age, k.opened AS customer_since,
                   '{ph['residency_country']}' AS residency_country, '{ph['kyc_risk_rating']}' AS kyc_risk_rating,
                   '{ph['employment_status']}' AS employment_status,
                   '{ph['income_band_monthly_eur']}' AS income_band_monthly_eur,
                   '{ph['primary_channel']}' AS primary_channel, '{ph['protection_mode']}' AS protection_mode,
                   min(display_name) AS display_name,
                   k.opened::TIMESTAMP AT TIME ZONE 'UTC' AS event_time, k.opened::TIMESTAMP AT TIME ZONE 'UTC' AS known_at
            FROM own CROSS JOIN consts k GROUP BY customer_id, k.opened ORDER BY customer_id"""
    ).to_arrow_table()

    rule = {"any": "TRUE", "receiver": "m.n_in > 0", "intermediary": "m.n_in > 0 AND m.n_out > 0"}[mule_rule]
    labels = con.sql(
        f"""WITH m AS (SELECT account_id, min(ts) AS first_ts, max(ts) AS last_ts,
                              count(*) FILTER (direction = 'CREDIT') AS n_in,
                              count(*) FILTER (direction = 'DEBIT') AS n_out
                       FROM tx WHERE is_laundering = 1 GROUP BY account_id),
                 a AS (SELECT account_id, min(ts) AS first_ts FROM tx GROUP BY account_id)
            SELECT 'ACCOUNT' AS subject_type, o.account_id AS subject_id,
                   CASE WHEN m.account_id IS NULL THEN 'NOT_MULE' ELSE 'MULE' END AS label, 'AML' AS source,
                   coalesce(m.first_ts, a.first_ts, ?::TIMESTAMPTZ) AS event_time,
                   coalesce(m.last_ts, ?::TIMESTAMPTZ) + to_days(?) AS known_at
            FROM own o LEFT JOIN m USING (account_id) LEFT JOIN a USING (account_id)
            WHERE m.account_id IS NULL OR ({rule})
            ORDER BY o.account_id""",
        params=[t_min, t_max, label_delay_days],
    ).to_arrow_table()

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {
        "customers": write_entity(out_dir / "customers.parquet", customers, "customers", stored=False),
        "accounts": write_entity(out_dir / "accounts.parquet", accounts, "accounts", stored=False),
        "transactions": write_entity(out_dir / "transactions.parquet", transactions, "transactions", stored=False),
        "labels": write_entity(out_dir / "labels.parquet", labels, "labels", stored=False),
    }
    for entity in _EMPTY_ENTITIES:
        empty = pa.Table.from_pylist([], schema=arrow_schema(entity, stored=False))
        rows[entity] = write_entity(out_dir / f"{entity}.parquet", empty, entity, stored=False)

    mules = con.execute("SELECT count(*) FROM (SELECT DISTINCT account_id FROM tx WHERE is_laundering = 1)").fetchone()[0]
    labelled = labels.column("label").to_pylist().count("MULE")
    report: dict[str, Any] = {
        "source": {"dataset": "IBM AMLworld", "license": "CDLA-Sharing-1.0", "trans_csv": trans_csv.name,
                   "accounts_csv": accounts_csv.name if accounts_csv else None},
        "params": {"home_banks": home_banks, "mule_rule": mule_rule, "label_delay_days": label_delay_days},
        "period": {"from": t_min.isoformat(), "to": t_max.isoformat()},
        "source_rows": {"total": total_rows, "self_transfers_dropped": total_rows - used_rows},
        "home_bank_ids": home,
        "rows": rows,
        "labels": {"MULE": labelled, "NOT_MULE": rows["labels"] - labelled, "accounts_in_laundering_any_side": mules,
                   "unlabelled": mules - labelled},
        "assumptions": {
            "placeholders": {**ph, "customer_since": str(opened), "accounts.opened_at": str(opened)},
            "balance_after": "cumulative sum of postings from the minimal non-negative starting balance",
            "external_bank_country": "random by bank hash, weights COUNTRY_WEIGHTS",
            "fx_to_eur": {iso: rate for iso, rate in FX_TO_EUR.values()},
            "payment_type": {"Wire": "SWIFT", "Credit Card": "CARD", "between own accounts": "INTERNAL", "other": "SEPA_CT"},
            "category": "CASH_WITHDRAWAL for outgoing Cash-format payments, otherwise empty",
            "empty_entities": list(_EMPTY_ENTITIES),
        },
    }
    (out_dir / "adapter_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
