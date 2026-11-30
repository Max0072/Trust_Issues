"""Shared layer of feature definitions: windows, dictionaries, SQL fragments.

The offline table (DuckDB over the whole dataset version) and the online snapshot (the same SQL
over the data slice of one customer/payee) use the same definitions from here and from
:mod:`ti.features.sql`. So a feature cannot be computed differently in the two modes.

Time. A "last N" window is by ``event_time`` in (t − N, t); a row is visible only if
``known_at <= t``. Payment history is strictly before ``t`` (the current payment is not in it).
"""

from __future__ import annotations

from ti.contracts import INCOME_BAND_UPPER_EUR, IncomeBand

# --- Windows (days / hours) --------------------------------------------------
HISTORY_DAYS = 180
PAYEE_REPEAT_DAYS = 60
RECENT_DAYS = 30
SENDERS_SHORT_DAYS = 7
NEW_SENDERS_HOURS = 48
SPLIT_HOURS = 24
MONEY_MOVEMENT_DAYS = 7
MULE_SCORE_WINDOW_HOURS = 24
# payee_amount_growth is present only if there are at least this many past payments to this payee
# within HISTORY_DAYS.
PAYEE_GROWTH_MIN_PAYMENTS = 3
# A payee record (payees.created_at) older than this is "established": the payee is not new, even
# if the customer has not paid them yet. A record added minutes to days before the payment (this is
# how a payee is added on a fraudster's instructions) does not remove newness.
PAYEE_RECORD_ESTABLISHED_DAYS = 7
# A device younger than this is "new" (reason NEW_DEVICE_24H).
NEW_DEVICE_HOURS = 24

# Order outcomes where the money did not leave: excluded from customer and payee history.
EXCLUDED_OUTCOMES: tuple[str, ...] = ("CANCELLED_BY_CUSTOMER", "REJECTED")
# Transaction categories that are not a transfer to a payee.
NON_TRANSFER_CATEGORIES: tuple[str, ...] = ("OWN_TRANSFER", "CASH_WITHDRAWAL")
SAVINGS_ACCOUNT_TYPES: tuple[str, ...] = ("SAVINGS", "DEPOSIT")
CRYPTO_INSTITUTIONS: tuple[str, ...] = ("CRYPTO_VASP", "EMI")
# Also: the type from the payee's bank (fallback step of payee_institution_type) is derived only if
# all payees records of that bank (bank_code) known at t have one type from CRYPTO_INSTITUTIONS.
CALL_DETECTION_PLATFORMS: tuple[str, ...] = ("ANDROID",)

# Remittance keyword groups (order = priority). Value of the remittance_keywords feature.
REMITTANCE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SAFE_ACCOUNT", (
        "safe account", "safe acc", "secure account", "safety account", "protected account",
        "bank security", "безопасн", "ασφαλ",
    )),
    ("INVESTMENT", (
        "invest", "crypto", "bitcoin", "btc", "usdt", "trading", "forex", "profit", "dividend",
        "инвест", "επενδ",
    )),
    ("COLLATERAL", (
        "collateral", "guarantee", "release fee", "unlock", "залог", "εγγύηση",
    )),
    ("TAX", (
        "tax", "customs", "налог", "φόρο", "φορο",
    )),
)
REMITTANCE_NONE = "NONE"


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def sql_in(values: tuple[str, ...]) -> str:
    return "(" + ", ".join(_sql_str(v) for v in values) + ")"


def remittance_group_sql(expr: str) -> str:
    """SQL: remittance keyword group; empty remittance text → NONE."""
    parts = [f"WHEN {expr} IS NULL OR trim({expr}) = '' THEN {_sql_str(REMITTANCE_NONE)}"]
    for group, words in REMITTANCE_KEYWORDS:
        cond = " OR ".join(f"contains(lower({expr}), {_sql_str(w)})" for w in words)
        parts.append(f"WHEN {cond} THEN {_sql_str(group)}")
    return "CASE " + " ".join(parts) + f" ELSE {_sql_str(REMITTANCE_NONE)} END"


def income_upper_sql(expr: str) -> str:
    """SQL: upper bound of monthly income from income_band_monthly_eur."""
    whens = " ".join(f"WHEN {_sql_str(b.value)} THEN {v}" for b, v in INCOME_BAND_UPPER_EUR.items())
    return f"(CASE {expr} {whens} END)"


def income_rank_sql(expr: str) -> str:
    whens = " ".join(f"WHEN {_sql_str(b.value)} THEN {float(b.rank)}" for b in IncomeBand)
    return f"(CASE {expr} {whens} END)"


def b2f(expr: str) -> str:
    """bool → 0.0 / 1.0 / NaN (NULL → NaN)."""
    return f"(CASE WHEN ({expr}) THEN 1.0 WHEN NOT ({expr}) THEN 0.0 ELSE 'NaN'::DOUBLE END)"


def nz(expr: str) -> str:
    """NULL → NaN for numbers."""
    return f"coalesce(({expr})::DOUBLE, 'NaN'::DOUBLE)"


def div(num: str, den: str) -> str:
    """num / den; NaN if the denominator is NULL or <= 0."""
    return f"(CASE WHEN ({den}) > 0 THEN ({num})::DOUBLE / ({den}) ELSE 'NaN'::DOUBLE END)"


def days_between(later: str, earlier: str) -> str:
    """Days between two moments (float); NaN if either is missing."""
    return nz(f"(epoch({later}) - epoch({earlier})) / 86400.0")


def hours_between(later: str, earlier: str) -> str:
    return nz(f"(epoch({later}) - epoch({earlier})) / 3600.0")


def minutes_between(later: str, earlier: str) -> str:
    return nz(f"(epoch({later}) - epoch({earlier})) / 60.0")
