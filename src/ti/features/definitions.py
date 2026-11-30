"""Общий слой определений признаков: окна, словари, SQL-фрагменты.

Офлайн-таблица (DuckDB по всей версии датасета) и онлайн-снимок (тот же SQL по срезу
данных одного клиента/получателя) используют одни и те же определения отсюда и из
:mod:`ti.features.sql`. Поэтому признак не может считаться в двух режимах по-разному.

Время. Окно «за N» — по ``event_time`` в (t − N, t); строка видна, только если
``known_at <= t``. История платежа строго до момента ``t`` (текущий платёж в неё не входит).
"""

from __future__ import annotations

from ti.contracts import INCOME_BAND_UPPER_EUR, IncomeBand

# --- Окна (дни / часы) -------------------------------------------------------
HISTORY_DAYS = 180
PAYEE_REPEAT_DAYS = 60
RECENT_DAYS = 30
SENDERS_SHORT_DAYS = 7
NEW_SENDERS_HOURS = 48
SPLIT_HOURS = 24
MONEY_MOVEMENT_DAYS = 7
MULE_SCORE_WINDOW_HOURS = 24
# payee_amount_growth есть, только если прошлых платежей этому получателю за HISTORY_DAYS не меньше.
PAYEE_GROWTH_MIN_PAYMENTS = 3
# Запись получателя (payees.created_at) старше этого срока — «устоявшаяся»: получатель не новый, даже
# если клиент ему ещё не платил. Запись, добавленная за минуты–дни до платежа (так добавляют
# получателя по указке мошенника), новизну не снимает.
PAYEE_RECORD_ESTABLISHED_DAYS = 7
# Устройство моложе этого срока — «новое» (причина NEW_DEVICE_24H).
NEW_DEVICE_HOURS = 24

# Исходы поручения, при которых деньги не ушли: в историю клиента и получателя не входят.
EXCLUDED_OUTCOMES: tuple[str, ...] = ("CANCELLED_BY_CUSTOMER", "REJECTED")
# Категории проводок, которые не являются переводом получателю.
NON_TRANSFER_CATEGORIES: tuple[str, ...] = ("OWN_TRANSFER", "CASH_WITHDRAWAL")
SAVINGS_ACCOUNT_TYPES: tuple[str, ...] = ("SAVINGS", "DEPOSIT")
CRYPTO_INSTITUTIONS: tuple[str, ...] = ("CRYPTO_VASP", "EMI")
# Также: тип по банку получателя (запасной шаг payee_institution_type) выводится, только если все
# известные на t записи payees этого банка (bank_code) одного типа из CRYPTO_INSTITUTIONS.
CALL_DETECTION_PLATFORMS: tuple[str, ...] = ("ANDROID",)

# Группы ключевых слов назначения (порядок = приоритет). Значение признака remittance_keywords.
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
    """SQL: группа ключевых слов назначения; пустое назначение → NONE."""
    parts = [f"WHEN {expr} IS NULL OR trim({expr}) = '' THEN {_sql_str(REMITTANCE_NONE)}"]
    for group, words in REMITTANCE_KEYWORDS:
        cond = " OR ".join(f"contains(lower({expr}), {_sql_str(w)})" for w in words)
        parts.append(f"WHEN {cond} THEN {_sql_str(group)}")
    return "CASE " + " ".join(parts) + f" ELSE {_sql_str(REMITTANCE_NONE)} END"


def income_upper_sql(expr: str) -> str:
    """SQL: верхняя граница месячного дохода по income_band_monthly_eur."""
    whens = " ".join(f"WHEN {_sql_str(b.value)} THEN {v}" for b, v in INCOME_BAND_UPPER_EUR.items())
    return f"(CASE {expr} {whens} END)"


def income_rank_sql(expr: str) -> str:
    whens = " ".join(f"WHEN {_sql_str(b.value)} THEN {float(b.rank)}" for b in IncomeBand)
    return f"(CASE {expr} {whens} END)"


def b2f(expr: str) -> str:
    """bool → 0.0 / 1.0 / NaN (NULL → NaN)."""
    return f"(CASE WHEN ({expr}) THEN 1.0 WHEN NOT ({expr}) THEN 0.0 ELSE 'NaN'::DOUBLE END)"


def nz(expr: str) -> str:
    """NULL → NaN для чисел."""
    return f"coalesce(({expr})::DOUBLE, 'NaN'::DOUBLE)"


def div(num: str, den: str) -> str:
    """num / den; NaN, если знаменатель NULL или <= 0."""
    return f"(CASE WHEN ({den}) > 0 THEN ({num})::DOUBLE / ({den}) ELSE 'NaN'::DOUBLE END)"


def days_between(later: str, earlier: str) -> str:
    """Дней между двумя моментами (float); NaN, если одного нет."""
    return nz(f"(epoch({later}) - epoch({earlier})) / 86400.0")


def hours_between(later: str, earlier: str) -> str:
    return nz(f"(epoch({later}) - epoch({earlier})) / 3600.0")


def minutes_between(later: str, earlier: str) -> str:
    return nz(f"(epoch({later}) - epoch({earlier})) / 60.0")
