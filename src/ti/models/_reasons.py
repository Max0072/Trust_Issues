"""SHAP-вклады → коды причин из справочника ti.contracts."""

from __future__ import annotations

import math
from typing import Callable, Mapping

from ti.contracts import (
    CAT_MISSING,
    FEATURES_BY_SUBJECT,
    FeatureVector,
    Reason,
    ReasonCode,
    SubjectType,
    render_reason_text,
)


def _value_missing(v: object) -> bool:
    if v is None or (isinstance(v, str) and v == CAT_MISSING):
        return True
    try:
        return isinstance(v, (int, float)) and math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def _ratio_below_one(features: FeatureVector | None) -> bool:
    v = features.get("amount_x_p95") if features is not None else None
    return isinstance(v, (int, float)) and not _value_missing(v) and float(v) < 1.0


def _is(value: object) -> bool:
    """Булев признак (0.0 / 1.0 / bool) равен «да»."""
    return value is True or (isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) == 1.0)


def _gt(x: float) -> Callable[[object], bool]:
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > x


def _ge(x: float) -> Callable[[object], bool]:
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) >= x


def _lt(x: float) -> Callable[[object], bool]:
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) < x


def _in(*values: str) -> Callable[[object], bool]:
    return lambda v: isinstance(v, str) and v in values


_CRYPTO_OR_EMI = ("CRYPTO_VASP", "EMI")  # ti.features.definitions.CRYPTO_INSTITUTIONS
_ELDERLY_AGE = 65
_NEW_DEVICE_HOURS = 24  # ti.features.definitions.NEW_DEVICE_HOURS

R = ReasonCode
FACTS: dict[ReasonCode, tuple[tuple[str, Callable[[object], bool]], ...]] = {
    R.INSTANT_PAYMENT: (("payment_type", _in("SEPA_INSTANT")),),
    R.SUSPICIOUS_REFERENCE: (("remittance_keywords", _in("SAFE_ACCOUNT", "INVESTMENT", "COLLATERAL", "TAX")),
                             ("remittance_name_mismatch", _is)),
    R.NEW_PAYEE: (("payee_is_new", _is),),
    R.REPEAT_GROWING_PAYEE: (("payee_amount_growth", _gt(1.0)),),
    R.CRYPTO_OR_EMI_PAYEE: (("payee_institution_type", _in(*_CRYPTO_OR_EMI)),),
    R.FIRST_FOREIGN_TRANSFER: (("first_foreign_180d", _is),),
    R.VOP_MISMATCH_OVERRIDDEN: (("vop_result", _in("NO_MATCH", "CLOSE_MATCH")),),
    R.PAYEE_MANY_SENDERS: (("payee_boc_senders_7d", _ge(2)), ("payee_boc_senders_30d", _ge(2)),
                           ("payee_new_senders_48h", _ge(2))),
    R.VULNERABILITY: (("age", _ge(_ELDERLY_AGE)), ("protection_mode", _in("ENHANCED")),
                      ("self_declared_vulnerability", _is), ("previous_fraud_victim", _is)),
    R.SAVINGS_DRAINED: (("savings_moved_7d", _gt(0)),),
    R.NEW_LOAN: (("loan_or_overdraft_7d", _gt(0)),),
    R.SPLIT_PAYMENTS: (("count_to_new_payees_24h", _ge(2)),),
    # «новое» — только по возрасту устройства у клиента (Device.first_seen_at или прошлая операция с него).
    # Неподтверждённое устройство, с которого клиент давно платит, не новое: device_is_trusted = 0 здесь
    # не довод (до fs-1.3 был — причина выдавалась на любое неподтверждённое устройство).
    R.NEW_DEVICE_24H: (("device_age_hours", _lt(_NEW_DEVICE_HOURS)),),
    R.ON_ACTIVE_CALL: (("on_active_call", _is),),
    R.REMOTE_ACCESS: (("remote_access_active", _is), ("screen_sharing_active", _is)),
    R.LIMIT_RAISED: (("limit_raised_hours_ago", _lt(7 * 24)),),
    R.UNUSUAL_BEHAVIOUR: (("channel_unusual", _is), ("password_reset_7d", _is), ("payee_added_in_session", _is),
                          ("iban_pasted", _is), ("ip_country_differs", _is), ("vpn_or_proxy", _is),
                          ("amount_pasted", _is), ("hour_vs_usual", _lt(0.05))),
    R.SUPPLIER_IBAN_CHANGED: (("iban_new_for_known_supplier", _is),),
}
"""Причина-факт платежа: код выдаётся, только если хотя бы одно условие выполнено на известном
значении. Неизвестное значение (None / NaN / CAT_MISSING) условие не выполняет. Скоры
(BANK_FRAUD_SCORE, *_MULE_SCORE) и AMOUNT_X_P95 (см. _ratio_below_one, _too_few_payments) здесь
не проверяются."""


INFORMATIVE_MISSING: dict[str, tuple[str, Callable[[object], bool]]] = {
    "minutes_since_payee_added": ("payee_is_new", _is),
    "days_since_first_payment_to_payee": ("payee_is_new", _is),
}
"""Пропуск, который сам по себе сигнал: {признак: (признак-факт, условие)}. Если значение признака
неизвестно, а условие выполнено на известном значении признака-факта, вклад пропуска засчитывается
в код признака. Пропуск minutes_since_payee_added (записи получателя нет) и
days_since_first_payment_to_payee (не платил) объясняет NEW_PAYEE, только если получатель новый:
payee_is_new = 1 — нет ни прошлого принятого платежа ему, ни устоявшейся записи (fs-1.3). Второй
платёж на IBAN, набранный вручную (записи нет, но платили), — не новый: вклад пропуска отбрасывается.
В остальных случаях вклад неизвестного значения отбрасывается."""

MIN_PAYMENTS_FOR_USUAL_AMOUNT = 10
"""Меньше исходящих за 180 дней (n_payments_180d) — «обычной суммы» клиента нет, сравнивать
не с чем: AMOUNT_X_P95 не выдаётся."""


def _missing_is_informative(name: str, features: FeatureVector) -> bool:
    rule = INFORMATIVE_MISSING.get(name)
    if rule is None:
        return False
    fact, ok = rule
    v = features.get(fact)
    return not _value_missing(v) and ok(v)


def _too_few_payments(features: FeatureVector | None) -> bool:
    """n_payments_180d в векторе есть и неизвестен или меньше MIN_PAYMENTS_FOR_USUAL_AMOUNT.
    Ключа нет (или нет вектора) — проверять нечем, AMOUNT_X_P95 не отсекается."""
    if features is None or "n_payments_180d" not in features:
        return False
    v = features["n_payments_180d"]
    return _value_missing(v) or not _ge(MIN_PAYMENTS_FOR_USUAL_AMOUNT)(v)


def fact_holds(code: ReasonCode, features: FeatureVector | None) -> bool:
    """Выполняется ли факт за кодом причины. Без вектора или без ни одного признака факта
    в векторе — проверять нечем, причина не отсекается (вызов без значений признаков)."""
    conds = FACTS.get(code)
    if not conds or features is None:
        return True
    present = [(name, ok) for name, ok in conds if name in features]
    if not present:
        return True
    return any(not _value_missing(features[name]) and ok(features[name]) for name, ok in present)


def contributions_to_reasons(
    contributions: Mapping[str, float],
    subject: SubjectType,
    features: FeatureVector | None = None,
    *,
    top_k: int = 3,
) -> list[Reason]:
    code_by_feature = {f.name: f.reason_code for f in FEATURES_BY_SUBJECT[SubjectType(subject)]}
    order = {code: i for i, code in enumerate(ReasonCode)}
    sums: dict[ReasonCode, float] = {}
    for name, value in contributions.items():
        code = code_by_feature.get(name)
        if code is None or value is None:
            continue
        v = float(value)
        if math.isnan(v):
            continue
        if (features is not None and name in features and _value_missing(features[name])
                and not _missing_is_informative(name, features)):
            continue  # значение неизвестно: вклад пропуска — не сигнал (кроме INFORMATIVE_MISSING)
        sums[code] = sums.get(code, 0.0) + v
    if _ratio_below_one(features):
        sums.pop(ReasonCode.AMOUNT_X_P95, None)  # сумма не больше обычной — такой причины нет
    if _too_few_payments(features):
        sums.pop(ReasonCode.AMOUNT_X_P95, None)  # истории почти нет — «обычной суммы» нет
    # вклад SHAP — не факт: «получатель — криптобиржа» только если он действительно EMI/VASP и т. п.
    # вес 0.00 после округления — не объяснение (INSTANT_PAYMENT 0.0 у SEPA_INSTANT)
    positive = [(code, s) for code, s in sums.items() if round(s, 2) > 0 and fact_holds(code, features)]
    positive.sort(key=lambda t: (-t[1], order[t[0]]))
    return [
        Reason(code=code, weight=round(s, 2), text=render_reason_text(code, features))
        for code, s in positive[: max(top_k, 0)]
    ]
