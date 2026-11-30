"""Справочник кодов причин: код → шаблон текста на русском.

Связь «признак → код причины» задана в реестре признаков (``FeatureSpec.reason_code``,
модуль ti.contracts.features). Модуль models складывает вклады TreeSHAP по коду и
берёт три самых больших положительных; текст строит :func:`render_reason_text`.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Mapping

from pydantic import BaseModel, ConfigDict


class ReasonCode(StrEnum):
    # --- платёж (модели 1 и 2) ---
    AMOUNT_X_P95 = "AMOUNT_X_P95"
    INSTANT_PAYMENT = "INSTANT_PAYMENT"
    SUSPICIOUS_REFERENCE = "SUSPICIOUS_REFERENCE"
    UNUSUAL_BEHAVIOUR = "UNUSUAL_BEHAVIOUR"
    NEW_PAYEE = "NEW_PAYEE"
    REPEAT_GROWING_PAYEE = "REPEAT_GROWING_PAYEE"
    CRYPTO_OR_EMI_PAYEE = "CRYPTO_OR_EMI_PAYEE"
    FIRST_FOREIGN_TRANSFER = "FIRST_FOREIGN_TRANSFER"
    VOP_MISMATCH_OVERRIDDEN = "VOP_MISMATCH_OVERRIDDEN"
    PAYEE_MANY_SENDERS = "PAYEE_MANY_SENDERS"
    PAYEE_MULE_SCORE = "PAYEE_MULE_SCORE"
    VULNERABILITY = "VULNERABILITY"
    SAVINGS_DRAINED = "SAVINGS_DRAINED"
    NEW_LOAN = "NEW_LOAN"
    SPLIT_PAYMENTS = "SPLIT_PAYMENTS"
    NEW_DEVICE_24H = "NEW_DEVICE_24H"
    ON_ACTIVE_CALL = "ON_ACTIVE_CALL"
    REMOTE_ACCESS = "REMOTE_ACCESS"
    LIMIT_RAISED = "LIMIT_RAISED"
    BANK_FRAUD_SCORE = "BANK_FRAUD_SCORE"
    SENDER_MULE_SCORE = "SENDER_MULE_SCORE"
    SUPPLIER_IBAN_CHANGED = "SUPPLIER_IBAN_CHANGED"
    # --- счёт (модель 3) ---
    MANY_NEW_SENDERS_48H = "MANY_NEW_SENDERS_48H"
    PASSTHROUGH_FLOW = "PASSTHROUGH_FLOW"
    VICTIM_INFLOWS = "VICTIM_INFLOWS"
    NEW_ACCOUNT = "NEW_ACCOUNT"
    REPORTED_FRAUD = "REPORTED_FRAUD"
    TURNOVER_KYC_MISMATCH = "TURNOVER_KYC_MISMATCH"
    SHARED_DEVICE = "SHARED_DEVICE"
    MULE_NETWORK = "MULE_NETWORK"
    ACCOUNT_TAKEOVER = "ACCOUNT_TAKEOVER"
    # --- правила слоя решений (не из модели; weight = 1.0) ---
    PAYEE_ON_WATCHLIST = "PAYEE_ON_WATCHLIST"
    CUSTOMER_ANSWER = "CUSTOMER_ANSWER"
    UNUSUAL_COMBINATION = "UNUSUAL_COMBINATION"
    """Общая причина: решение выше ALLOW, но ни одно условие конкретной причины не выполнено (риск
    сложился из многих малых вкладов). Только тогда; weight = 0.0 — ни один признак не выделяется."""


class ReasonTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ReasonCode
    text_ru: str
    """Шаблон с подстановкой ``{value}`` (значение признака ``value_feature``)."""
    value_feature: str | None = None
    fallback_ru: str
    """Текст, если значения нет (NaN/None) или шаблон без подстановки."""


def _t(code: ReasonCode, fallback: str, text: str | None = None, value_feature: str | None = None) -> ReasonTemplate:
    return ReasonTemplate(code=code, text_ru=text or fallback, value_feature=value_feature, fallback_ru=fallback)


R = ReasonCode
REASON_CATALOG: dict[ReasonCode, ReasonTemplate] = {
    t.code: t
    for t in (
        _t(R.AMOUNT_X_P95, "Сумма намного больше обычной для клиента",
           "Сумма в {value:.0f} раз больше обычной", "amount_x_p95"),
        _t(R.INSTANT_PAYMENT, "Мгновенный перевод: деньги уйдут за секунды"),
        _t(R.SUSPICIOUS_REFERENCE, "Назначение платежа типично для мошеннических схем"),
        _t(R.UNUSUAL_BEHAVIOUR, "Необычное для клиента поведение при переводе"),
        _t(R.NEW_PAYEE, "Новый получатель"),
        _t(R.REPEAT_GROWING_PAYEE, "Растущие переводы одному получателю"),
        _t(R.CRYPTO_OR_EMI_PAYEE, "Получатель — криптобиржа или платёжное учреждение"),
        _t(R.FIRST_FOREIGN_TRANSFER, "Первый перевод за рубеж"),
        _t(R.VOP_MISMATCH_OVERRIDDEN, "Имя получателя не совпало с владельцем счёта"),
        _t(R.PAYEE_MANY_SENDERS, "Этому получателю недавно платили многие разные клиенты",
           "Этому получателю за 7 дней платили {value:.0f} разных клиентов банка", "payee_boc_senders_7d"),
        _t(R.PAYEE_MULE_SCORE, "Счёт получателя похож на счёт-дроп"),
        _t(R.VULNERABILITY, "Клиент в группе повышенного риска мошенничества"),
        _t(R.SAVINGS_DRAINED, "Недавно переведены сбережения",
           "За 7 дней со сбережений переведено {value:,.0f} EUR", "savings_moved_7d"),
        _t(R.NEW_LOAN, "Недавно получен кредит или овердрафт"),
        _t(R.SPLIT_PAYMENTS, "Переводы нескольким новым получателям за сутки",
           "Новых получателей за сутки: {value:.0f}", "count_to_new_payees_24h"),
        _t(R.NEW_DEVICE_24H, "Перевод с нового устройства"),
        _t(R.ON_ACTIVE_CALL, "Перевод во время телефонного звонка"),
        _t(R.REMOTE_ACCESS, "Активен удалённый доступ или демонстрация экрана"),
        _t(R.LIMIT_RAISED, "Лимит переводов недавно поднят"),
        _t(R.BANK_FRAUD_SCORE, "Высокая оценка фрод-системы банка"),
        _t(R.SENDER_MULE_SCORE, "Счёт отправителя похож на счёт-дроп"),
        _t(R.SUPPLIER_IBAN_CHANGED, "Привычный поставщик, но новый счёт получателя: реквизиты могли подменить"),
        _t(R.MANY_NEW_SENDERS_48H, "Много новых отправителей за 48 часов",
           "{value:.0f} новых отправителей за 48 часов", "new_senders_48h"),
        _t(R.PASSTHROUGH_FLOW, "Деньги быстро уходят со счёта дальше",
           "{value:.0%} входящих ушло дальше за 24 часа", "passthrough_ratio_24h"),
        _t(R.VICTIM_INFLOWS, "Входящие похожи на переводы жертв"),
        _t(R.NEW_ACCOUNT, "Новый или долго не активный счёт",
           "Счёт открыт {value:.0f} дн. назад", "account_age_days"),
        _t(R.REPORTED_FRAUD, "На счёт уже поступали жалобы о мошенничестве"),
        _t(R.TURNOVER_KYC_MISMATCH, "Оборот не соответствует доходу по KYC"),
        _t(R.SHARED_DEVICE, "Устройство используется несколькими клиентами"),
        _t(R.MULE_NETWORK, "Счёт связан с известными дропами"),
        _t(R.ACCOUNT_TAKEOVER, "Недавно сменились контакты или устройство"),
        _t(R.PAYEE_ON_WATCHLIST, "Получатель в списке подтверждённых дропов"),
        _t(R.CUSTOMER_ANSWER, "Тревожный ответ клиента на вопросы"),
        _t(R.UNUSUAL_COMBINATION, "Сочетание деталей этого платежа необычно для клиента"),
    )
}


def _is_missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


_AMOUNT_AT_P95 = "Сумма на уровне самых крупных обычных платежей клиента"
_AMOUNT_WITHIN_USUAL = "Сумма в пределах обычных для клиента"


def _times_text(value: float) -> str | None:
    """«в 1,5 раза», «в 4 раза», «в 171 раз»; меньше 1,05 — None (не «в 1 раз»)."""
    if value < 1.05:
        return None
    if value < 10:
        r = round(value, 1)
        if r != int(r):
            return f"в {r:.1f}".replace(".", ",") + " раза"
        n = int(r)
    else:
        n = int(round(value))
    word = "раза" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "раз"
    return f"в {n} {word}"


def render_reason_text(code: ReasonCode | str, features: Mapping[str, object] | None = None) -> str:
    """Текст причины для клиента и аналитика. Без значения признака — запасной текст.

    AMOUNT_X_P95: кратность до 10 — с одним знаком («в 1,5 раза»), дальше — целым; от 1 до 1,05 —
    «на уровне самых крупных обычных»; меньше 1 — «в пределах обычных» (причину в этом случае
    не выдают, см. ti.models.contributions_to_reasons)."""
    tpl = REASON_CATALOG[ReasonCode(code)]
    if tpl.value_feature is None or features is None:
        return tpl.fallback_ru
    value = features.get(tpl.value_feature)
    if _is_missing(value):
        return tpl.fallback_ru
    if tpl.code == ReasonCode.AMOUNT_X_P95:
        try:
            times = _times_text(float(value))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return tpl.fallback_ru
        if times:
            return f"Сумма {times} больше обычной"
        return _AMOUNT_AT_P95 if float(value) >= 1.0 else _AMOUNT_WITHIN_USUAL  # type: ignore[arg-type]
    if tpl.code == ReasonCode.PAYEE_MANY_SENDERS and isinstance(value, (int, float)) and float(value) < 2:
        return tpl.fallback_ru  # «многие» — за 30 дней или 48 ч; не «за 7 дней платили 0 клиентов»
    try:
        return tpl.text_ru.format(value=float(value)).replace(",", " ")  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return tpl.fallback_ru
