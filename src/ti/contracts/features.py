"""Реестр признаков (models-and-features.md) и колонки таблиц признаков.

Типы признаков в таблице признаков и в векторе FeatureVector:

* ``number`` — float64, пропуск = NaN;
* ``bool``   — float64 со значениями 0.0 / 1.0, пропуск = NaN («неизвестно» ≠ «нет»);
* ``category`` — строка, пропуск = null. На входе CatBoost null заменяется на
  :data:`CAT_MISSING` (это делают training и models, одинаково).

Порядок признаков в списках — порядок колонок в таблице и во входе модели.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, computed_field

from ti.contracts.enums import SubjectType
from ti.contracts.reasons import ReasonCode as R

FEATURE_SET_VERSION = "fs-1.3"
"""Версия набора признаков. Меняется при любом изменении списка, смысла или типа признака.

fs-1.1: признаки поставщика supplier_* и iban_new_for_known_supplier (модели 1 и 2); из признаков
модели 3 убран analyst_dismissed_days (считался из меток NOT_MULE — класса 0 её цели).

fs-1.2: из признаков модели 3 убран reported_fraud_count — утечка разметки: метка MULE выводится
из тех же жалоб FRAUD на счёт, а в жизни жалобы приходят после вывода денег. Счётчик остался
служебной колонкой таблицы счетов (:data:`ACCOUNT_SIGNAL_COLUMNS`), в модель не идёт.

fs-1.3: знакомство с получателем — из истории платежей, а не из записи payees. Новые признаки
payee_prior_payments_180d и days_since_first_payment_to_payee (только принятые платежи, известные на
момент: отменённые и отклонённые не считаются). payee_is_new = нет ни прошлого принятого платежа
этому IBAN, ни устоявшейся записи получателя (старше PAYEE_RECORD_ESTABLISHED_DAYS). device_age_hours —
от самого раннего из Device.first_seen_at и прошлых операций клиента с этого устройства."""

CAT_MISSING = "__NA__"
"""Значение категориального признака для CatBoost, когда признак неизвестен."""


class FeatureKind(StrEnum):
    NUMBER = "number"
    BOOL = "bool"
    CATEGORY = "category"


class FeatureSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: FeatureKind
    group: str
    reason_code: R | None
    """Код причины, к которому сводится вклад SHAP; None — контекст, клиенту не показывается."""
    description: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def categorical(self) -> bool:
        return self.kind == FeatureKind.CATEGORY


def _f(name: str, kind: str, group: str, code: R | None, description: str) -> FeatureSpec:
    return FeatureSpec(name=name, kind=FeatureKind(kind), group=group, reason_code=code, description=description)


N, BO, C = "number", "bool", "category"

# ---------------------------------------------------------------------------
# Модели 1 и 2: признаки платежа
# ---------------------------------------------------------------------------
PAYMENT_FEATURES: tuple[FeatureSpec, ...] = (
    # Платёж
    _f("amount_eur_log", N, "payment", R.AMOUNT_X_P95, "log1p(сумма в EUR)"),
    _f("amount_x_p95", N, "payment", R.AMOUNT_X_P95, "Сумма / p95 исходящих за 180 дней, без смешивания с сегментом"),
    _f("amount_vs_max", N, "payment", R.AMOUNT_X_P95, "Сумма / исторический максимум исходящих"),
    _f("amount_share_of_balance", N, "payment", R.AMOUNT_X_P95, "Сумма / остаток счёта списания на момент платежа"),
    _f("amount_vs_income", N, "payment", R.AMOUNT_X_P95, "Сумма / верхняя граница месячного дохода (INCOME_BAND_UPPER_EUR)"),
    _f("is_round_amount", BO, "payment", None, "Сумма кратна 100 EUR"),
    _f("payment_type", C, "payment", R.INSTANT_PAYMENT, "SEPA_INSTANT / SEPA_CT / SWIFT / INTERNAL"),
    _f("currency_differs", BO, "payment", None, "Валюта платежа не валюта счёта"),
    _f("remittance_keywords", C, "payment", R.SUSPICIOUS_REFERENCE,
       "Группа ключевых слов назначения: INVESTMENT / SAFE_ACCOUNT / COLLATERAL / TAX / NONE"),
    _f("remittance_empty", BO, "payment", R.SUSPICIOUS_REFERENCE, "Назначение пустое"),
    _f("remittance_name_mismatch", BO, "payment", R.SUSPICIOUS_REFERENCE, "Назначение не сходится с получателем"),
    _f("channel", C, "payment", None, "MOBILE / WEB / BRANCH"),
    _f("channel_unusual", BO, "payment", R.UNUSUAL_BEHAVIOUR, "Канал не совпадает с primary_channel клиента"),
    _f("hour_vs_usual", N, "payment", R.UNUSUAL_BEHAVIOUR, "Доля исходящих клиента за 180 дней в этот час суток"),
    _f("minutes_since_login", N, "payment", R.UNUSUAL_BEHAVIOUR, "Минут от входа в сессию до платежа"),
    # Получатель
    _f("payee_is_new", BO, "payee", R.NEW_PAYEE,
       "Нет ни прошлого принятого платежа клиента этому IBAN, ни записи получателя старше 7 дней"),
    _f("minutes_since_payee_added", N, "payee", R.NEW_PAYEE, "Минут с Payee.created_at; NaN — записи нет"),
    _f("payee_prior_payments_60d", N, "payee", R.REPEAT_GROWING_PAYEE, "Платежей клиента этому IBAN за 60 дней"),
    _f("payee_prior_payments_180d", N, "payee", R.NEW_PAYEE,
       "Принятых платежей клиента этому IBAN за 180 дней до момента (без отменённых и отклонённых)"),
    _f("days_since_first_payment_to_payee", N, "payee", R.NEW_PAYEE,
       "Дней с первого принятого платежа клиента этому IBAN; NaN, если не платил"),
    _f("payee_amount_growth", N, "payee", R.REPEAT_GROWING_PAYEE, "Сумма / медиана прошлых платежей этому IBAN за 180 дней; пусто, если их меньше 3"),
    _f("payee_institution_type", C, "payee", R.CRYPTO_OR_EMI_PAYEE, "BANK / NEOBANK / EMI / CRYPTO_VASP / UNKNOWN: запись получателя у клиента, иначе любая запись этого IBAN, "
       "иначе тип банка получателя (bank_code), если все его известные записи — CRYPTO_VASP или все — EMI"),
    _f("payee_bank_code", C, "payee", R.CRYPTO_OR_EMI_PAYEE, "Код банка из IBAN (iban_bank_code)"),
    _f("payee_country", C, "payee", R.FIRST_FOREIGN_TRANSFER, "Страна IBAN получателя"),
    _f("payee_country_differs", BO, "payee", R.FIRST_FOREIGN_TRANSFER, "Страна получателя не страна проживания"),
    _f("first_foreign_180d", BO, "payee", R.FIRST_FOREIGN_TRANSFER, "Первый зарубежный перевод за 180 дней"),
    _f("vop_result", C, "payee", R.VOP_MISMATCH_OVERRIDDEN, "MATCH / CLOSE_MATCH / NO_MATCH / NOT_AVAILABLE"),
    _f("vop_overridden", BO, "payee", R.VOP_MISMATCH_OVERRIDDEN, "Клиент подтвердил перевод несмотря на несовпадение"),
    _f("payee_name_type", C, "payee", None, "PERSON / COMPANY / UNKNOWN"),
    _f("payee_boc_senders_7d", N, "payee", R.PAYEE_MANY_SENDERS, "Разных клиентов BoC платили этому IBAN за 7 дней"),
    _f("payee_boc_senders_30d", N, "payee", R.PAYEE_MANY_SENDERS, "То же за 30 дней"),
    _f("payee_new_senders_48h", N, "payee", R.PAYEE_MANY_SENDERS, "Отправителей за 48 ч, впервые заплативших за 30 дней"),
    _f("payee_mule_score", N, "payee", R.PAYEE_MULE_SCORE, "mule_score счёта получателя (модель 3), максимум за 24 ч"),
    # Поставщик (ключ: TIN / VAT / рег. номер, иначе нормализованное имя получателя; NaN — ключа нет).
    # Учитываются только исполненные платежи клиента (проводка или outcome = EXECUTED), видимые на момент.
    _f("supplier_known", BO, "supplier", None, "Клиент уже платил этому поставщику (исполненные платежи)"),
    _f("supplier_prior_payments_count", N, "supplier", None, "Исполненных платежей клиента этому поставщику"),
    _f("supplier_days_since_first_payment", N, "supplier", None,
       "Дней с первого исполненного платежа поставщику; NaN, если не платил"),
    _f("supplier_distinct_ibans_count", N, "supplier", R.SUPPLIER_IBAN_CHANGED,
       "Разных IBAN в исполненных платежах поставщику"),
    _f("iban_new_for_known_supplier", BO, "supplier", R.SUPPLIER_IBAN_CHANGED,
       "Поставщик известен, а на этот IBAN ему ещё не платили"),
    _f("supplier_iban_changed_days_ago", N, "supplier", R.SUPPLIER_IBAN_CHANGED,
       "Дней с первого платежа на самый новый из прошлых IBAN поставщика; NaN, если IBAN был один"),
    # Клиент
    _f("age", N, "customer", R.VULNERABILITY, "Возраст в годах"),
    _f("protection_mode", C, "customer", R.VULNERABILITY, "STANDARD / ENHANCED"),
    _f("self_declared_vulnerability", BO, "customer", R.VULNERABILITY, "Клиент сам попросил доп. защиту"),
    _f("previous_fraud_victim", BO, "customer", R.VULNERABILITY, "Был жертвой мошенничества"),
    _f("digital_days", N, "customer", R.VULNERABILITY, "Дней с digital_since; NaN, если не входил"),
    _f("customer_type", C, "customer", None, "RETAIL / SME / CORPORATE"),
    _f("employment_status", C, "customer", None, "EMPLOYED / SELF_EMPLOYED / RETIRED / STUDENT / UNEMPLOYED"),
    _f("income_band", N, "customer", None, "IncomeBand.rank: 0..3"),
    _f("kyc_risk_rating", C, "customer", None, "LOW / MEDIUM / HIGH"),
    _f("customer_tenure_days", N, "customer", None, "Дней с customer_since"),
    _f("account_age_days", N, "customer", None, "Дней с opened_at счёта списания"),
    _f("has_trusted_contact", BO, "customer", None, "Назначено доверенное лицо"),
    # История (окно 180 дней, только переводы, без CARD)
    _f("history_days", N, "history", None, "Дней истории клиента"),
    _f("n_payees_180d", N, "history", R.NEW_PAYEE, "Уникальных получателей за 180 дней"),
    _f("n_payments_180d", N, "history", R.NEW_PAYEE, "Исходящих переводов за 180 дней"),
    _f("p95_amount", N, "history", R.AMOUNT_X_P95, "p95 исходящих за 180 дней, EUR"),
    _f("out_count_30d", N, "history", R.NEW_PAYEE, "Исходящих за 30 дней"),
    _f("new_payees_30d", N, "history", R.NEW_PAYEE, "Новых получателей за 30 дней"),
    _f("max_balance_share_hist", N, "history", R.AMOUNT_X_P95, "Максимальная доля баланса в одном платеже за 180 дней"),
    _f("supplier_share", N, "history", None, "Доля исходящих категории SUPPLIER"),
    # Движение денег
    _f("savings_moved_7d", N, "money_movement", R.SAVINGS_DRAINED, "EUR со SAVINGS/DEPOSIT на текущий счёт за 7 дней"),
    _f("loan_or_overdraft_7d", N, "money_movement", R.NEW_LOAN, "EUR LOAN_DISBURSEMENT / овердрафта за 7 дней"),
    _f("amount_to_new_payees_24h", N, "money_movement", R.SPLIT_PAYMENTS, "EUR новым получателям за 24 ч, включая текущий"),
    _f("count_to_new_payees_24h", N, "money_movement", R.SPLIT_PAYMENTS, "Разных новых получателей (IBAN) за 24 ч, включая текущего"),
    # Сессия и устройство
    _f("device_age_hours", N, "session", R.NEW_DEVICE_24H,
       "Часов с первого появления устройства у клиента: Device.first_seen_at или прошлая операция с него"),
    _f("device_platform", C, "session", R.NEW_DEVICE_24H, "IOS / ANDROID / WEB"),
    _f("device_is_trusted", BO, "session", R.NEW_DEVICE_24H, "Устройство привязано и подтверждено"),
    _f("on_active_call", BO, "session", R.ON_ACTIVE_CALL, "Активный звонок; NaN = неизвестно"),
    _f("call_detection_available", BO, "session", None, "Платформа умеет видеть звонок (ANDROID)"),
    _f("remote_access_active", BO, "session", R.REMOTE_ACCESS, "Удалённый доступ сейчас; NaN = неизвестно"),
    _f("screen_sharing_active", BO, "session", R.REMOTE_ACCESS, "Демонстрация экрана; NaN = неизвестно"),
    _f("limit_raised_hours_ago", N, "session", R.LIMIT_RAISED, "Часов с limit_changed_at; NaN, если не менялся"),
    _f("password_reset_7d", BO, "session", R.UNUSUAL_BEHAVIOUR, "Сброс пароля за 7 дней"),
    _f("payee_added_in_session", BO, "session", R.UNUSUAL_BEHAVIOUR, "Получатель добавлен в этой сессии"),
    _f("iban_pasted", BO, "session", R.UNUSUAL_BEHAVIOUR, "IBAN вставлен, а не набран"),
    _f("ip_country_differs", BO, "session", R.UNUSUAL_BEHAVIOUR, "Страна IP не страна проживания"),
    _f("vpn_or_proxy", BO, "session", R.UNUSUAL_BEHAVIOUR, "Сессия через VPN или прокси"),
    _f("session_duration_s", N, "session", R.UNUSUAL_BEHAVIOUR, "Длительность сессии, с (после MVP: обычно NaN)"),
    _f("amount_pasted", BO, "session", R.UNUSUAL_BEHAVIOUR, "Сумма вставлена (после MVP: обычно NaN)"),
    # Внешние скоры
    _f("bank_fraud_score", N, "external", R.BANK_FRAUD_SCORE, "Скор фрод-системы банка 0–1"),
    _f("sender_mule_score", N, "external", R.SENDER_MULE_SCORE, "mule_score счёта отправителя (модель 3)"),
)

# ---------------------------------------------------------------------------
# Модель 3: признаки счёта BoC
# ---------------------------------------------------------------------------
ACCOUNT_FEATURES: tuple[FeatureSpec, ...] = (
    _f("new_senders_48h", N, "flow", R.MANY_NEW_SENDERS_48H, "Отправители за 48 ч, впервые заплатившие за 30 дней"),
    _f("passthrough_ratio_24h", N, "flow", R.PASSTHROUGH_FLOW,
       "Выведено новым получателям (кроме отменённых клиентом) / получено за 24 ч, ≤ 1; NaN, если получено < max(1000, 50% баланса)"),
    _f("dwell_minutes", N, "flow", R.PASSTHROUGH_FLOW, "Медиана минут между притоком и выводом за 24 ч"),
    _f("inflow_24h", N, "flow", R.PASSTHROUGH_FLOW, "Приток за 24 ч, EUR"),
    _f("inflow_vs_balance", N, "flow", R.PASSTHROUGH_FLOW, "Приток за 24 ч / остаток до притока"),
    _f("outflow_new_payees_count", N, "flow", R.PASSTHROUGH_FLOW, "Новых получателей вывода за 24 ч"),
    _f("outflow_crypto_share", N, "flow", R.PASSTHROUGH_FLOW, "Доля вывода за 24 ч на CRYPTO_VASP и EMI"),
    _f("cash_withdrawal_share", N, "flow", R.PASSTHROUGH_FLOW, "Доля вывода за 24 ч наличными (CASH_WITHDRAWAL)"),
    _f("inflow_round_share", N, "flow", R.VICTIM_INFLOWS, "Доля круглых сумм среди входящих за 7 дней"),
    _f("inflow_remittance_keywords", N, "flow", R.VICTIM_INFLOWS, "Доля входящих за 7 дней с ключевыми словами схем в назначении"),
    _f("account_age_days", N, "profile", R.NEW_ACCOUNT, "Дней с opened_at"),
    _f("dormant_then_active", N, "profile", R.NEW_ACCOUNT, "Дней без операций перед текущей активностью"),
    _f("turnover_30d_vs_income", N, "profile", R.TURNOVER_KYC_MISMATCH, "Приток за 30 дней / верхняя граница дохода"),
    _f("shared_device_clients", N, "links", R.SHARED_DEVICE, "Других клиентов на тех же устройствах или IP"),
    _f("hops_to_known_mule", N, "links", R.MULE_NETWORK, "Расстояние до известного дропа; NaN, если не считается"),
    _f("contact_change_days", N, "profile", R.ACCOUNT_TAKEOVER, "Дней со смены телефона/e-mail/устройства; в v1 NaN (нет AccountEvent)"),
    _f("age", N, "context", None, "Возраст владельца"),
    _f("employment_status", C, "context", None, "Занятость владельца"),
    _f("income_band", N, "context", None, "IncomeBand.rank: 0..3"),
    _f("customer_type", C, "context", None, "RETAIL / SME / CORPORATE"),
)

FEATURES_BY_SUBJECT: dict[SubjectType, tuple[FeatureSpec, ...]] = {
    SubjectType.PAYMENT: PAYMENT_FEATURES,
    SubjectType.ACCOUNT: ACCOUNT_FEATURES,
}


def feature_names(subject: SubjectType) -> list[str]:
    return [f.name for f in FEATURES_BY_SUBJECT[subject]]


def categorical_feature_names(subject: SubjectType) -> list[str]:
    return [f.name for f in FEATURES_BY_SUBJECT[subject] if f.categorical]


def feature_spec(subject: SubjectType, name: str) -> FeatureSpec:
    for f in FEATURES_BY_SUBJECT[subject]:
        if f.name == name:
            return f
    raise KeyError(f"{subject}: нет признака {name}")


# ---------------------------------------------------------------------------
# Служебные колонки таблиц признаков (не признаки: в модель не идут)
# ---------------------------------------------------------------------------

AS_OF_COLUMN = "as_of"
"""Момент, на который посчитаны признаки (UTC). Для платежа = requested_at."""

PAYMENT_KEY_COLUMNS: tuple[str, ...] = (
    "payment_id",
    "customer_id",
    "debtor_account_id",
    "payee_account_id",  # account_id получателя, если это счёт BoC, иначе null
    "payee_iban_hash",
    AS_OF_COLUMN,
)
ACCOUNT_KEY_COLUMNS: tuple[str, ...] = ("account_id", "customer_id", AS_OF_COLUMN)

FACT_PREFIX = "fact_"
"""Колонки fact_<поле PaymentFacts> — факты платежа для слоя решений (подбор порогов, симуляция)."""

PAYMENT_LABEL_COLUMNS: tuple[str, ...] = (
    "label",  # PaymentLabel | null — действующая метка на labels_cutoff
    "scam_type",  # ScamType | null
    "label_known_at",  # datetime | null
)
ACCOUNT_LABEL_COLUMNS: tuple[str, ...] = (
    "label",  # AccountLabel | null (MULE / NOT_MULE, прямая или выведенная)
    "label_derived",  # bool: метка выведена из меток платежей (FRAUD на счёт / FRAUD_OTHER со счёта)
    "label_event_time",  # datetime | null — начало активности дропа
    "label_known_at",  # datetime | null
)

PAYMENT_WEIGHT_COLUMNS: tuple[str, ...] = (
    "holdout",  # bool | null — payments.holdout (export-serving): let through regardless of the score
    "holdout_share",  # float | null — holdout_share that applied to that decision
)
"""Service columns of the payment table (in extra_columns) when the dataset carries payments.holdout: not
features; training turns them into sample weights (TrainingParams.holdout_weight_cap)."""

ACCOUNT_SIGNAL_COLUMNS: tuple[str, ...] = (
    "reported_fraud_count",  # float: кейсов FRAUD на платежи на этот счёт, известных на as_of (known_at <= as_of)
)
"""Служебные колонки таблицы счетов (в extra_columns): считаются тем же SQL, что и признаки, в модель
не идут. reported_fraud_count — сигнал «новой жалобы» для снятия подавления алерта (mule.build_alerts);
как признак это утечка: из тех же жалоб выводится метка MULE."""

MULE_SCORE_COLUMN = "mule_score"
"""Колонка оценённой таблицы счетов (выход mule.score_accounts и training.mule_oof_scores)."""

KEY_COLUMNS_BY_SUBJECT: dict[SubjectType, tuple[str, ...]] = {
    SubjectType.PAYMENT: PAYMENT_KEY_COLUMNS,
    SubjectType.ACCOUNT: ACCOUNT_KEY_COLUMNS,
}
LABEL_COLUMNS_BY_SUBJECT: dict[SubjectType, tuple[str, ...]] = {
    SubjectType.PAYMENT: PAYMENT_LABEL_COLUMNS,
    SubjectType.ACCOUNT: ACCOUNT_LABEL_COLUMNS,
}

# Признаки модели 1, которые приходят из модели 3 (подставляются features.attach_mule_scores).
MULE_DERIVED_PAYMENT_FEATURES: tuple[str, ...] = ("payee_mule_score", "sender_mule_score")
