"""Вход и выход /v1/serving/decisions (data-spec.md: PaymentRequest, Session, Decision) и связанные типы.

Здесь же типы, которыми обмениваются модули на пути решения:
FeatureVector, PaymentFacts, OnlineSnapshot, Reason, Prediction, ModelVersions.
"""

from __future__ import annotations

from typing import Annotated

from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from ti.contracts.enums import (
    Channel,
    CustomerType,
    DecisionMode,
    FlowId,
    InstitutionType,
    ModelName,
    OverrideCode,
    PaymentAction,
    PaymentType,
    ProtectionMode,
    ScamTypeGuess,
    VopResult,
)
from ti.contracts.reasons import ReasonCode

FeatureValue = float | str | None
FeatureVector = dict[str, FeatureValue]
"""Вектор признаков: имя → значение. number/bool — float (NaN = пропуск), category — str | None."""

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# PaymentRequest
# ---------------------------------------------------------------------------


class SessionInfo(BaseModel):
    """PaymentRequest.session (data-spec.md, Session + поля для ML-моделей). null = неизвестно."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    login_at: AwareDatetime
    payee_added_in_session: bool
    iban_pasted: bool | None = None
    limit_changed_in_session: bool | None = None
    password_reset_last_7d: bool | None = None
    on_active_call: bool | None = None
    remote_access_active: bool | None = None
    screen_sharing_active: bool | None = None
    ip_country: str | None = None
    vpn_or_proxy: bool | None = None
    session_duration_s: int | None = None
    amount_pasted: bool | None = None


class PaymentRequest(BaseModel):
    """Тело POST /v1/serving/decisions. Лишние поля игнорируются (банк может слать больше)."""

    model_config = ConfigDict(extra="ignore")

    payment_id: str
    customer_id: str
    debtor_account_id: str
    amount: Annotated[float, Field(gt=0)]
    currency: Annotated[str, Field(min_length=3, max_length=3)]
    creditor_iban: str
    creditor_name: str
    creditor_bic: str | None = None
    remittance_info: str | None = None
    payment_type: PaymentType
    vop_result: VopResult = Field(default=VopResult.NOT_AVAILABLE, description=(
        "Итог проверки получателя (Verification of Payee). Не проводилась (INTERNAL, SWIFT, нет сервиса) — "
        "NOT_AVAILABLE, это и значение по умолчанию."))
    vop_overridden: bool = Field(default=False, description=(
        "Клиент продолжил платёж вопреки предупреждению VoP. По умолчанию false (предупреждения не было)."))
    channel: Channel
    device_id: str | None = Field(default=None, description=(
        "Устройство клиента (хеш fingerprint). Нет (B2B, отделение) — признаки устройства пропущены, "
        "как в payments.device_id загрузки."))
    session: SessionInfo
    requested_at: AwareDatetime
    mode: DecisionMode | None = None
    bank_fraud_score: Probability | None = None
    supplier_tin: str | None = None
    """Реквизиты поставщика (необязательно, B2B). Ключ поставщика для признаков supplier_* —
    первый непустой из TIN, VAT, рег. номера; без них — нормализованное ``creditor_name``."""
    supplier_vat: str | None = None
    supplier_reg_no: str | None = None


class LoggedPaymentRequest(PaymentRequest):
    """PaymentRequest в журнале решений: открытого IBAN нет (data-spec: в хранилище только iban_hash).

    ``creditor_iban`` = None, вместо него хеш ``hash_iban`` и производные (страна, код банка).
    Старые записи журнала с открытым IBAN читаются (поле осталось необязательным).
    Строится :func:`ti.contracts.redact_payment_request`.
    """

    creditor_iban: str | None = None  # type: ignore[assignment]
    creditor_iban_hash: str | None = None
    creditor_country: str | None = None
    creditor_bank_code: str | None = None
    supplier_id_hash: str | None = None
    """HMAC реквизита поставщика (журнал 1.4); открытые supplier_tin/vat/reg_no в журнале — None."""
    supplier_name_hash: str | None = None
    """HMAC нормализованного creditor_name (журнал 1.4)."""


# ---------------------------------------------------------------------------
# Причины и оценки моделей
# ---------------------------------------------------------------------------


class Reason(_Strict):
    """Причина решения: код из справочника, вклад TreeSHAP (или 1.0 для правила), текст."""

    code: ReasonCode
    weight: float
    text: str


class Prediction(_Strict):
    """Выход ModelRunner.predict.

    Бинарная модель: ``probability`` = сырая вероятность модели P(класс 1), ``class_probabilities`` = None.
    Многоклассовая: ``class_probabilities`` по всем классам (сумма 1),
    ``probability`` = вероятность самого вероятного класса ``top_class``.
    """

    model_name: ModelName
    model_version: str
    probability: Probability
    class_probabilities: dict[str, float] | None = None
    top_class: str | None = None
    reasons: list[Reason] = Field(default_factory=list, max_length=3)


class ModelVersions(_Strict):
    """Версии трёх моделей, с которыми действует конфигурация решений."""

    fraud: str
    scam_type: str
    mule: str

    def as_dict(self) -> dict[str, str]:
        return {"fraud": self.fraud, "scam_type": self.scam_type, "mule": self.mule}


def format_model_version(models: ModelVersions, decision_config_version: str) -> str:
    """Строка Decision.model_version: ``fraud-0003+scam_type-0003+mule-0003@dc-0007``."""
    return f"{models.fraud}+{models.scam_type}+{models.mule}@{decision_config_version}"


# ---------------------------------------------------------------------------
# Факты платежа и снимок признаков
# ---------------------------------------------------------------------------


class PaymentFacts(_Strict):
    """Факты, по которым работают правила на фактах слоя решений. В модель не идут.

    Считает features (онлайн — OnlineStore.snapshot, офлайн — колонки ``fact_*`` таблицы признаков).
    """

    amount_eur: float
    customer_type: CustomerType
    protection_mode: ProtectionMode
    is_own_account: bool
    payee_is_internal: bool
    """IBAN получателя — счёт BoC."""
    payee_account_id: str | None = None
    payee_on_watchlist: bool
    payee_established: bool
    """Давний получатель: клиент платил ему до первого алерта / попадания в watchlist."""
    payee_institution_type: InstitutionType
    payee_country_differs: bool | None = None
    payee_mule_score: float | None = None
    has_trusted_contact: bool


class OnlineSnapshot(_Strict):
    """Результат OnlineStore.snapshot(request): признаки и факты на момент запроса."""

    payment_id: str
    feature_set_version: str
    features: FeatureVector
    facts: PaymentFacts
    missing: list[str] = Field(default_factory=list)
    """Каких данных о клиенте не нашлось (например, ``device``): их признаки — NaN, модель
    оценивает по остальным. Флага «деградации» больше нет: без моделей решения не принимаются."""

    @model_validator(mode="before")
    @classmethod
    def _drop_degraded(cls, data: Any) -> Any:
        # прежний флаг degraded удалён; старые вызовы и записи с ним принимаются, значение отбрасывается
        if isinstance(data, dict) and "degraded" in data:
            data = {k: v for k, v in data.items() if k != "degraded"}
        return data


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


class Action(_Strict):
    """Decision.action: что показать клиенту."""

    type: PaymentAction
    flow_id: FlowId | None = None
    cooling_off_hours: int | None = None
    notify_trusted_contact: bool | None = None


class ClientQuestion(_Strict):
    """Вопрос сценария для клиента в ответе /v1/serving/decisions: текст и коды вариантов ответа.
    Пометки «тревожный ответ» здесь нет: её знает только ядро (DecisionConfig.challenge)."""

    question_id: str
    text: str
    answer_type: str = "single_choice"
    options: list[str]


class Decision(_Strict):
    """Ответ POST /v1/serving/decisions (data-spec.md, «Выходные данные»).

    Поля ``questions``, ``expires_after_minutes``, ``expires_at``, ``can_confirm_from`` —
    необязательные (журнал 1.3 читается, старые клиенты их игнорируют)."""

    decision_id: str
    payment_id: str
    decision: PaymentAction = Field(description=(
        "Что решил сервис. В режиме SHADOW только пишется в журнал; применять банку — applied_action."))
    risk_score: Probability
    """Калиброванная вероятность от модели 1; 0.0, если модель не вызывалась (свой счёт)."""
    reasons: list[Reason] = Field(default_factory=list, max_length=3)
    scam_type_guess: ScamTypeGuess = ScamTypeGuess.UNKNOWN
    action: Action
    override: OverrideCode | None = None
    """Правило, изменившее решение по порогам; risk_score при этом остаётся вычисленным."""
    analyst_summary: str | None = None
    """LLM-текст; в первой версии не генерируется."""
    model_version: str
    """format_model_version(...): версии моделей и конфигурации решений."""
    mode: DecisionMode = Field(description=(
        "SHADOW — решение считается и пишется в журнал, банку возвращается applied_action = ALLOW; "
        "LIVE — applied_action = decision."))
    latency_ms: int = Field(default=0, description=(
        "Время запроса в движке, мс: ожидание очереди, проверка повтора, признаки, модели, слой решений, "
        "запись в журнал и аудит, обновление истории (без разбора HTTP)."))
    applied_action: PaymentAction = Field(description=(
        "Что банк должен применить к платежу: в SHADOW — всегда ALLOW, в LIVE — decision."))
    """Что банк должен применить: в SHADOW — ALLOW, в LIVE — ``decision`` (журнал 1.3).
    Если не задано (старые записи журнала, конструктор без поля) — выводится из ``mode``;
    после смены ``decision``/``mode`` через model_copy пересчитать :func:`applied_action_for`."""
    questions: list[ClientQuestion] | None = None
    """Вопросы сценария ``action.flow_id``, когда ``decision`` = CHALLENGE; иначе None."""
    expires_after_minutes: int | None = None
    """CHALLENGE: сколько минут ждать ответов (challenge.expires_after_minutes); иначе None."""
    expires_at: AwareDatetime | None = None
    """CHALLENGE: до какого момента ждать ответов; без ответа платёж отменяется."""
    can_confirm_from: AwareDatetime | None = None
    """COOLING_OFF: подтвердить платёж можно не раньше (момент решения + ``action.cooling_off_hours``)."""

    @model_validator(mode="before")
    @classmethod
    def _default_applied_action(cls, data: Any) -> Any:
        if isinstance(data, dict) and "degraded" in data:
            # поле degraded удалено (журнал 1.5): решений без моделей больше нет; в записях 1.1–1.4 оно
            # было, при чтении отбрасывается
            data = {k: v for k, v in data.items() if k != "degraded"}
        if isinstance(data, dict) and data.get("applied_action") is None and "decision" in data:
            data = {**data, "applied_action": applied_action_for(data["decision"], data.get("mode"))}
        return data


SHADOW_NOTE = ("Режим SHADOW: решение {decision} только записано в журнал, применять — applied_action "
               "{applied}. Включить применение решений: PUT /v1/settings/mode {{\"mode\": \"LIVE\"}}.")


class DecisionResponse(Decision):
    """Ответ POST /v1/serving/decisions и /answers: :class:`Decision` плюс пояснение, когда ``decision`` и
    ``applied_action`` расходятся. Пояснение есть только в ответе (в журнал не пишется)."""

    applied_action_note: str | None = Field(default=None, description=(
        "Есть, только когда applied_action ≠ decision (режим SHADOW): почему банку возвращено не само решение."))

    @classmethod
    def of(cls, d: Decision) -> "DecisionResponse":
        note = None
        if d.applied_action != d.decision:
            note = SHADOW_NOTE.format(decision=d.decision.value, applied=d.applied_action.value)
        return cls.model_validate({**d.model_dump(), "applied_action_note": note})


def applied_action_for(decision: PaymentAction | str, mode: DecisionMode | str | None) -> PaymentAction:
    """SHADOW → ALLOW (решение только пишется в журнал); LIVE → само решение."""
    return PaymentAction.ALLOW if mode is not None and DecisionMode(mode) == DecisionMode.SHADOW \
        else PaymentAction(decision)


def with_mode(decision: "Decision", mode: DecisionMode) -> "Decision":
    """Decision с итоговым режимом и пересчитанным applied_action."""
    return decision.model_copy(update={"mode": mode, "applied_action": applied_action_for(decision.decision, mode)})


class ChallengeAnswer(_Strict):
    question_id: str
    value: str
    """Код ответа из закрытого списка сценария (без префикса «!»)."""
    answered_at: AwareDatetime
