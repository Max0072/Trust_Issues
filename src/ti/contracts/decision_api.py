"""Input and output of /v1/serving/decisions (data-spec.md: PaymentRequest, Session, Decision) and related types.

Also the types the modules exchange along the decision path:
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
"""Feature vector: name → value. number/bool are float (NaN = missing), category is str | None."""

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# PaymentRequest
# ---------------------------------------------------------------------------


class SessionInfo(BaseModel):
    """The online banking session of the payment (data-spec.md, Session plus fields for the ML models). null means unknown."""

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
    """Payment to decide on: body of POST /v1/serving/decisions. Unknown fields are ignored (the bank may send more)."""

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
        "Verification of Payee result. Not performed (INTERNAL, SWIFT, no service) — "
        "NOT_AVAILABLE, which is also the default."))
    vop_overridden: bool = Field(default=False, description=(
        "The customer continued the payment despite a VoP warning. Default false (no warning)."))
    channel: Channel
    device_id: str | None = Field(default=None, description=(
        "Customer device (fingerprint hash). Absent (B2B, branch) — device features are skipped, "
        "as with payments.device_id in an upload."))
    session: SessionInfo
    requested_at: AwareDatetime
    mode: DecisionMode | None = None
    bank_fraud_score: Probability | None = None
    supplier_tin: str | None = None
    """Supplier identifiers (optional, B2B). The supplier key for the supplier_* features is
    the first non-empty of TIN, VAT, registration number; without them, the normalized ``creditor_name``."""
    supplier_vat: str | None = None
    supplier_reg_no: str | None = None


class LoggedPaymentRequest(PaymentRequest):
    """PaymentRequest as stored in the decision log: no plain IBAN (data-spec: only iban_hash is stored).

    ``creditor_iban`` = None; instead, the ``hash_iban`` hash and derived values (country, bank code).
    Older log records with a plain IBAN are still readable (the field remains optional).
    Built by :func:`ti.contracts.redact_payment_request`.
    """

    creditor_iban: str | None = None  # type: ignore[assignment]
    creditor_iban_hash: str | None = None
    creditor_country: str | None = None
    creditor_bank_code: str | None = None
    supplier_id_hash: str | None = None
    """HMAC of the supplier identifier (log 1.4); the plain supplier_tin/vat/reg_no are None in the log."""
    supplier_name_hash: str | None = None
    """HMAC of the normalized creditor_name (log 1.4)."""


# ---------------------------------------------------------------------------
# Reasons and model scores
# ---------------------------------------------------------------------------


class Reason(_Strict):
    """A reason for the decision: code from the reason catalogue, TreeSHAP contribution (or 1.0 for a rule), text."""

    code: ReasonCode
    weight: float
    text: str


class Prediction(_Strict):
    """A model prediction (output of ModelRunner.predict).

    Binary model: ``probability`` = the raw model probability P(class 1), ``class_probabilities`` = None.
    Multiclass: ``class_probabilities`` over all classes (summing to 1),
    ``probability`` = probability of the most likely class ``top_class``.
    """

    model_name: ModelName
    model_version: str
    probability: Probability
    class_probabilities: dict[str, float] | None = None
    top_class: str | None = None
    reasons: list[Reason] = Field(default_factory=list, max_length=3)


class ModelVersions(_Strict):
    """Versions of the three models the decision config is valid with."""

    fraud: str
    scam_type: str
    mule: str

    def as_dict(self) -> dict[str, str]:
        return {"fraud": self.fraud, "scam_type": self.scam_type, "mule": self.mule}


def format_model_version(models: ModelVersions, decision_config_version: str) -> str:
    """The Decision.model_version string: ``fraud-0003+scam_type-0003+mule-0003@dc-0007``."""
    return f"{models.fraud}+{models.scam_type}+{models.mule}@{decision_config_version}"


# ---------------------------------------------------------------------------
# Payment facts and feature snapshot
# ---------------------------------------------------------------------------


class PaymentFacts(_Strict):
    """Payment facts used by the fact-based rules of the decision layer. Not fed to the model.

    Computed by features (online: OnlineStore.snapshot; offline: the ``fact_*`` columns of the feature table).
    """

    amount_eur: float
    customer_type: CustomerType
    protection_mode: ProtectionMode
    is_own_account: bool
    payee_is_internal: bool
    """The payee IBAN is a BoC account."""
    payee_account_id: str | None = None
    payee_on_watchlist: bool
    payee_established: bool
    """Established payee: the customer paid them before the first alert / watchlist entry."""
    payee_institution_type: InstitutionType
    payee_country_differs: bool | None = None
    payee_mule_score: float | None = None
    has_trusted_contact: bool


class OnlineSnapshot(_Strict):
    """Result of OnlineStore.snapshot(request): features and facts at request time."""

    payment_id: str
    feature_set_version: str
    features: FeatureVector
    facts: PaymentFacts
    missing: list[str] = Field(default_factory=list)
    """Customer data that was not found (for example, ``device``): its features are NaN and the model
    scores on the rest. There is no "degraded" flag any more: no decisions are made without the models."""

    @model_validator(mode="before")
    @classmethod
    def _drop_degraded(cls, data: Any) -> Any:
        # the former degraded flag was removed; old calls and records with it are accepted, the value is dropped
        if isinstance(data, dict) and "degraded" in data:
            data = {k: v for k, v in data.items() if k != "degraded"}
        return data


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


class Action(_Strict):
    """What to show the customer (Decision.action)."""

    type: PaymentAction
    flow_id: FlowId | None = None
    cooling_off_hours: int | None = None
    notify_trusted_contact: bool | None = None


class ClientQuestion(_Strict):
    """A flow question for the customer in the /v1/serving/decisions response: the text and the answer option codes.
    The "alarming answer" flag is not included: only the core knows it (DecisionConfig.challenge)."""

    question_id: str
    text: str
    answer_type: str = "single_choice"
    options: list[str]


class Decision(_Strict):
    """The decision on a payment: response of POST /v1/serving/decisions (data-spec.md, "Output").

    The ``questions``, ``expires_after_minutes``, ``expires_at`` and ``can_confirm_from`` fields are
    optional (log 1.3 is readable, older clients ignore them)."""

    decision_id: str
    payment_id: str
    decision: PaymentAction = Field(description=(
        "What the service decided. In SHADOW mode it is only written to the journal; the bank applies applied_action."))
    risk_score: Probability
    """Calibrated probability from model 1; 0.0 if the model was not called (own account)."""
    reasons: list[Reason] = Field(default_factory=list, max_length=3)
    scam_type_guess: ScamTypeGuess = ScamTypeGuess.UNKNOWN
    action: Action
    override: OverrideCode | None = None
    """The rule that changed the threshold decision; risk_score stays as computed."""
    analyst_summary: str | None = None
    """LLM text; not generated in the first version."""
    model_version: str
    """format_model_version(...): the model and decision config versions."""
    mode: DecisionMode = Field(description=(
        "SHADOW — the decision is computed and written to the journal, the bank gets applied_action = ALLOW; "
        "LIVE — applied_action = decision."))
    latency_ms: int = Field(default=0, description=(
        "Request time in the engine, ms: queue wait, replay check, features, models, decision layer, "
        "journal and audit writes, history update (excluding HTTP parsing)."))
    applied_action: PaymentAction = Field(description=(
        "What the bank must apply to the payment: in SHADOW always ALLOW, in LIVE the decision."))
    """What the bank must apply: ALLOW in SHADOW, ``decision`` in LIVE (log 1.3).
    If not set (older log records, constructor without the field), it is derived from ``mode``;
    after changing ``decision``/``mode`` via model_copy, recompute it with :func:`applied_action_for`."""
    questions: list[ClientQuestion] | None = None
    """Questions of the ``action.flow_id`` flow when ``decision`` = CHALLENGE; otherwise None."""
    expires_after_minutes: int | None = None
    """CHALLENGE: how many minutes to wait for answers (challenge.expires_after_minutes); otherwise None."""
    expires_at: AwareDatetime | None = None
    """CHALLENGE: until when to wait for answers; without an answer the payment is cancelled."""
    can_confirm_from: AwareDatetime | None = None
    """COOLING_OFF: the payment can be confirmed no earlier than this (decision time + ``action.cooling_off_hours``)."""

    @model_validator(mode="before")
    @classmethod
    def _default_applied_action(cls, data: Any) -> Any:
        if isinstance(data, dict) and "degraded" in data:
            # the degraded field was removed (log 1.5): there are no decisions without models any more; records
            # 1.1–1.4 had it, it is dropped on read
            data = {k: v for k, v in data.items() if k != "degraded"}
        if isinstance(data, dict) and data.get("applied_action") is None and "decision" in data:
            data = {**data, "applied_action": applied_action_for(data["decision"], data.get("mode"))}
        return data


SHADOW_NOTE = ("SHADOW mode: decision {decision} is only written to the journal; apply applied_action "
               "{applied}. To apply decisions: PUT /v1/settings/mode {{\"mode\": \"LIVE\"}}.")


class DecisionResponse(Decision):
    """Response of POST /v1/serving/decisions and /answers: :class:`Decision` plus a note when ``decision`` and
    ``applied_action`` differ. The note is only in the response (it is not written to the log)."""

    applied_action_note: str | None = Field(default=None, description=(
        "Present only when applied_action ≠ decision (SHADOW mode): why the bank was not returned the decision itself."))

    @classmethod
    def of(cls, d: Decision) -> "DecisionResponse":
        note = None
        if d.applied_action != d.decision:
            note = SHADOW_NOTE.format(decision=d.decision.value, applied=d.applied_action.value)
        return cls.model_validate({**d.model_dump(), "applied_action_note": note})


def applied_action_for(decision: PaymentAction | str, mode: DecisionMode | str | None) -> PaymentAction:
    """SHADOW → ALLOW (the decision is only written to the log); LIVE → the decision itself."""
    return PaymentAction.ALLOW if mode is not None and DecisionMode(mode) == DecisionMode.SHADOW \
        else PaymentAction(decision)


def with_mode(decision: "Decision", mode: DecisionMode) -> "Decision":
    """Decision with the final mode and a recomputed applied_action."""
    return decision.model_copy(update={"mode": mode, "applied_action": applied_action_for(decision.decision, mode)})


class ChallengeAnswer(_Strict):
    question_id: str
    value: str
    """Answer code from the flow's closed list (without the "!" prefix)."""
    answered_at: AwareDatetime
