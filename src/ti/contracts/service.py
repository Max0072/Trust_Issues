"""Service models: training parameters, registry, training runs, alerts, monitoring, generator.

These are not boundary artifacts, but several layers read them at once (the owning module, cli, api),
so the format is fixed here.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti.contracts.artifacts import ValidationReport
from ti.contracts.decision_api import ModelVersions, Reason
from ti.contracts.enums import (
    TRAINING_STEPS,
    AccountAction,
    DatasetCommitStatus,
    DatasetPurpose,
    DecisionMode,
    ModelName,
    ModelStatus,
    MuleAlertStatus,
    PaymentAction,
    TrainingRunStatus,
    TrainingStep,
)
from ti.contracts.versions import (
    DATASET_COMMIT_SCHEMA_VERSION,
    REGISTRY_SCHEMA_VERSION,
    TRAINING_RUN_SCHEMA_VERSION,
)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class TrainingParams(_M):
    """Training parameters of one model (training.train_*)."""

    iterations: int = 500
    depth: int = 6
    learning_rate: float = 0.05
    seed: int = 42
    split_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    """train / valid / test by time (as_of)."""
    maturation_days: int = 30
    """Payments newer than labels_cutoff - maturation_days are excluded as UNKNOWN."""
    include_probable_fraud: bool = False
    """Treat PROBABLE_FRAUD as class 1 of model 1."""
    holdout_weight_cap: float = Field(20.0, ge=0)
    """Model 1 only, and only when the payment table carries ``holdout`` (data harvested by
    ``ti datasets export-serving``): a holdout row gets sample weight min(1 / holdout_share, cap), every
    other row 1. 0 turns weighting off. Without the column training is unchanged."""
    oof_folds: int = 3
    """Number of time folds for the out-of-fold mule_score."""
    dominant_feature_share: float = 0.5
    """Threshold of the "suspiciously strong feature" check: importance share of a single feature."""


class TrainingStepTiming(_M):
    """A completed step of a run."""

    step: TrainingStep
    started_at: AwareDatetime
    finished_at: AwareDatetime
    duration_s: float


class ModelFitProgress(_M):
    """CatBoost iterations of the current model fit: "iteration of iterations"."""

    phase: str
    """fit: the main fit; oof k/n: a fold model for scoring accounts; without:<feature>: a rerun without
    a suspicious feature (leakage check)."""
    iteration: int
    iterations: int
    """Upper bound on iterations; early stopping may finish sooner."""
    started_at: AwareDatetime


class TrainingProgress(_M):
    """Run progress: current step, completed steps, CatBoost iterations and estimated time remaining."""

    step: TrainingStep | None = None
    """Current step; None: the run has not started yet or has already finished."""
    step_number: int | None = None
    """Number of the current step, starting at 1."""
    steps_total: int = len(TRAINING_STEPS)
    step_started_at: AwareDatetime | None = None
    steps_done: list[TrainingStepTiming] = Field(default_factory=list)
    fit: ModelFitProgress | None = None
    """Only on model training steps (MODEL_TRAINING_STEPS), while CatBoost is fitting."""
    eta_seconds: float | None = None
    """Estimated time remaining for the current CatBoost fit, from its iteration speed (up to the iteration
    upper bound; early stopping may finish sooner). None on other steps and between fits."""
    updated_at: AwareDatetime | None = None


class TrainingRun(_M):
    """data/training_runs/<run_id>.json: status and results of a training run (GET /v1/training/runs/{id})."""

    schema_version: str = TRAINING_RUN_SCHEMA_VERSION
    run_id: str
    """tr_NNNN"""
    status: TrainingRunStatus
    dataset_id: str
    created_at: AwareDatetime
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    feature_tables: dict[str, str] = Field(default_factory=dict)
    """payments | accounts | accounts_scored | payments_with_mule → feature_table_id."""
    models: dict[ModelName, str] = Field(default_factory=dict)
    decision_config_version: str | None = None
    control_cases_passed: bool | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    """Plain-language run warnings: too little data, failed checks and control cases,
    training notes of each model (``<version>: ...``)."""
    timings_s: dict[str, float] = Field(default_factory=dict)
    """Step → duration in seconds (features, mule, mule_oof, fraud, scam_type, thresholds, control_cases,
    report)."""
    progress: TrainingProgress = Field(default_factory=TrainingProgress)
    failed_step: TrainingStep | None = None
    """FAILED: the step the run failed at; the short reason is in ``error`` (no personal data)."""
    owner: str | None = None
    """The process executing the run (host:pid:instance), so that the run does not hang in QUEUED/RUNNING
    after the process dies. None: a record from before 1.3 (owner unknown)."""
    heartbeat_at: AwareDatetime | None = None
    """Last write by the owning process (heartbeat at least every 10 s while training is running)."""


# ---------------------------------------------------------------------------
# Dataset commit (POST /v1/training|serving/datasets/{upload_id}/commit in the background)
# ---------------------------------------------------------------------------


class UploadedFile(_M):
    """An entity file in an upload (or in the dataset version after commit)."""

    file: str
    bytes: int
    rows: int | None = None
    """Number of rows (from the Parquet metadata); for control_cases.json, the number of cases."""


class CommitProgress(_M):
    """Upload validation progress (reported by the datasets module)."""

    phase: Literal["entities", "references", "labels", "write"]
    """entities: checking entities one by one; references: references between entities; labels: labels
    and maturation; write: writing the dataset version."""
    entity: str | None = None
    """The entity being checked now (phase=entities)."""
    entities_done: int = 0
    entities_total: int = 0
    rows_done: int = 0
    """Rows in the entities already checked."""


class DatasetCommitState(_M):
    """Upload commit state in the service state store (key ``dataset_commit:<upload_id>``)."""

    schema_version: str = DATASET_COMMIT_SCHEMA_VERSION
    upload_id: str
    status: DatasetCommitStatus
    started_at: AwareDatetime
    finished_at: AwareDatetime | None = None
    updated_at: AwareDatetime
    """Last write by the process executing the commit (heartbeat)."""
    owner: str
    """The process executing the commit (host:pid:instance), so that it does not hang in COMMITTING after a crash."""
    progress: CommitProgress | None = None
    dataset_id: str | None = None
    report: ValidationReport | None = None
    error: str | None = None
    """FAILED without a report: the short reason (interrupted, internal error)."""


class DatasetUploadStatus(_M):
    """Upload status: GET /v1/training/datasets/{upload_id} and /v1/serving/datasets/{upload_id}."""

    upload_id: str
    status: DatasetCommitStatus
    files: dict[str, UploadedFile] = Field(default_factory=dict)
    """Entity → file. Before commit, the upload files; after, the dataset version files."""
    started_at: AwareDatetime | None = None
    finished_at: AwareDatetime | None = None
    progress: CommitProgress | None = None
    """Only in COMMITTING."""
    dataset_id: str | None = None
    report: ValidationReport | None = None
    error: str | None = None
    purpose: DatasetPurpose = DatasetPurpose.TRAINING
    """Purpose of the upload (set by the endpoint: POST /v1/training/datasets is TRAINING, /v1/serving/datasets is SERVING) and of the version it produced."""


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


class RegistryEvent(_M):
    at: AwareDatetime
    action: str
    """register | approve | promote | retire | rollback | attach_config"""
    version: str
    actor: str
    detail: str = ""


class ModelEntry(_M):
    name: ModelName
    version: str
    status: ModelStatus
    package_dir: str
    """Package path relative to TI_DATA_DIR."""
    training_run_id: str | None = None
    feature_set_version: str
    decision_config_version: str | None = None
    """Threshold draft released together with the model."""
    registered_at: AwareDatetime
    metrics: dict[str, float] = Field(default_factory=dict)
    forced_approval: list[str] = Field(default_factory=list)
    """Blocking failures (checks, control cases) the version was approved with via an explicit
    force; empty: approved normally. The action itself is in history (action=approve, detail FORCED)."""


class ActiveRelease(_M):
    """What is making decisions now: the CHAMPION of each model and the decision config."""

    models: ModelVersions | None
    """None until all three models have a CHAMPION."""
    decision_config_version: str | None


class RegistryState(_M):
    """data/registry/registry.json. Written only by the registry module."""

    schema_version: str = REGISTRY_SCHEMA_VERSION
    entries: list[ModelEntry] = Field(default_factory=list)
    active_decision_config: str | None = None
    history: list[RegistryEvent] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Mules
# ---------------------------------------------------------------------------


class MuleAlert(_M):
    """An account case for an analyst (data-spec.md, MuleAlert). data/mule/alerts.jsonl."""

    alert_id: str
    account_id: str
    created_at: AwareDatetime
    mule_score: float
    reasons: list[Reason] = Field(default_factory=list)
    linked_victims: list[str] = Field(default_factory=list)
    """payment_id of incoming payments from likely victims."""
    recommended_action: AccountAction
    status: MuleAlertStatus = MuleAlertStatus.OPEN
    analyst_decision: AccountAction | None = None
    model_version: str


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------


class SegmentMonitoring(_M):
    segment: str
    decisions: int
    challenge_or_above_share: float
    cooling_off_or_above_share: float
    budget_challenge_or_above: float | None = None
    budget_cooling_off_or_above: float | None = None
    shadow_decisions: int = 0
    """Decisions in SHADOW mode (the payment went through); not included in decisions or the shares above."""
    shadow_challenge_or_above_share: float = 0.0
    shadow_cooling_off_or_above_share: float = 0.0


class MonitoringSummary(_M):
    """GET /v1/monitoring and `ti monitor`: one summary of the decision log and labels."""

    generated_at: AwareDatetime
    decisions_total: int
    period_from: AwareDatetime | None = None
    period_to: AwareDatetime | None = None
    by_action: dict[PaymentAction, int] = Field(default_factory=dict)
    by_mode: dict[DecisionMode, int] = Field(default_factory=dict)
    by_segment: list[SegmentMonitoring] = Field(default_factory=list)
    holdout_count: int = 0
    degraded_count: int = 0
    override_counts: dict[str, int] = Field(default_factory=dict)
    risk_score_histogram: list[int] = Field(default_factory=list)
    """10 bins of 0.1."""
    latency_p50_ms: float | None = None
    latency_p99_ms: float | None = None
    labeled_decisions: int = 0
    fraud_labeled: int = 0
    fraud_protected: int = 0
    """FRAUD with a decision of COOLING_OFF or above."""
    honest_intervened: int = 0
    """HONEST with a decision of CHALLENGE or above."""
    shadow_labeled_decisions: int = 0
    """labeled_decisions, fraud_labeled, fraud_protected, honest_intervened and the segment shares
    count LIVE only; the same for SHADOW (payment not stopped) is in the shadow_* fields."""
    shadow_fraud_labeled: int = 0
    shadow_fraud_protected: int = 0
    shadow_honest_intervened: int = 0
    model_versions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class GenerationSummary(_M):
    out_dir: str
    seed: int
    customers: int
    rows: dict[str, int]
    """entity → number of rows."""
    period_from: AwareDatetime
    period_to: AwareDatetime
    personas: dict[str, str]
    """maria | andreas | mule_student → customer_id."""
    control_cases_file: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Demo personas: identifiers shared by the generator, fixtures and control cases
# ---------------------------------------------------------------------------


class DemoPersona(_M):
    key: str
    customer_id: str
    account_id: str
    display_name: str


DEMO_PERSONAS: dict[str, DemoPersona] = {
    p.key: p
    for p in (
        DemoPersona(key="maria", customer_id="cust_maria", account_id="acc_maria_cur", display_name="Despina, 78"),
        DemoPersona(key="andreas", customer_id="cust_andreas", account_id="acc_andreas_biz", display_name="Andreas, 41"),
        DemoPersona(
            key="mule_student", customer_id="cust_student_mule", account_id="acc_student_mule", display_name="Student, 20"
        ),
    )
}
# Maria's savings account (savings of €50–60k).
MARIA_SAVINGS_ACCOUNT_ID = "acc_maria_sav"
