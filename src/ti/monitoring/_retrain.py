"""Drift report and retraining policy (pure functions: inputs are objects, output is models)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ti.contracts import (
    CancelledAfterWarning,
    DecisionConfig,
    DecisionRecord,
    LabelRow,
    PaymentAction,
)
from ti.monitoring import _drift
from ti.monitoring._summary import final_records, label_delay_days

PA = PaymentAction
N_BINS = 10

FALLBACK_NUMERIC = ("amount_eur_log",)
"""Request fields for drift when the journal has no feature vectors (numeric)."""
FALLBACK_CATEGORICAL = ("payment_type", "channel", "vop_result", "currency")


REMOVED_POLICY_FIELDS = frozenset({"max_calibration_error", "min_calibration_labels", "calibration_window_days"})
"""Fields of the previous policy that are dropped on read."""


class RetrainPolicy(BaseModel):
    """Automatic training policy (stored in the service state)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    """False: the check is computed and recorded, but training is not started."""
    min_new_labels: int = Field(200, ge=1)
    """At least this many new training-loop labels → run. New labels are labels of TRAINING
    versions uploaded after the release was trained (or after the last automatic run) that were not
    in its training dataset. Serving labels (POST /v1/serving/labels, operator decisions) do not
    count until a person moves them over (``ti datasets export-serving`` → commit TRAINING): after
    that they are TRAINING-version labels and count."""
    max_feature_psi: float = Field(0.25, gt=0)
    """PSI of at least one feature above this → run."""
    max_score_psi: float = Field(0.25, gt=0)
    """PSI of fraud scores (recent window vs. the previous one of equal length) above this → run."""
    min_drift_decisions: int = Field(50, ge=1)
    """Fewer decisions in the window: drift is not assessed (too little data)."""
    check_interval_minutes: int = Field(60, ge=1)
    """Check no more often than this (GET /v1/monitoring); POST /v1/monitoring/check forces it."""
    window_days: int = Field(7, ge=1, le=365)
    """Window of recent decisions for drift."""
    cancelled_after_warning: CancelledAfterWarning = CancelledAfterWarning.EXCLUDE
    """Feedback rule of ``ti datasets export-serving``: a payment the customer cancelled after a warning or
    pause, with no confirmed fraud label, is left out of training (EXCLUDE) or exported as PROBABLE_FRAUD.
    Harvested labels count as new labels once a person commits the export as TRAINING."""

    @model_validator(mode="before")
    @classmethod
    def _drop_removed(cls, data: Any) -> Any:
        # fresh-label check fields were removed; a stored policy with them still reads, values are dropped
        if isinstance(data, dict) and REMOVED_POLICY_FIELDS & data.keys():
            data = {k: v for k, v in data.items() if k not in REMOVED_POLICY_FIELDS}
        return data

    def lookback(self) -> timedelta:
        """How much journal the report needs: two drift windows (scores: recent vs. previous)."""
        return timedelta(days=2 * self.window_days)


class FeatureDrift(BaseModel):
    feature: str
    kind: Literal["number", "category"]
    psi: float | None
    reference_count: int
    recent_count: int
    recent_missing_share: float


class ScoreDrift(BaseModel):
    """Fraud scores (probability): recent window vs. the previous window of the same length."""

    recent_count: int
    reference_count: int
    recent_histogram: list[int]
    reference_histogram: list[int]
    recent_mean: float | None = None
    psi: float | None = None


class SegmentShare(BaseModel):
    segment: str
    decisions: int
    challenge_or_above_share: float
    cooling_off_or_above_share: float
    budget_challenge_or_above: float | None = None
    budget_cooling_off_or_above: float | None = None
    over_budget: bool = False


class ActionShares(BaseModel):
    """Action shares in the window (by ``decision.decision``, LIVE and SHADOW together) and segment budgets."""

    decisions: int
    by_action: dict[str, float]
    segments: list[SegmentShare] = Field(default_factory=list)


class DriftReport(BaseModel):
    generated_at: datetime
    window_from: datetime
    window_to: datetime
    model_version: str | None = None
    """The release's fraud version whose training data we compare against."""
    feature_set_version: str | None = None
    reference_feature_table: str | None = None
    source: Literal["features", "request"]
    """features: decision feature vectors vs. the training table; request: the fallback (no feature
    fields in the journal): request fields, recent window vs. the previous one."""
    missing_journal_fields: list[str] = Field(default_factory=list)
    """Fields to add to the decision journal record for a full computation."""
    recent_decisions: int
    drift_evaluated: bool
    features: list[FeatureDrift] = Field(default_factory=list)
    """By descending PSI."""
    max_feature_psi: float | None = None
    drifted_features: list[str] = Field(default_factory=list)
    scores: ScoreDrift
    label_delay_days: dict[str, float] = Field(default_factory=dict)
    actions: ActionShares
    new_labels: int = 0
    """New training-loop labels (TRAINING versions after ``new_labels_since``); serving labels do not count."""
    new_labels_since: datetime | None = None
    notes: list[str] = Field(default_factory=list)


class RetrainCheck(BaseModel):
    """Result of one policy check."""

    checked_at: datetime
    forced: bool = False
    reasons: list[str] = Field(default_factory=list)
    """What fired (empty: the policy did not fire)."""
    triggered: bool = False
    run_id: str | None = None
    skipped: str | None = None
    """Why training was not started although the check ran (no release, already running, disabled)."""


# ---------------------------------------------------------------------------


def due(last_check_at: datetime | None, policy: RetrainPolicy, now: datetime) -> bool:
    """Whether a check is due: there was no previous check or at least the interval has passed."""
    return last_check_at is None or now - last_check_at >= timedelta(minutes=policy.check_interval_minutes)


def count_new_labels(labels: Sequence[LabelRow], since: datetime | None) -> int:
    """Unique labels (subject, label, known_at) known later than ``since``."""
    keys = {
        (r.subject_type, r.subject_id, r.label, r.known_at)
        for r in labels
        if since is None or r.known_at > since
    }
    return len(keys)


def _hist(scores: Sequence[float]) -> list[int]:
    h = [0] * N_BINS
    for s in scores:
        h[min(max(int(s * N_BINS), 0), N_BINS - 1)] += 1
    return h


def _request_value(r: DecisionRecord, name: str) -> Any:
    if name == "amount_eur_log":
        return float(np.log1p(r.request.amount)) if r.request.currency == "EUR" else None
    v = getattr(r.request, name, None)
    return getattr(v, "value", v)


def _feature_drift(
    reference: pd.DataFrame, recent: Sequence[DecisionRecord], features: Sequence[str], categorical: set[str]
) -> list[FeatureDrift]:
    out: list[FeatureDrift] = []
    for f in features:
        if f not in reference.columns:
            continue
        ref = reference[f].tolist()
        act = [r.features.get(f) for r in recent]
        kind: Literal["number", "category"] = "category" if f in categorical else "number"
        psi = _drift.psi_categorical(ref, act) if kind == "category" else _drift.psi_numeric(ref, act)
        out.append(FeatureDrift(feature=f, kind=kind, psi=psi, reference_count=len(ref),
                                recent_count=len(act), recent_missing_share=_drift.missing_share(act)))
    return out


def _request_drift(reference: Sequence[DecisionRecord], recent: Sequence[DecisionRecord]) -> list[FeatureDrift]:
    out: list[FeatureDrift] = []
    for f in FALLBACK_NUMERIC + FALLBACK_CATEGORICAL:
        ref = [_request_value(r, f) for r in reference]
        act = [_request_value(r, f) for r in recent]
        kind: Literal["number", "category"] = "number" if f in FALLBACK_NUMERIC else "category"
        psi = _drift.psi_numeric(ref, act) if kind == "number" else _drift.psi_categorical(ref, act)
        out.append(FeatureDrift(feature=f, kind=kind, psi=psi, reference_count=len(ref),
                                recent_count=len(act), recent_missing_share=_drift.missing_share(act)))
    return out


def _actions(recent: Sequence[DecisionRecord], config: DecisionConfig | None) -> ActionShares:
    n = len(recent)
    counts = Counter(r.decision.decision for r in recent)
    by_action = {a.value: (counts[a] / n if n else 0.0) for a in PA if counts[a]}
    budgets = {s.name: s.budgets for s in config.segments} if config is not None else {}
    names = list(budgets)
    names += sorted({r.segment for r in recent if r.segment is not None and r.segment not in budgets})
    segments: list[SegmentShare] = []
    for name in names:
        rows = [r for r in recent if r.segment == name]
        k = len(rows)
        ch = sum(r.decision.decision.at_least(PA.CHALLENGE) for r in rows) / k if k else 0.0
        co = sum(r.decision.decision.at_least(PA.COOLING_OFF) for r in rows) / k if k else 0.0
        b = budgets.get(name)
        over = bool(b and k and (ch > b.effective_challenge_or_above or co > b.effective_cooling_off_or_above))
        segments.append(SegmentShare(
            segment=name, decisions=k, challenge_or_above_share=ch, cooling_off_or_above_share=co,
            budget_challenge_or_above=b.effective_challenge_or_above if b else None,
            budget_cooling_off_or_above=b.effective_cooling_off_or_above if b else None, over_budget=over))
    return ActionShares(decisions=n, by_action=by_action, segments=segments)


def drift_report(
    records: Sequence[DecisionRecord],
    reference: pd.DataFrame | None,
    *,
    features: Sequence[str] = (),
    categorical: Sequence[str] = (),
    feature_set_version: str | None = None,
    model_version: str | None = None,
    reference_feature_table: str | None = None,
    labels: Sequence[LabelRow] = (),
    training_labels: Sequence[LabelRow] = (),
    config: DecisionConfig | None = None,
    policy: RetrainPolicy | None = None,
    new_labels_since: datetime | None = None,
    now: datetime,
) -> DriftReport:
    """Report: feature PSI (training table ``reference`` vs. recent decision vectors),
    scores, label delay, action shares vs. budget.

    ``labels``: labels for observation (label delay; serving labels included). ``training_labels``:
    new training-loop labels (TRAINING versions uploaded after ``new_labels_since``; selected by the
    caller): only they give ``new_labels`` and the label-count trigger. Serving labels never start
    training.

    Decisions are DECISION records (with answer replacement), without missing customer data
    (``degraded``: some features NaN), with the same ``feature_set_version``.
    If recent decisions have no feature vectors (or there is no ``reference``) — drift over request
    fields, recent window vs. the previous one; ``missing_journal_fields`` lists what is missing."""
    policy = policy or RetrainPolicy()
    win = timedelta(days=policy.window_days)
    notes: list[str] = []
    final = [r for r in final_records(records) if not r.degraded]
    recent = [r for r in final if now - win <= r.created_at <= now]
    previous = [r for r in final if now - 2 * win <= r.created_at < now - win]

    comparable = [r for r in recent if feature_set_version is None or r.feature_set_version == feature_set_version]
    if len(comparable) < len(recent):
        notes.append(f"decisions with a different feature_set_version: {len(recent) - len(comparable)} (not compared)")
    with_vectors = [r for r in comparable if r.features]
    missing: list[str] = []
    if comparable and not with_vectors:
        missing.append("features")
    use_features = reference is not None and bool(with_vectors) and bool(features)
    if reference is None and features:
        notes.append("training feature table unavailable — drift computed on request fields")
    if use_features:
        assert reference is not None
        drift = _feature_drift(reference, with_vectors, features, set(categorical))
        n_eval = len(with_vectors)
    else:
        drift = _request_drift(previous, recent)
        n_eval = min(len(recent), len(previous))
        if missing:
            notes.append("journal records have no feature vectors: DecisionRecord.features is required")
    evaluated = n_eval >= policy.min_drift_decisions
    if not evaluated:
        notes.append(f"too few decisions for drift: {n_eval} < {policy.min_drift_decisions}")
    drift.sort(key=lambda d: -1.0 if d.psi is None else d.psi, reverse=True)
    psis = [d.psi for d in drift if d.psi is not None]
    drifted = [d.feature for d in drift if d.psi is not None and d.psi > policy.max_feature_psi]

    rs = [r.fraud.probability for r in recent if r.fraud is not None]
    ps = [r.fraud.probability for r in previous if r.fraud is not None]
    rh, ph = _hist(rs), _hist(ps)
    scores = ScoreDrift(recent_count=len(rs), reference_count=len(ps), recent_histogram=rh, reference_histogram=ph,
                        recent_mean=float(np.mean(rs)) if rs else None,
                        psi=_drift.psi_from_counts(ph, rh) if rs and ps else None)

    return DriftReport(
        generated_at=now,
        window_from=now - win,
        window_to=now,
        model_version=model_version,
        feature_set_version=feature_set_version,
        reference_feature_table=reference_feature_table,
        source="features" if use_features else "request",
        missing_journal_fields=missing,
        recent_decisions=len(recent),
        drift_evaluated=evaluated,
        features=drift,
        max_feature_psi=max(psis) if psis else None,
        drifted_features=drifted,
        scores=scores,
        label_delay_days=label_delay_days(labels),
        actions=_actions(recent, config),
        new_labels=count_new_labels(training_labels, None),
        new_labels_since=new_labels_since,
        notes=notes,
    )


def retrain_reasons(report: DriftReport, policy: RetrainPolicy, *, quality: bool = True) -> list[str]:
    """Policy conditions that fired. ``quality=False``: drift is not considered
    (it already triggered an automatic run for this release), only the number of new labels."""
    reasons: list[str] = []
    if report.new_labels >= policy.min_new_labels:
        reasons.append(f"new labels {report.new_labels} ≥ {policy.min_new_labels}")
    if not quality:
        return reasons
    if report.drift_evaluated and report.drifted_features:
        top = [d for d in report.features if d.feature in report.drifted_features][:5]
        listed = ", ".join(f"{d.feature} {d.psi:.3f}" for d in top)
        reasons.append(f"feature drift (PSI > {policy.max_feature_psi}): {listed}")
    s = report.scores
    if (s.psi is not None and s.psi > policy.max_score_psi
            and min(s.recent_count, s.reference_count) >= policy.min_drift_decisions):
        reasons.append(f"score drift: PSI {s.psi:.3f} > {policy.max_score_psi}")
    return reasons


__all__ = [
    "ActionShares", "DriftReport", "FeatureDrift", "RetrainCheck", "RetrainPolicy",
    "ScoreDrift", "SegmentShare", "count_new_labels", "drift_report", "due", "retrain_reasons",
]
