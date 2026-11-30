"""Отчёт о дрейфе и политика переобучения (чистые функции: входы — объекты, выход — модели)."""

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
"""Поля запроса для дрейфа, если в журнале нет векторов признаков (числовые)."""
FALLBACK_CATEGORICAL = ("payment_type", "channel", "vop_result", "currency")


REMOVED_POLICY_FIELDS = frozenset({"max_calibration_error", "min_calibration_labels", "calibration_window_days"})
"""Поля прежней политики, которые при чтении отбрасываются."""


class RetrainPolicy(BaseModel):
    """Политика автозапуска обучения (хранится в состоянии сервиса)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    """False — проверка считается и пишется, но обучение не запускается."""
    min_new_labels: int = Field(200, ge=1)
    """Новых меток контура обучения — не меньше → запуск. Новые — метки TRAINING-версий, загруженных
    после обучения выпуска (или прошлого автозапуска), которых не было в датасете его обучения.
    Метки из работы (POST /v1/serving/labels, решения оператора) сюда не входят, пока человек не перенёс их
    (``ti datasets export-serving`` → commit TRAINING): после этого они — метки TRAINING-версии и считаются."""
    max_feature_psi: float = Field(0.25, gt=0)
    """PSI хотя бы одного признака выше → запуск."""
    max_score_psi: float = Field(0.25, gt=0)
    """PSI оценок fraud (недавнее окно против предыдущего такого же) выше → запуск."""
    min_drift_decisions: int = Field(50, ge=1)
    """Меньше решений в окне — дрейф не оценивается (мало данных)."""
    check_interval_minutes: int = Field(60, ge=1)
    """Проверка не чаще (GET /v1/monitoring); POST /v1/monitoring/check — принудительно."""
    window_days: int = Field(7, ge=1, le=365)
    """Окно недавних решений для дрейфа."""
    cancelled_after_warning: CancelledAfterWarning = CancelledAfterWarning.EXCLUDE
    """Feedback rule of ``ti datasets export-serving``: a payment the customer cancelled after a warning or
    pause, with no confirmed fraud label, is left out of training (EXCLUDE) or exported as PROBABLE_FRAUD.
    Harvested labels count as new labels once a person commits the export as TRAINING."""

    @model_validator(mode="before")
    @classmethod
    def _drop_removed(cls, data: Any) -> Any:
        # поля проверки на свежих метках удалены; сохранённая политика с ними читается, значения отбрасываются
        if isinstance(data, dict) and REMOVED_POLICY_FIELDS & data.keys():
            data = {k: v for k, v in data.items() if k not in REMOVED_POLICY_FIELDS}
        return data

    def lookback(self) -> timedelta:
        """Сколько журнала нужно отчёту: два окна дрейфа (оценки — недавнее против предыдущего)."""
        return timedelta(days=2 * self.window_days)


class FeatureDrift(BaseModel):
    feature: str
    kind: Literal["number", "category"]
    psi: float | None
    reference_count: int
    recent_count: int
    recent_missing_share: float


class ScoreDrift(BaseModel):
    """Оценки fraud (probability): недавнее окно против предыдущего окна той же длины."""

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
    """Доли действий в окне (по ``decision.decision``, LIVE и SHADOW вместе) и бюджеты сегментов."""

    decisions: int
    by_action: dict[str, float]
    segments: list[SegmentShare] = Field(default_factory=list)


class DriftReport(BaseModel):
    generated_at: datetime
    window_from: datetime
    window_to: datetime
    model_version: str | None = None
    """fraud-версия выпуска, с обучением которой сравниваем."""
    feature_set_version: str | None = None
    reference_feature_table: str | None = None
    source: Literal["features", "request"]
    """features — векторы признаков решений против таблицы обучения; request — запасной вариант
    (полей признаков в журнале нет): поля запроса, недавнее окно против предыдущего."""
    missing_journal_fields: list[str] = Field(default_factory=list)
    """Какие поля нужно добавить в запись журнала решений для полного расчёта."""
    recent_decisions: int
    drift_evaluated: bool
    features: list[FeatureDrift] = Field(default_factory=list)
    """По убыванию PSI."""
    max_feature_psi: float | None = None
    drifted_features: list[str] = Field(default_factory=list)
    scores: ScoreDrift
    label_delay_days: dict[str, float] = Field(default_factory=dict)
    actions: ActionShares
    new_labels: int = 0
    """Новые метки контура обучения (TRAINING-версии после ``new_labels_since``); метки работы не считаются."""
    new_labels_since: datetime | None = None
    notes: list[str] = Field(default_factory=list)


class RetrainCheck(BaseModel):
    """Итог одной проверки политики."""

    checked_at: datetime
    forced: bool = False
    reasons: list[str] = Field(default_factory=list)
    """Что сработало (пусто — политика не сработала)."""
    triggered: bool = False
    run_id: str | None = None
    skipped: str | None = None
    """Почему обучение не запущено, хотя проверка выполнена (нет выпуска, уже идёт, выключено)."""


# ---------------------------------------------------------------------------


def due(last_check_at: datetime | None, policy: RetrainPolicy, now: datetime) -> bool:
    """Пора ли проверять: прошлой проверки не было или прошло не меньше интервала."""
    return last_check_at is None or now - last_check_at >= timedelta(minutes=policy.check_interval_minutes)


def count_new_labels(labels: Sequence[LabelRow], since: datetime | None) -> int:
    """Уникальные метки (субъект, метка, known_at), известные позже ``since``."""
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
    """Отчёт: PSI признаков (таблица обучения ``reference`` против векторов недавних решений),
    оценки, задержка меток, доли действий против бюджета.

    ``labels`` — метки для наблюдения (задержка меток; в том числе метки работы). ``training_labels`` —
    новые метки контура обучения (TRAINING-версии, загруженные после ``new_labels_since``; отбирает
    вызывающий): только они дают ``new_labels`` и запуск по числу меток. Метки работы обучение не запускают.

    Решения — DECISION-записи (с заменой ответами), без пропусков данных о клиенте (``degraded``: часть
    признаков NaN), с той же ``feature_set_version``.
    Если у недавних решений нет векторов признаков (или нет ``reference``) — дрейф по полям
    запроса, недавнее окно против предыдущего; в ``missing_journal_fields`` — чего не хватает."""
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
    """Сработавшие условия политики. ``quality=False`` — дрейф не учитывается
    (по нему уже был автозапуск для этого выпуска), только число новых меток."""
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
