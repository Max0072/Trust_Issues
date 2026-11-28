"""Подбор порогов из бюджетов трения и симуляция конфигурации на истории.

Окно истории — последняя треть периода таблицы признаков по ``as_of``. Доли считаются
по итоговым решениям после всех правил (свой счёт, существенность, watchlist, holdout),
теми же функциями, что и онлайн-решение (``_rules``).

Почему пороги подбираются по уровням независимо: при t_HOLD ≥ t_COOLING_OFF ≥ t_CHALLENGE
итог «не ниже L» у платежа зависит только от t_L (правила монотонны по решению порогов).
Поэтому для каждого уровня берётся наименьший порог, укладывающийся в бюджет, а затем
пороги выравниваются вверх до монотонности — это только уменьшает доли.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ti.contracts import (
    AS_OF_COLUMN,
    ConfigStatus,
    ContractMismatch,
    DecisionConfig,
    FeatureTableManifest,
    ModelVersions,
    PaymentAction,
    PaymentFacts,
    PaymentLabel,
    SegmentPolicy,
    SubjectType,
    Threshold,
    ThresholdFitReport,
    ThresholdFitSegment,
    payment_facts_from_row,
    read_feature_table,
)
from ti.decision._rules import apply_rules, evaluate, is_holdout, try_segment

PA = PaymentAction
LEVELS: tuple[PaymentAction, ...] = (PA.CHALLENGE, PA.COOLING_OFF, PA.HOLD)
WINDOW_FRACTION = 1 / 3
_STEP = 1e-6


@dataclass
class HistoryRow:
    payment_id: str
    facts: PaymentFacts
    score: float
    label: str | None
    holdout: bool


@dataclass
class History:
    manifest: FeatureTableManifest
    rows: list[HistoryRow]
    days: float
    window_from: datetime | None
    window_to: datetime | None


@dataclass
class SegmentSimulation:
    """Расширенный итог симуляции по сегменту (ThresholdFitSegment + доли действий)."""

    segment: str
    payments: int
    honest_payments: int
    fraud_payments: int
    action_counts: dict[PaymentAction, int] = field(default_factory=dict)
    honest_action_share: dict[PaymentAction, float] = field(default_factory=dict)
    challenge_or_above_share: float = 0.0
    cooling_off_or_above_share: float = 0.0
    hold_per_day: float = 0.0
    saved_eur: float = 0.0
    fraud_eur: float = 0.0


def _label(v: object) -> str | None:
    if v is None:
        return None
    try:
        if pd.isna(v):  # type: ignore[arg-type]
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def load_history(payment_table_dir: Path, fraud_scores: pd.DataFrame, holdout_share: float) -> History:
    manifest, df = read_feature_table(payment_table_dir)
    if manifest.subject != SubjectType.PAYMENT:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: нужна таблица платежей")
    if "label" not in df.columns:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: нет колонки label")
    if not {"payment_id", "probability"} <= set(fraud_scores.columns):
        raise ContractMismatch("fraud_scores: нужны колонки payment_id и probability")
    scores = fraud_scores[["payment_id", "probability"]].drop_duplicates("payment_id", keep="last")
    df = df.merge(scores, on="payment_id", how="inner")
    if df.empty:
        return History(manifest, [], 1.0, None, None)

    as_of = pd.to_datetime(df[AS_OF_COLUMN], utc=True)
    t_min, t_max = as_of.min(), as_of.max()
    cutoff = t_max - (t_max - t_min) * WINDOW_FRACTION
    win = df[as_of >= cutoff]
    days = max((t_max - cutoff).total_seconds() / 86400.0, 1.0)

    rows = [
        HistoryRow(
            payment_id=str(r["payment_id"]),
            facts=payment_facts_from_row(r),
            score=float(r["probability"]),
            label=_label(r["label"]),
            holdout=is_holdout(str(r["payment_id"]), holdout_share),
        )
        for _, r in win.iterrows()
    ]
    return History(manifest, rows, days, cutoff.to_pydatetime(), t_max.to_pydatetime())


def _by_segment(config: DecisionConfig, rows: list[HistoryRow]) -> dict[str, list[HistoryRow]]:
    out: dict[str, list[HistoryRow]] = {s.name: [] for s in config.segments}
    for row in rows:
        seg = try_segment(config, row.facts)
        if seg is not None:
            out[seg.name].append(row)
    return out


def _final_with(row: HistoryRow, thr: PaymentAction, segment: SegmentPolicy, config: DecisionConfig) -> PaymentAction:
    if row.facts.is_own_account:
        return config.own_account_action
    return apply_rules(thr, row.facts, segment, config, holdout=row.holdout).final_action


def _level_threshold(
    rows: list[HistoryRow], level: PaymentAction, allowed: float, segment: SegmentPolicy,
    config: DecisionConfig, fallback: float,
) -> float:
    """Наименьший порог уровня ``level``, при котором итог «не ниже level» у ``rows`` ≤ allowed."""
    below = list(PA)[level.rank - 1]
    forced = 0
    eligible: list[float] = []
    for row in rows:
        if _final_with(row, below, segment, config).at_least(level):
            forced += 1  # watchlist и т.п.: не зависит от порога
        elif _final_with(row, level, segment, config).at_least(level):
            eligible.append(row.score)
    k = math.floor(allowed + 1e-9) - forced
    if k < 0:
        return 1.0
    if k >= len(eligible):
        return fallback  # бюджет не ограничивает: оставляем порог базовой конфигурации
    eligible.sort(reverse=True)
    s = eligible[k]  # (k+1)-я по величине оценка должна оказаться ниже порога
    return min(1.0, math.floor(s / _STEP) * _STEP + _STEP)


def _base_min(segment: SegmentPolicy, level: PaymentAction) -> float:
    for t in segment.thresholds:
        if t.action == level:
            return t.min
    return 1.0


def fit_segment_thresholds(
    segment: SegmentPolicy, rows: list[HistoryRow], days: float, config: DecisionConfig
) -> list[Threshold]:
    honest = [r for r in rows if r.label == PaymentLabel.HONEST]
    b = segment.budgets
    t_ch = _level_threshold(
        honest, PA.CHALLENGE, b.challenge_or_above * len(honest), segment, config, _base_min(segment, PA.CHALLENGE)
    )
    t_co = _level_threshold(
        honest, PA.COOLING_OFF, b.cooling_off_or_above * len(honest), segment, config,
        _base_min(segment, PA.COOLING_OFF),
    )
    t_ho = _level_threshold(
        rows, PA.HOLD, b.hold_cases_per_day * days, segment, config, _base_min(segment, PA.HOLD)
    )
    t_co = max(t_co, t_ch)
    t_ho = max(t_ho, t_co)
    r = lambda x: round(x, 6)  # noqa: E731
    return [
        Threshold(min=r(t_ho), action=PA.HOLD),
        Threshold(min=r(t_co), action=PA.COOLING_OFF),
        Threshold(min=r(t_ch), action=PA.CHALLENGE),
        Threshold(min=r(t_ch / 2), action=PA.WARN),
        Threshold(min=0.0, action=PA.ALLOW),
    ]


def simulate_history(history: History, config: DecisionConfig) -> list[SegmentSimulation]:
    out: list[SegmentSimulation] = []
    groups = _by_segment(config, history.rows)
    for seg in config.segments:
        rows = groups[seg.name]
        sim = SegmentSimulation(segment=seg.name, payments=len(rows), honest_payments=0, fraud_payments=0)
        counts = {a: 0 for a in PA}
        honest_counts = {a: 0 for a in PA}
        hold = 0
        for row in rows:
            final = evaluate(row.facts, row.score, config, row.payment_id, holdout=row.holdout).final_action
            counts[final] += 1
            if final == PA.HOLD:
                hold += 1
            if row.label == PaymentLabel.HONEST:
                sim.honest_payments += 1
                honest_counts[final] += 1
            elif row.label == PaymentLabel.FRAUD:
                sim.fraud_payments += 1
                sim.fraud_eur += row.facts.amount_eur
                if final.at_least(PA.COOLING_OFF):
                    sim.saved_eur += row.facts.amount_eur
        n = sim.honest_payments
        sim.action_counts = counts
        sim.honest_action_share = {a: (c / n if n else 0.0) for a, c in honest_counts.items()}
        sim.challenge_or_above_share = sum(c for a, c in honest_counts.items() if a.at_least(PA.CHALLENGE)) / n if n else 0.0
        sim.cooling_off_or_above_share = (
            sum(c for a, c in honest_counts.items() if a.at_least(PA.COOLING_OFF)) / n if n else 0.0
        )
        sim.hold_per_day = hold / history.days
        out.append(sim)
    return out


_EPS = 1e-9


def unreachable_budgets(sim: SegmentSimulation, segment: SegmentPolicy) -> list[str]:
    """Бюджеты, которые итоговые решения на истории превышают (имена полей Budgets)."""
    b = segment.budgets
    out: list[str] = []
    if sim.challenge_or_above_share > b.challenge_or_above + _EPS:
        out.append("challenge_or_above")
    if sim.cooling_off_or_above_share > b.cooling_off_or_above + _EPS:
        out.append("cooling_off_or_above")
    if sim.hold_per_day > b.hold_cases_per_day + _EPS:
        out.append("hold_cases_per_day")
    return out


def _budget_warning(sim: SegmentSimulation, segment: SegmentPolicy, name: str, fitted: bool) -> str:
    b = segment.budgets
    actual = {
        "challenge_or_above": f"доля CHALLENGE+ {sim.challenge_or_above_share:.2%} > бюджета {b.challenge_or_above:.2%}",
        "cooling_off_or_above": (
            f"доля COOLING_OFF+ {sim.cooling_off_or_above_share:.2%} > бюджета {b.cooling_off_or_above:.2%}"
        ),
        "hold_cases_per_day": f"HOLD в день {sim.hold_per_day:.2f} > бюджета {b.hold_cases_per_day:.2f}",
    }[name]
    if fitted:
        return (f"сегмент {sim.segment}: бюджет {name} недостижим на истории ({actual}): "
                "порог не укладывается в бюджет (оценки на максимуме или правила сильнее порогов)")
    return f"сегмент {sim.segment}: бюджет {name} превышен ({actual})"


def to_report(
    history: History, sims: list[SegmentSimulation], now: datetime | None,
    config: DecisionConfig | None = None, *, fitted: bool = False,
) -> ThresholdFitReport:
    policies = {seg.name: seg for seg in config.segments} if config is not None else {}
    segments: list[ThresholdFitSegment] = []
    warnings: list[str] = []
    for s in sims:
        seg = policies.get(s.segment)
        bad = unreachable_budgets(s, seg) if seg is not None else []
        warnings += [_budget_warning(s, seg, n, fitted) for n in bad]  # type: ignore[arg-type]
        segments.append(
            ThresholdFitSegment(
                segment=s.segment,
                honest_payments=s.honest_payments,
                challenge_or_above_share=s.challenge_or_above_share,
                cooling_off_or_above_share=s.cooling_off_or_above_share,
                hold_per_day=s.hold_per_day,
                saved_eur=s.saved_eur,
                fraud_payments=s.fraud_payments,
                unreachable_budgets=bad,
            )
        )
    return ThresholdFitReport(
        fitted_at=now or datetime.now(timezone.utc),
        feature_table_id=history.manifest.feature_table_id,
        segments=segments,
        warnings=warnings,
    )


def fit_thresholds(
    payment_table_dir: Path,
    fraud_scores: pd.DataFrame,
    base_config: DecisionConfig,
    *,
    models: ModelVersions,
    version: str,
    now: datetime | None = None,
) -> DecisionConfig:
    now = now or datetime.now(timezone.utc)
    history = load_history(payment_table_dir, fraud_scores, base_config.holdout_share)
    groups = _by_segment(base_config, history.rows)
    segments = [
        SegmentPolicy.model_validate(
            {
                **seg.model_dump(),
                "thresholds": [
                    t.model_dump() for t in fit_segment_thresholds(seg, groups[seg.name], history.days, base_config)
                ],
            }
        )
        for seg in base_config.segments
    ]
    draft = DecisionConfig.model_validate(
        {
            **base_config.model_dump(),
            "segments": [s.model_dump() for s in segments],
            "models": models.model_dump(),
            "version": version,
            "created_at": now,
            "status": ConfigStatus.DRAFT,
            "based_on": base_config.version,
            "fit_report": None,
        }
    )
    report = to_report(history, simulate_history(history, draft), now, draft, fitted=True)
    return draft.model_copy(update={"fit_report": report})


def simulate(payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig) -> ThresholdFitReport:
    history = load_history(payment_table_dir, fraud_scores, config.holdout_share)
    return to_report(history, simulate_history(history, config), None, config)


def simulate_detailed(
    payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig
) -> list[SegmentSimulation]:
    """Как simulate, но с числом каждого действия и долями у честных (в ThresholdFitReport их нет)."""
    history = load_history(payment_table_dir, fraud_scores, config.holdout_share)
    return simulate_history(history, config)
