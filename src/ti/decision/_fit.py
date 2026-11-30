"""Threshold fitting from friction budgets and simulation of a configuration on history.

The history window is the last third of the feature table's period by ``as_of``. Shares are
computed on final decisions after all rules (own account, materiality, watchlist, holdout),
with the same functions as the online decision (``_rules``).

Why thresholds are fitted per level independently: with t_HOLD > t_COOLING_OFF > t_CHALLENGE,
a payment's outcome "at least L" depends only on t_L (the rules are monotone in the threshold
decision). For each level the budget gives the lowest admissible threshold (strictly above a tie
of scores at the boundary, so the share does not exceed the budget). Threshold = max(that, the
level's lower bound from ``threshold_fit``) and strictly above the threshold of the milder
assigned action; otherwise the budget does not separate the action from its neighbour and the
action is not assigned in the segment (its payments stay with the neighbour — which only lowers
the shares). HOLD is not dropped this way: its threshold is set strictly above the previous one
(the HOLD budget allows that, there are only fewer holds). A small segment is fitted on the
payments of segments of the same customer type (then all), with its own budgets and rules.
All of this goes to ThresholdFitSegment.levels.

The CHALLENGE+/COOLING_OFF+ budget base is payments without a complaint (label HONEST): these are
honest payments and unreported fraud. Effective budget = admissible friction for honest payments
+ the expected share of unreported fraud (Budgets.expected_unreported_fraud_share), at most 1;
HOLD capacity has no correction. Original budget, correction and effective budget go to
ThresholdFitSegment.budget.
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
    ThresholdFitBudget,
    Threshold,
    ThresholdFitLevel,
    ThresholdFitReport,
    ThresholdFitSegment,
    fit_budget,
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
    """Extended per-segment simulation result (ThresholdFitSegment + action shares)."""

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
    budget: ThresholdFitBudget | None = None
    """Segment budgets: original, correction for unreported fraud, effective."""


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
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: a payment table is required")
    if "label" not in df.columns:
        raise ContractMismatch(f"feature_table {manifest.feature_table_id}: no label column")
    if not {"payment_id", "probability"} <= set(fraud_scores.columns):
        raise ContractMismatch("fraud_scores: columns payment_id and probability are required")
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


@dataclass
class LevelFit:
    """The threshold of one action and why it is what it is (→ ThresholdFitLevel)."""

    action: PaymentAction
    min: float | None
    budget_min: float | None
    floor: float | None
    basis: str


@dataclass
class SegmentFit:
    """Segment fit result: where thresholds came from and per-level thresholds (→ ThresholdFitSegment fields)."""

    segment: str
    source: str
    fitted_on: list[str]
    levels: list[LevelFit]
    thresholds: list[Threshold]
    warnings: list[str] = field(default_factory=list)


def floors(config: DecisionConfig) -> dict[PaymentAction, float]:
    p = config.threshold_fit
    return {PA.CHALLENGE: p.min_challenge_score, PA.COOLING_OFF: p.min_cooling_off_score, PA.HOLD: p.min_hold_score}


def _strictly_above(s: float) -> float:
    """Nearest _STEP grid point strictly above s: a tie of scores equal to s stays below the threshold."""
    t = round(math.floor(s / _STEP) * _STEP + _STEP, 6)
    while t <= s:
        t = round(t + _STEP, 6)
    return t


def _budget_min(
    rows: list[HistoryRow], level: PaymentAction, allowed: float, segment: SegmentPolicy, config: DecisionConfig,
) -> tuple[float | None, bool]:
    """The lowest threshold for ``level`` at which the count of ``rows`` "at least level" ≤ allowed.

    → (threshold, reachable). (None, True): the budget does not constrain at any threshold;
    (None, False): the budget is not met at any threshold ≤ 1 (the rules on facts alone exceed
    the budget, or a budget-exceeding tie of scores sits at 1.0).
    """
    below = list(PA)[level.rank - 1]
    forced = 0
    eligible: list[float] = []
    for row in rows:
        if _final_with(row, below, segment, config).at_least(level):
            forced += 1  # watchlist etc.: does not depend on the threshold
        elif _final_with(row, level, segment, config).at_least(level):
            eligible.append(row.score)
    if math.isinf(allowed):
        return None, True
    k = math.floor(allowed + 1e-9) - forced
    if k < 0:
        return None, False
    if k >= len(eligible):
        return None, True
    eligible.sort(reverse=True)
    t = _strictly_above(eligible[k])  # the (k+1)-th largest score and all equal to it: below threshold
    if t > 1.0:
        return None, False
    return t, True


def _fit_levels(
    segment: SegmentPolicy, rows: list[HistoryRow], hold_allowed: float, config: DecisionConfig
) -> list[LevelFit]:
    """Thresholds CHALLENGE → COOLING_OFF → HOLD: max(budget threshold, lower bound), each strictly
    above the threshold of the milder assigned action. If not above, the budget does not separate
    the action from its neighbour: the action is not assigned (its payments stay with the neighbour,
    and the budget is still met). Exception: HOLD's threshold is set strictly above the previous one
    (basis=above_cooling_off); the HOLD budget allows that.
    CHALLENGE+/COOLING_OFF+ budgets are over payments without a complaint, effective (corrected for
    unreported fraud)."""
    no_complaint = [r for r in rows if r.label == PaymentLabel.HONEST]
    b = segment.budgets
    allowed = {
        PA.CHALLENGE: (no_complaint, b.effective_challenge_or_above * len(no_complaint)),
        PA.COOLING_OFF: (no_complaint, b.effective_cooling_off_or_above * len(no_complaint)),
        PA.HOLD: (rows, hold_allowed),
    }
    fl = floors(config)
    prev = 0.0
    out: list[LevelFit] = []
    for level in LEVELS:
        pool, cap = allowed[level]
        bmin, reachable = _budget_min(pool, level, cap, segment, config)
        if not reachable:
            out.append(LevelFit(level, None, None, fl[level], "budget_unreachable"))
            continue
        cand = max(bmin or 0.0, fl[level])
        basis = "budget" if bmin is not None and bmin >= fl[level] else "floor"
        if cand <= prev and level == PA.HOLD:
            # HOLD is not dropped: the HOLD budget allows a threshold ≤ the pause, hence any above the
            # pause too (fewer holds) — set the nearest strictly above, if it is ≤ 1.0
            raised = _strictly_above(prev)
            if raised <= 1.0:
                out.append(LevelFit(level, raised, bmin, fl[level], "above_cooling_off"))
                prev = raised
                continue
        if cand <= prev:
            out.append(LevelFit(level, None, bmin, fl[level], "not_separable"))
            continue
        out.append(LevelFit(level, cand, bmin, fl[level], basis))
        prev = cand
    return out


def _ladder(levels: list[LevelFit], base: SegmentPolicy) -> list[Threshold]:
    """Assigned actions by descending threshold, WARN = half the mildest stopping one, ALLOW from 0."""
    assigned = sorted((lv for lv in levels if lv.min is not None), key=lambda lv: lv.min or 0.0, reverse=True)
    out = [Threshold(min=round(lv.min or 0.0, 6), action=lv.action) for lv in assigned]
    if assigned:
        warn = round((assigned[-1].min or 0.0) / 2, 6)
    else:
        warn = next((t.min for t in base.thresholds if t.action == PA.WARN), 0.0)
    if warn > 0:
        out.append(Threshold(min=warn, action=PA.WARN))
    out.append(Threshold(min=0.0, action=PA.ALLOW))
    return out


def _base_levels(segment: SegmentPolicy, config: DecisionConfig) -> list[LevelFit]:
    mins = {t.action: t.min for t in segment.thresholds}
    fl = floors(config)
    return [LevelFit(a, mins.get(a), None, fl[a], "base") for a in LEVELS]


def _counts(rows: list[HistoryRow]) -> tuple[int, int]:
    return len(rows), sum(1 for r in rows if r.label == PaymentLabel.FRAUD)


def _fmt(x: float | None) -> str:
    return "unbounded" if x is None else f"{x:.6g}"


_BUDGET_OF = {PA.CHALLENGE: "challenge_or_above", PA.COOLING_OFF: "cooling_off_or_above", PA.HOLD: "hold_cases_per_day"}


def _level_warnings(name: str, levels: list[LevelFit]) -> list[str]:
    out: list[str] = []
    prev: LevelFit | None = None
    for lv in levels:
        if lv.basis == "not_separable" and prev is not None:
            out.append(
                f"segment {name}: {lv.action.value} is not assigned by threshold: for budget {_BUDGET_OF[lv.action]} "
                f"the threshold is {_fmt(lv.budget_min)}, lower bound {lv.floor:.6g} — not above the "
                f"{prev.action.value} threshold {prev.min:.6g}; the budget does not separate {lv.action.value} from "
                f"{prev.action.value}, such payments stay {prev.action.value}"
            )
        elif lv.basis == "above_cooling_off" and prev is not None:
            out.append(
                f"segment {name}: HOLD threshold raised to the pause threshold: for budget {_BUDGET_OF[lv.action]} "
                f"the threshold is {_fmt(lv.budget_min)}, lower bound {lv.floor:.6g} — not above the "
                f"{prev.action.value} threshold {prev.min:.6g}; HOLD assigned from {lv.min:.6g}, strictly above "
                f"{prev.action.value}"
            )
        elif lv.basis == "budget_unreachable":
            out.append(
                f"segment {name}: {lv.action.value} is not assigned by threshold: budget {_BUDGET_OF[lv.action]} "
                "is unreachable at any threshold (fact-based rules or scores of 1.0 exceed it on their own)"
            )
        if lv.min is not None:
            prev = lv
    return out


def fit_segments(history: History, config: DecisionConfig) -> list[SegmentFit]:
    """Per-segment fitting. A small segment (fewer than min_segment_payments payments or
    min_segment_fraud FRAUD in the window) takes pooled thresholds: first over segments of the same
    customer type, then over all segments — with the segment's own budgets and rules; if data is
    scarce everywhere — base configuration thresholds."""
    policy = config.threshold_fit
    groups = _by_segment(config, history.rows)

    def enough(rows: list[HistoryRow]) -> bool:
        n, f = _counts(rows)
        return n >= policy.min_segment_payments and f >= policy.min_segment_fraud

    out: list[SegmentFit] = []
    for seg in config.segments:
        own = groups[seg.name]
        types = set(seg.match.customer_types)
        same = [s.name for s in config.segments if types & set(s.match.customer_types)]
        every = [s.name for s in config.segments]
        candidates = [("segment", [seg.name])]
        if same != [seg.name]:
            candidates.append(("customer_type", same))
        if every != same:
            candidates.append(("all", every))
        pools = [(source, names, [r for nm in names for r in groups[nm]]) for source, names in candidates]
        chosen = next((c for c in pools if enough(c[2])), None)
        n, f = _counts(own)
        warnings: list[str] = []
        small = (f"too little data for its own fit: {n} payments (need {policy.min_segment_payments}), "
                 f"{f} FRAUD (need {policy.min_segment_fraud})")
        scarce = chosen is None
        if scarce:
            # scarce everywhere: fit on the widest pool (the previous configuration's thresholds may
            # be tuned for another model); no payments without a complaint at all — base thresholds
            chosen = pools[-1]
            if not any(r.label == PaymentLabel.HONEST for r in chosen[2]):
                levels = _base_levels(seg, config)
                warnings.append(f"segment {seg.name}: {small}; no payments without a complaint in history, nor in the pooled "
                                f"fit — kept the thresholds of base configuration {config.version}")
                out.append(SegmentFit(seg.name, "base", [], levels, _ladder(levels, seg), warnings))
                continue
        source, names, rows = chosen
        if source != "segment" or scarce:
            pn, pf = _counts(rows)
            where = "its own payments" if source == "segment" else f"payments of segments {', '.join(names)}"
            tail = (" — too little data there as well, thresholds are unstable" if scarce else "")
            warnings.append(f"segment {seg.name}: {small}; thresholds fitted on {where} ({pn} payments, "
                            f"{pf} FRAUD) with the segment's budgets and rules{tail}")
        # HOLD capacity is per day for the segment's payments; on a pooled fit, proportional to count
        if source == "segment":
            hold_allowed = seg.budgets.hold_cases_per_day * history.days
        elif n:
            hold_allowed = seg.budgets.hold_cases_per_day * history.days * len(rows) / n
        else:
            hold_allowed = math.inf
        levels = _fit_levels(seg, rows, hold_allowed, config)
        warnings += _level_warnings(seg.name, levels)
        out.append(SegmentFit(seg.name, source, names, levels, _ladder(levels, seg), warnings))
    return out


def config_levels(segment: SegmentPolicy, config: DecisionConfig) -> list[LevelFit]:
    """CHALLENGE/COOLING_OFF/HOLD thresholds as set in the configuration (for simulate)."""
    mins = {t.action: t.min for t in segment.thresholds}
    fl = floors(config)
    return [LevelFit(a, mins.get(a), None, fl[a], "config") for a in LEVELS]


def _config_warnings(segment: SegmentPolicy, config: DecisionConfig, rows: list[HistoryRow]) -> list[str]:
    """What is degenerate in the configuration's thresholds: coinciding, below lower bounds, small segment."""
    out: list[str] = []
    name = segment.name
    by_min: dict[float, list[PaymentAction]] = {}
    for t in segment.thresholds:
        by_min.setdefault(t.min, []).append(t.action)
    for m, acts in by_min.items():
        if len(acts) > 1:
            out.append(f"segment {name}: thresholds {', '.join(a.value for a in acts)} coincide ({m:.6g}) — "
                       f"{', '.join(a.value for a in acts[1:])} is never assigned by threshold")
    fl = floors(config)
    for t in segment.thresholds:
        if t.action in fl and t.min < fl[t.action]:
            out.append(f"segment {name}: {t.action.value} threshold {t.min:.6g} is below the lower bound "
                       f"{fl[t.action]:.6g} — the action fires on near-zero scores")
    p = config.threshold_fit
    n, f = _counts(rows)
    if n < p.min_segment_payments or f < p.min_segment_fraud:
        out.append(f"segment {name}: history has {n} payments and {f} FRAUD (its own fit needs "
                   f"{p.min_segment_payments} and {p.min_segment_fraud}) — the fit will use pooled thresholds")
    return out


def _mins(levels: list[LevelFit]) -> dict[PaymentAction, float | None]:
    return {lv.action: (None if lv.min is None else round(lv.min, 6)) for lv in levels}


def _fits_from_report(config: DecisionConfig) -> dict[str, SegmentFit]:
    """Fit details from config.fit_report — only for segments whose thresholds have not changed since."""
    out: dict[str, SegmentFit] = {}
    rep = config.fit_report
    if rep is None:
        return out
    for s in rep.segments:
        seg = next((x for x in config.segments if x.name == s.segment), None)
        if seg is None or not s.levels or s.threshold_source is None:
            continue
        levels = [LevelFit(lv.action, lv.min, lv.budget_min, lv.floor, lv.basis) for lv in s.levels]
        if _mins(levels) == _mins(config_levels(seg, config)):
            out[s.segment] = SegmentFit(s.segment, s.threshold_source, list(s.fitted_on), levels, seg.thresholds)
    return out


def fit_segment_thresholds(
    segment: SegmentPolicy, rows: list[HistoryRow], days: float, config: DecisionConfig
) -> list[Threshold]:
    """One segment's thresholds from its own rows (without falling back to a pooled fit)."""
    levels = _fit_levels(segment, rows, segment.budgets.hold_cases_per_day * days, config)
    return _ladder(levels, segment)


def simulate_history(history: History, config: DecisionConfig) -> list[SegmentSimulation]:
    out: list[SegmentSimulation] = []
    groups = _by_segment(config, history.rows)
    for seg in config.segments:
        rows = groups[seg.name]
        sim = SegmentSimulation(segment=seg.name, payments=len(rows), honest_payments=0, fraud_payments=0,
                                budget=fit_budget(seg.budgets))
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
    """Budgets that final decisions on history exceed (Budgets field names). Shares of payments
    without a complaint are compared with effective budgets (budget + unreported fraud)."""
    b = segment.budgets
    out: list[str] = []
    if sim.challenge_or_above_share > b.effective_challenge_or_above + _EPS:
        out.append("challenge_or_above")
    if sim.cooling_off_or_above_share > b.effective_cooling_off_or_above + _EPS:
        out.append("cooling_off_or_above")
    if sim.hold_per_day > b.hold_cases_per_day + _EPS:
        out.append("hold_cases_per_day")
    return out


def _budget_warning(sim: SegmentSimulation, segment: SegmentPolicy, name: str, fitted: bool) -> str:
    b = segment.budgets

    def budget(base: float, eff: float) -> str:
        if not b.expected_unreported_fraud_share:
            return f"budget {base:.2%}"
        return (f"effective budget {eff:.2%} (budget {base:.2%} + unreported fraud "
                f"{b.expected_unreported_fraud_share:.2%})")

    actual = {
        "challenge_or_above": (f"CHALLENGE+ share among payments without a complaint {sim.challenge_or_above_share:.2%} > "
                               f"{budget(b.challenge_or_above, b.effective_challenge_or_above)}"),
        "cooling_off_or_above": (
            f"COOLING_OFF+ share among payments without a complaint {sim.cooling_off_or_above_share:.2%} > "
            f"{budget(b.cooling_off_or_above, b.effective_cooling_off_or_above)}"
        ),
        "hold_cases_per_day": f"HOLD per day {sim.hold_per_day:.2f} > budget {b.hold_cases_per_day:.2f}",
    }[name]
    if fitted:
        return (f"segment {sim.segment}: budget {name} unreachable on history ({actual}): "
                "no threshold fits the budget (scores at the maximum or rules stronger than thresholds)")
    return f"segment {sim.segment}: budget {name} exceeded ({actual})"


def _level_models(levels: list[LevelFit]) -> list[ThresholdFitLevel]:
    return [
        ThresholdFitLevel(
            action=lv.action,
            min=None if lv.min is None else round(lv.min, 6),
            budget_min=lv.budget_min,
            floor=lv.floor,
            basis=lv.basis,
        )
        for lv in levels
    ]


def to_report(
    history: History, sims: list[SegmentSimulation], now: datetime | None,
    config: DecisionConfig | None = None, *, fitted: bool = False,
    fits: dict[str, SegmentFit] | None = None,
) -> ThresholdFitReport:
    """Fit/simulation report. ``fits``: where each segment's thresholds came from; for a segment
    with no entry in ``fits`` thresholds are described as set by the configuration
    (threshold_source=config)."""
    policies = {seg.name: seg for seg in config.segments} if config is not None else {}
    groups = _by_segment(config, history.rows) if config is not None else {}
    fits = fits or {}
    segments: list[ThresholdFitSegment] = []
    warnings: list[str] = []
    for s in sims:
        seg = policies.get(s.segment)
        fit = fits.get(s.segment)
        if fit is not None:
            warnings += fit.warnings
        if seg is not None and config is not None and not fitted:
            warnings += _config_warnings(seg, config, groups.get(s.segment, []))
        bad = unreachable_budgets(s, seg) if seg is not None else []
        pooled = fit is not None and fit.source not in ("segment", "base")
        for n in bad:
            if pooled:
                warnings.append(_budget_warning(s, seg, n, False)  # type: ignore[arg-type]
                                + f": thresholds from the pooled fit over segments {', '.join(fit.fitted_on)}")  # type: ignore[union-attr]
            else:
                warnings.append(_budget_warning(s, seg, n, fitted))  # type: ignore[arg-type]
        if fit is not None:
            source, fitted_on, levels = fit.source, fit.fitted_on, fit.levels
        elif seg is not None and config is not None:
            source, fitted_on, levels = "config", [], config_levels(seg, config)
        else:
            source, fitted_on, levels = None, [], []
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
                payments=s.payments,
                threshold_source=source,
                fitted_on=fitted_on,
                levels=_level_models(levels),
                budget=s.budget,
            )
        )
    return ThresholdFitReport(
        fitted_at=now or datetime.now(timezone.utc),
        feature_table_id=history.manifest.feature_table_id,
        segments=segments,
        warnings=warnings,
    )


def fit_history(
    history: History,
    base_config: DecisionConfig,
    *,
    models: ModelVersions,
    version: str,
    now: datetime | None = None,
) -> DecisionConfig:
    """fit_thresholds on already loaded history."""
    now = now or datetime.now(timezone.utc)
    fits = {f.segment: f for f in fit_segments(history, base_config)}
    segments = [
        SegmentPolicy.model_validate(
            {**seg.model_dump(), "thresholds": [t.model_dump() for t in fits[seg.name].thresholds]}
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
    report = to_report(history, simulate_history(history, draft), now, draft, fitted=True, fits=fits)
    return draft.model_copy(update={"fit_report": report})


def fit_thresholds(
    payment_table_dir: Path,
    fraud_scores: pd.DataFrame,
    base_config: DecisionConfig,
    *,
    models: ModelVersions,
    version: str,
    now: datetime | None = None,
) -> DecisionConfig:
    history = load_history(payment_table_dir, fraud_scores, base_config.holdout_share)
    return fit_history(history, base_config, models=models, version=version, now=now)


def simulate_report(history: History, config: DecisionConfig) -> ThresholdFitReport:
    """simulate on already loaded history. "Where thresholds came from" is taken from
    config.fit_report for segments whose thresholds match the fitted ones; otherwise "as in the
    configuration"."""
    return to_report(history, simulate_history(history, config), None, config, fits=_fits_from_report(config))


def simulate(payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig) -> ThresholdFitReport:
    history = load_history(payment_table_dir, fraud_scores, config.holdout_share)
    return simulate_report(history, config)


def simulate_detailed(
    payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig
) -> list[SegmentSimulation]:
    """Like simulate, but with each action's count and shares among payments without a complaint
    (ThresholdFitReport lacks them)."""
    history = load_history(payment_table_dir, fraud_scores, config.holdout_share)
    return simulate_history(history, config)
