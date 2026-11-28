"""Сводка по журналу решений и меткам."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Sequence

import numpy as np

from ti.contracts import (
    DecisionConfig,
    DecisionMode,
    DecisionEventType,
    DecisionRecord,
    LabelRow,
    LabelSource,
    MonitoringSummary,
    PaymentAction,
    PaymentLabel,
    SegmentMonitoring,
    SubjectType,
    effective_labels,
)

PA = PaymentAction
N_BINS = 10


def _bin(score: float) -> int:
    return min(max(int(score * N_BINS), 0), N_BINS - 1)


def final_records(records: Sequence[DecisionRecord]) -> list[DecisionRecord]:
    """Одна запись на decision_id: DECISION, заменённая последней CHALLENGE_ANSWERED (по created_at)."""
    base: dict[str, DecisionRecord] = {}
    answered: dict[str, DecisionRecord] = {}
    order: list[str] = []
    for r in records:
        if r.event_type == DecisionEventType.DECISION:
            if r.decision_id not in base:
                order.append(r.decision_id)
            base[r.decision_id] = r
        elif r.event_type == DecisionEventType.CHALLENGE_ANSWERED:
            prev = answered.get(r.decision_id)
            if prev is None or r.created_at >= prev.created_at:
                answered[r.decision_id] = r
    out: list[DecisionRecord] = []
    for did in order:
        out.append(answered.get(did, base[did]))
    # ответы без исходной записи решения тоже учитываем
    out += [r for did, r in answered.items() if did not in base]
    return out


def _share(n: int, total: int) -> float:
    return n / total if total else 0.0


def label_delay_days(labels: Sequence[LabelRow], *, include_maturation: bool = False) -> dict[str, float]:
    """Задержка меток платежей known_at − event_time, дни: count, p50, p90, max.

    В MonitoringSummary поля для этого нет — функция отдельно."""
    delays = [
        (r.known_at - r.event_time).total_seconds() / 86400.0
        for r in labels
        if r.subject_type == SubjectType.PAYMENT and (include_maturation or r.source != LabelSource.MATURATION)
    ]
    if not delays:
        return {"count": 0.0}
    arr = np.asarray(delays)
    return {
        "count": float(len(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
    }


def summarize(
    records: Sequence[DecisionRecord],
    labels: Sequence[LabelRow] = (),
    config: DecisionConfig | None = None,
    *,
    now: datetime | None = None,
) -> MonitoringSummary:
    now = now or datetime.now(timezone.utc)
    final = final_records(records)

    by_action: Counter[PaymentAction] = Counter(r.decision.decision for r in final)
    by_mode = Counter(r.decision.mode for r in final)

    seg_budgets = {s.name: s.budgets for s in config.segments} if config is not None else {}
    seg_names: list[str] = [s.name for s in config.segments] if config is not None else []
    for r in final:
        if r.segment is not None and r.segment not in seg_names:
            seg_names.append(r.segment)
    by_segment: list[SegmentMonitoring] = []

    def _shares(rows: list[DecisionRecord]) -> tuple[float, float]:
        return (
            _share(sum(r.decision.decision.at_least(PA.CHALLENGE) for r in rows), len(rows)),
            _share(sum(r.decision.decision.at_least(PA.COOLING_OFF) for r in rows), len(rows)),
        )

    for name in seg_names:
        rows = [r for r in final if r.segment == name]
        live = [r for r in rows if r.decision.mode == DecisionMode.LIVE]
        shadow = [r for r in rows if r.decision.mode == DecisionMode.SHADOW]
        b = seg_budgets.get(name)
        ch, co = _shares(live)
        sh_ch, sh_co = _shares(shadow)
        by_segment.append(
            SegmentMonitoring(
                segment=name,
                decisions=len(live),
                challenge_or_above_share=ch,
                cooling_off_or_above_share=co,
                budget_challenge_or_above=b.challenge_or_above if b else None,
                budget_cooling_off_or_above=b.cooling_off_or_above if b else None,
                shadow_decisions=len(shadow),
                shadow_challenge_or_above_share=sh_ch,
                shadow_cooling_off_or_above_share=sh_co,
            )
        )

    overrides: Counter[str] = Counter()
    for r in final:
        fired = {c.value for c in r.applied_rules}
        if r.decision.override is not None:
            fired.add(r.decision.override.value)
        overrides.update(fired)

    scored = [r for r in final if r.fraud is not None]
    hist = [0] * N_BINS
    for r in scored:
        hist[_bin(r.decision.risk_score)] += 1

    latencies = [r.decision.latency_ms for r in records if r.event_type == DecisionEventType.DECISION]
    p50 = float(np.percentile(latencies, 50)) if latencies else None
    p99 = float(np.percentile(latencies, 99)) if latencies else None

    eff = effective_labels(labels, cutoff=now)
    # Эффективность и трение — только LIVE: в SHADOW платёж проходит при любом решении.
    eff_counts = {m: {"labeled": 0, "fraud": 0, "protected": 0, "intervened": 0} for m in DecisionMode}
    cal_pred: list[list[float]] = [[] for _ in range(N_BINS)]
    cal_pos: list[list[float]] = [[] for _ in range(N_BINS)]
    for r in final:
        lab = eff.get((SubjectType.PAYMENT, r.payment_id))
        if lab is None:
            continue
        cnt = eff_counts[r.decision.mode]
        cnt["labeled"] += 1
        if lab.label == PaymentLabel.FRAUD:
            cnt["fraud"] += 1
            cnt["protected"] += r.decision.decision.at_least(PA.COOLING_OFF)
        elif lab.label == PaymentLabel.HONEST:
            cnt["intervened"] += r.decision.decision.at_least(PA.CHALLENGE)
        if r.fraud is not None and lab.label in (PaymentLabel.FRAUD, PaymentLabel.HONEST):
            i = _bin(r.fraud.probability)
            cal_pred[i].append(r.fraud.probability)
            cal_pos[i].append(1.0 if lab.label == PaymentLabel.FRAUD else 0.0)
    calibration = [
        {
            "bin_lo": i / N_BINS,
            "bin_hi": (i + 1) / N_BINS,
            "mean_predicted": float(np.mean(cal_pred[i])),
            "fraction_positive": float(np.mean(cal_pos[i])),
            "count": float(len(cal_pred[i])),
        }
        for i in range(N_BINS)
        if cal_pred[i]
    ]

    times = [r.created_at for r in records]
    return MonitoringSummary(
        generated_at=now,
        decisions_total=len(final),
        period_from=min(times) if times else None,
        period_to=max(times) if times else None,
        by_action={a: by_action[a] for a in PA if by_action[a]},
        by_mode=dict(by_mode),
        by_segment=by_segment,
        holdout_count=sum(r.holdout for r in final),
        degraded_count=sum(r.degraded for r in final),
        override_counts=dict(sorted(overrides.items())),
        risk_score_histogram=hist,
        latency_p50_ms=p50,
        latency_p99_ms=p99,
        labeled_decisions=eff_counts[DecisionMode.LIVE]["labeled"],
        fraud_labeled=eff_counts[DecisionMode.LIVE]["fraud"],
        fraud_protected=eff_counts[DecisionMode.LIVE]["protected"],
        honest_intervened=eff_counts[DecisionMode.LIVE]["intervened"],
        shadow_labeled_decisions=eff_counts[DecisionMode.SHADOW]["labeled"],
        shadow_fraud_labeled=eff_counts[DecisionMode.SHADOW]["fraud"],
        shadow_fraud_protected=eff_counts[DecisionMode.SHADOW]["protected"],
        shadow_honest_intervened=eff_counts[DecisionMode.SHADOW]["intervened"],
        calibration=calibration,
        model_versions=sorted({r.decision.model_version for r in final}),
    )
