"""Мониторинг (минимум): одна сводка по журналу решений и меткам.

Вход — записи журнала решений (артефакт 5) и метки (артефакт 6), прочитанные слоем сборки
через ti.contracts.read_decision_log / read_labels; конфигурация решений — для сравнения
с бюджетами. Выход — ti.contracts.MonitoringSummary.

Импортирует только ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from ti.contracts import DecisionConfig, DecisionRecord, LabelRow, MonitoringSummary
from ti.monitoring import _summary
from ti.monitoring._summary import final_records, label_delay_days


def summarize(
    records: Sequence[DecisionRecord],
    labels: Sequence[LabelRow] = (),
    config: DecisionConfig | None = None,
    *,
    now: datetime | None = None,
) -> MonitoringSummary:
    """Сводка: число решений по действию, режиму и сегменту (с бюджетами из ``config``),
    holdout и degraded, срабатывания правил (override), гистограмма risk_score (10 корзин),
    p50/p99 latency_ms, совпадение с метками (действующая метка по payment_id через
    ti.contracts.effective_labels): FRAUD с COOLING_OFF+ (защищён), HONEST с CHALLENGE+,
    калибровка по корзинам на размеченных. Записи CHALLENGE_ANSWERED заменяют решение
    своей DECISION-записи (по decision_id). Эффективность (fraud_protected, honest_intervened,
    labeled_decisions, fraud_labeled) и доли сегментов — только по LIVE; SHADOW (платёж не
    останавливался) — отдельно в полях shadow_*."""
    return _summary.summarize(records, labels, config, now=now)
