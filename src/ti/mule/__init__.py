"""Оценка счетов BoC моделью 3 и алерты для аналитика.

Вход — таблица признаков счетов (артефакт 2) и загруженная модель 3 (ti.contracts.ModelRunner,
слой сборки передаёт результат models.load_model). Выход — оценённая таблица счетов
(артефакт 2 с колонкой mule_score) и MuleAlert в ``data/mule/alerts.jsonl``.
Счета сам не ограничивает: только рекомендация (решает аналитик).

Импортирует только ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

from ti.contracts import (
    AccountAction,
    AccountPolicy,
    FeatureTableManifest,
    LabelRow,
    ModelRunner,
    MuleAlert,
)


def score_accounts(account_table_dir: Path, model: ModelRunner, out_root: Path) -> FeatureTableManifest:
    """Добавить ``mule_score`` (model.predict_frame → probability) к таблице счетов и записать
    новую таблицу в ``<out_root>/<ft_NNNN>/`` (extra_columns=["mule_score"],
    derived_from, mule_scores_from=model.version). Счета с действующей меткой MULE получают 1.0.
    feature_set_version таблицы и модели должны совпасть (ContractMismatch)."""
    raise NotImplementedError


def latest_scores(scored_table_dir: Path) -> dict[str, float]:
    """account_id → mule_score последнего снимка (для OnlineStore.load_mule_scores)."""
    raise NotImplementedError


def recommend_action(mule_score: float, policy: AccountPolicy) -> AccountAction | None:
    """Первая ступень AccountPolicy.thresholds с mule_score >= min; ниже всех → None."""
    raise NotImplementedError


def build_alerts(
    scored_table_dir: Path,
    policy: AccountPolicy,
    *,
    model: ModelRunner,
    existing: Sequence[MuleAlert] = (),
    labels: Sequence[LabelRow] = (),
    now: datetime | None = None,
) -> list[MuleAlert]:
    """Новые алерты по последнему снимку каждого счёта.

    Алерт создаётся при recommend_action >= HOLD_INBOUND (MONITOR — без алерта), не чаще
    policy.alerts_per_day (по убыванию mule_score), без дублей открытых алертов по счёту.
    Отклонённый алерт (DISMISSED или метка NOT_MULE) подавляет повторы на
    policy.dismissed_suppress_days, если нет новой жалобы. reasons — model.predict по строке;
    linked_victims — платежи с меткой FRAUD на этот счёт (из labels).
    """
    raise NotImplementedError


def read_alerts(path: Path) -> list[MuleAlert]:
    """Прочитать alerts.jsonl (нет файла → [])."""
    raise NotImplementedError


def append_alerts(path: Path, alerts: Sequence[MuleAlert]) -> int:
    """Дописать алерты в alerts.jsonl. Возвращает число записанных."""
    raise NotImplementedError
