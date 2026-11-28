"""Интерфейсы, через которые слой сборки связывает модули на пути решения.

Реализации живут в модулях (models.CatBoostModelRunner, features.InMemoryOnlineStore),
а decision, mule, cli и api знают только эти протоколы.
"""

from __future__ import annotations

from datetime import datetime
from typing import Mapping, Protocol, Sequence, runtime_checkable

import pandas as pd

from ti.contracts.artifacts import LabelRow
from ti.contracts.decision_api import Decision, FeatureVector, OnlineSnapshot, PaymentRequest, Prediction
from ti.contracts.enums import ModelName, ModelTask


@runtime_checkable
class ModelRunner(Protocol):
    """Загруженный пакет модели. Чистая функция от вектора признаков: без сети и базы."""

    name: ModelName
    version: str
    task: ModelTask
    feature_set_version: str
    features: list[str]
    classes: list[str]

    def predict(self, x: FeatureVector) -> Prediction:
        """Калиброванная вероятность и три главные причины (TreeSHAP → коды причин)."""
        ...

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Пакетная оценка без причин. Индекс сохраняется.

        BINARY: одна колонка ``probability``. MULTICLASS: ``proba_<class>`` на класс и ``top_class``.
        """
        ...


@runtime_checkable
class OnlineStore(Protocol):
    """Онлайн-признаки для /v1/decision. В v1 — в памяти процесса; позже Redis за тем же интерфейсом."""

    feature_set_version: str

    def snapshot(self, request: PaymentRequest) -> OnlineSnapshot:
        """Признаки и факты платежа на момент request.requested_at (только known_at <= requested_at)."""
        ...

    def record_decision(self, request: PaymentRequest, decision: Decision) -> None:
        """Обновить состояние после решения (поручение входит в историю получателя/клиента)."""
        ...

    def load_mule_scores(self, scores: Mapping[str, float], as_of: datetime | None = None) -> None:
        """account_id → mule_score (выход mule.score_accounts) на момент снимка счетов ``as_of``.

        Источник payee/sender_mule_score: максимум оценок счёта с as_of в (t − 24 ч, t].
        """
        ...

    def add_labels(self, labels: Sequence[LabelRow]) -> None:
        """Новые метки: watchlist (MULE), reported_fraud и т.п. Только с known_at <= текущего момента запроса."""
        ...
