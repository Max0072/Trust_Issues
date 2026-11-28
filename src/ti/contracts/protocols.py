"""Интерфейсы, через которые слой сборки связывает модули: путь решения и обратные вызовы хода
долгих операций (обучение, commit датасета).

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
from ti.contracts.service import CommitProgress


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
        """Вероятность модели (сырой выход CatBoost) и три главные причины (TreeSHAP → коды причин)."""
        ...

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Пакетная оценка без причин. Индекс сохраняется.

        BINARY: одна колонка ``probability``. MULTICLASS: ``proba_<class>`` на класс и ``top_class``.
        """
        ...


@runtime_checkable
class OnlineStore(Protocol):
    """Онлайн-признаки для /v1/serving/decisions. В v1 — в памяти процесса; позже Redis за тем же интерфейсом."""

    feature_set_version: str

    def snapshot(self, request: PaymentRequest) -> OnlineSnapshot:
        """Признаки и факты платежа на момент request.requested_at (только known_at <= requested_at)."""
        ...

    def record_decision(self, request: PaymentRequest, decision: Decision) -> None:
        """Обновить состояние после решения (поручение входит в историю получателя/клиента)."""
        ...

    def confirm_execution(
        self, payment_id: str, executed_at: datetime | None = None, request: PaymentRequest | None = None
    ) -> bool:
        """Остановленный платёж исполнен: входит в историю с known_at = executed_at.
        ``request`` — запрос из журнала, если ожидание не пережило перезагрузку. False — уже в истории."""
        ...

    def cancel_payment(self, payment_id: str) -> bool:
        """Платёж не исполнен: снять ожидание или исключить из истории. False — не ожидал и не был в ней."""
        ...

    def load_mule_scores(self, scores: Mapping[str, float], as_of: datetime | None = None) -> None:
        """account_id → mule_score (выход mule.score_accounts) на момент снимка счетов ``as_of``.

        Источник payee/sender_mule_score: максимум оценок счёта с as_of в (t − 24 ч, t].
        """
        ...

    def add_labels(self, labels: Sequence[LabelRow]) -> None:
        """Новые метки: watchlist (MULE), reported_fraud и т.п. Только с known_at <= текущего момента запроса."""
        ...


# ---------------------------------------------------------------------------
# Ход долгих операций: модуль сообщает, слой сборки пишет в хранилище
# ---------------------------------------------------------------------------


@runtime_checkable
class FitProgressCallback(Protocol):
    """Итерации CatBoost (ti.training). Вызывается из потока обучения после каждой итерации, поэтому
    должен быть дешёвым (запись в хранилище — с ограничением частоты на стороне слоя сборки).
    Исключение внутри вызова обучение не прерывает."""

    def __call__(self, phase: str, iteration: int, iterations: int) -> None:
        """``phase``: fit | oof k/n | without:<признак>; ``iteration`` — с 1, ``iterations`` — верхняя граница."""
        ...


@runtime_checkable
class CommitProgressCallback(Protocol):
    """Ход проверки загрузки (ti.datasets). Исключение внутри вызова commit не прерывает."""

    def __call__(self, progress: CommitProgress) -> None: ...
