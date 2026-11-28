"""Признаки на момент события (DuckDB по Parquet версии датасета) и онлайн-снимки.

Владеет: ``data/features/``. Определения признаков — по реестру ti.contracts.PAYMENT_FEATURES /
ACCOUNT_FEATURES (имена, типы, порядок); смысл каждого признака — в FeatureSpec.description
и docs/spec/models-and-features.md. Один и тот же код считает офлайн-таблицу и онлайн-снимок.

Правила:

* в расчёт идут только строки с ``known_at <= as_of`` (для платежа as_of = requested_at);
  нарушения считаются в FeatureTableManifest.point_in_time_violations (должно быть 0);
* признака нет в данных → NaN (bool/number) или null (category), не 0 и не заглушка;
* текущий платёж в свою же историю не входит (кроме *_24h «включая текущий»);
* payee_mule_score / sender_mule_score в build_feature_table — NaN: их подставляет attach_mule_scores.

Импортирует только ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence

from ti.contracts import (
    Decision,
    FeatureTableManifest,
    LabelRow,
    OnlineSnapshot,
    OnlineStore,
    PaymentRequest,
    SubjectType,
)


def build_feature_table(
    dataset_dir: Path,
    subject: SubjectType,
    out_root: Path,
    *,
    as_of: datetime | None = None,
    with_labels: bool = True,
) -> FeatureTableManifest:
    """Посчитать таблицу признаков (артефакт 2) и записать в ``<out_root>/<ft_NNNN>/``.

    PAYMENT: строка на каждый платёж из ``payments`` (as_of = requested_at). Колонки:
    PAYMENT_KEY_COLUMNS, fact_columns() (факты PaymentFacts на момент платежа),
    feature_names(PAYMENT), PAYMENT_LABEL_COLUMNS (если with_labels).

    ACCOUNT: только счета BoC. При ``as_of=None`` — снимки на 00:00 UTC каждого дня периода
    для счетов с проводками за предыдущие 48 ч; при заданном ``as_of`` — одна строка на
    каждый счёт на этот момент (для онлайн-оценки моделью 3). Колонки: ACCOUNT_KEY_COLUMNS,
    feature_names(ACCOUNT), ACCOUNT_LABEL_COLUMNS (если with_labels).

    Метки: действующая на labels_cutoff (= period.to датасета) строка по субъекту
    (ti.contracts.effective_labels). Для счёта без прямой метки: MULE с label_derived=True,
    если на него приходил платёж с FRAUD или с него уходил платёж с FRAUD_OTHER.

    Пишет через ti.contracts.write_feature_table; feature_set_version = FEATURE_SET_VERSION.
    """
    raise NotImplementedError


def attach_mule_scores(
    payment_table_dir: Path,
    scored_account_table_dir: Path,
    out_root: Path,
) -> FeatureTableManifest:
    """Подставить mule_score модели 3 в таблицу признаков платежей; записать новую таблицу.

    ``scored_account_table_dir`` — таблица счетов с колонкой ``mule_score``
    (training.mule_oof_scores для обучения, mule.score_accounts для работы).
    payee_mule_score = максимум mule_score счёта ``payee_account_id`` среди снимков
    с as_of в (payment.as_of - 24 ч, payment.as_of]; sender_mule_score — то же для
    ``debtor_account_id``. Нет снимка → NaN. Результат: та же схема, derived_from и
    mule_scores_from заполнены, новый feature_table_id.
    """
    raise NotImplementedError


class InMemoryOnlineStore:
    """Реализация ti.contracts.OnlineStore в памяти процесса.

    Строится из версии датасета (все строки с known_at <= as_of), затем обновляется
    каждым решением (record_decision), метками (add_labels) и оценками модели 3
    (load_mule_scores). Хранит профили клиентов, статистику получателей (по iban_hash),
    устройства, сессии, watchlist (iban_hash счетов с действующей меткой MULE).

    Входящий creditor_iban хешируется тем же ключом, что и при commit
    (сверка через DatasetManifest.iban_key_fingerprint, иначе ContractMismatch).
    Признаки snapshot() должны совпадать с build_feature_table на том же моменте.
    Не потокобезопасен сам по себе: слой сборки сериализует вызовы.
    """

    feature_set_version: str

    def __init__(self) -> None:
        raise NotImplementedError

    def snapshot(self, request: PaymentRequest) -> OnlineSnapshot:
        raise NotImplementedError

    def record_decision(self, request: PaymentRequest, decision: Decision) -> None:
        raise NotImplementedError

    def load_mule_scores(self, scores: Mapping[str, float]) -> None:
        raise NotImplementedError

    def add_labels(self, labels: Sequence[LabelRow]) -> None:
        raise NotImplementedError


def build_online_store(
    dataset_dir: Path,
    *,
    iban_hash_key: bytes,
    as_of: datetime | None = None,
) -> OnlineStore:
    """Построить онлайн-хранилище из версии датасета на момент ``as_of`` (None — конец данных).

    Сессия запроса берётся из PaymentRequest.session; устройство — из devices по
    (request.device_id, customer_id); нет записи → признаки устройства NaN, snapshot.degraded=True.
    """
    raise NotImplementedError
