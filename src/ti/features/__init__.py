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

from ti.contracts import (
    FeatureTableManifest,
    OnlineStore,
    SubjectType,
)
from ti.features import offline as _offline
from ti.features import online as _online
from ti.features.offline import mule_grid_moment
from ti.features.online import RECORD_IMMEDIATELY, InMemoryOnlineStore, empty_online_store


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
    для каждого счёта, открытого к этому моменту (одна сетка для всех счетов); при заданном
    ``as_of`` — одна строка на каждый счёт на этот момент (для онлайн-оценки моделью 3 слой
    сборки передаёт ``mule_grid_moment(t)``: оценки онлайн и офлайн — по одной сетке).
    point_in_time_violations — число строк выборки моментов, признаки которых меняются при
    пересчёте только по строкам с known_at <= as_of (offline.count_pit_violations). Колонки: ACCOUNT_KEY_COLUMNS,
    feature_names(ACCOUNT), ACCOUNT_LABEL_COLUMNS (если with_labels), ACCOUNT_SIGNAL_COLUMNS
    (extra_columns: счётчик жалоб reported_fraud_count — не признак модели, только для mule.build_alerts).

    Метки: действующая на labels_cutoff (= period.to датасета) строка по субъекту
    (ti.contracts.effective_labels). Для счёта выведенная метка MULE (label_derived=True) —
    платёж с FRAUD на него или FRAUD_OTHER с него; из прямых и выведенных действует строка
    с самым поздним known_at (прямая MULE остаётся прямой). label_known_at — момент, с которого
    эта метка действует непрерывно до labels_cutoff.

    Пишет через ti.contracts.write_feature_table; feature_set_version = FEATURE_SET_VERSION.
    """
    return _offline.build_feature_table(dataset_dir, subject, out_root, as_of=as_of, with_labels=with_labels)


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
    ``debtor_account_id``. Нет снимка → NaN. Онлайн то же правило применяет
    InMemoryOnlineStore к истории оценок (load_mule_scores(scores, as_of)). Результат: та же схема, derived_from и
    mule_scores_from заполнены, новый feature_table_id.
    """
    return _offline.attach_mule_scores(payment_table_dir, scored_account_table_dir, out_root)


def build_online_store(
    dataset_dir: Path,
    *,
    iban_hash_key: bytes,
    as_of: datetime | None = None,
) -> OnlineStore:
    """Построить онлайн-хранилище из версии датасета на момент ``as_of`` (None — конец данных).

    Сессия запроса берётся из PaymentRequest.session; устройство — из devices по
    (request.device_id, customer_id); нет записи → признаки устройства NaN, snapshot.missing непуст.
    """
    return _online.build_online_store(dataset_dir, iban_hash_key=iban_hash_key, as_of=as_of)


__all__ = [
    "build_feature_table",
    "attach_mule_scores",
    "build_online_store",
    "empty_online_store",
    "mule_grid_moment",
    "InMemoryOnlineStore",
    "RECORD_IMMEDIATELY",
]
