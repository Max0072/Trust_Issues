"""Обучение трёх моделей (порядок 3 → 1 → 2), калибровка, автопроверки, отчёт.

Вход — таблицы признаков (артефакт 2). Выход — пакеты моделей (артефакт 3) в заданной
папке: ``model.cbm`` (CatBoost), ``calibrator.json`` (ti.contracts.Calibrator),
``manifest.json`` (ModelPackageManifest), ``report.json`` (TrainingReport).
Порядок вызовов и подстановку mule_score выполняет слой сборки:

1. train_mule(таблица счетов) и mule_oof_scores(таблица счетов) → оценённая таблица счетов;
2. features.attach_mule_scores(таблица платежей, оценённая таблица) → таблица платежей с mule;
3. train_fraud(таблица платежей с mule);
4. train_scam_type(та же таблица).

Общие правила: CatBoost; категориальные — ``categorical_features`` манифеста таблицы,
null → ti.contracts.CAT_MISSING; пропуски чисел — NaN; вес примера 1; классы не
балансируются; разбиение по времени (as_of) на train/valid/test по params.split_fractions;
метки моложе labels_cutoff − maturation_days исключаются; калибровка на valid (isotonic,
при малом valid — Platt). Таблица с point_in_time_violations > 0 → ContractMismatch
(«признак из будущего» — запуск останавливается).

Проверки в report.checks (blocking=True — одобрить нельзя): log_loss_not_worse и
pr_auc_not_worse (против ``champion_package_dir``, если задан), calibration;
dominant_feature (blocking=False), leakage_without_feature для payee_mule_score,
sender_mule_score, bank_fraud_score (модель 1; blocking=False).

Импортирует только ti.contracts.
"""

from __future__ import annotations

from pathlib import Path

from ti.contracts import FeatureTableManifest, ModelPackageManifest, TrainingParams


def train_mule(
    account_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
) -> ModelPackageManifest:
    """Модель 3 (mule, BINARY): цель MULE=1, NOT_MULE=0 по колонке ``label``; строки без метки
    не используются. Пишет пакет в ``package_dir``; ``version`` — «mule-NNNN» (выдаёт registry)."""
    raise NotImplementedError


def mule_oof_scores(
    account_table_dir: Path,
    out_root: Path,
    *,
    params: TrainingParams | None = None,
) -> FeatureTableManifest:
    """Out-of-fold по времени mule_score для каждой строки таблицы счетов.

    Период делится на ``params.oof_folds`` + 1 частей по as_of; для части k скор считает
    модель 3, обученная только на частях < k (с той же калибровкой). Первая часть — NaN.
    Пишет таблицу счетов с дополнительной колонкой ``mule_score`` (extra_columns) в
    ``<out_root>/<ft_NNNN>/``; derived_from = исходная таблица.
    """
    raise NotImplementedError


def train_fraud(
    payment_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
) -> ModelPackageManifest:
    """Модель 1 (fraud, BINARY): FRAUD=1 (и PROBABLE_FRAUD при params.include_probable_fraud),
    HONEST=0, остальные метки не используются. Таблица должна иметь mule_scores_from
    (после attach_mule_scores), иначе ContractMismatch."""
    raise NotImplementedError


def train_scam_type(
    payment_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
) -> ModelPackageManifest:
    """Модель 2 (scam_type, MULTICLASS): только строки с label=FRAUD и заданным scam_type;
    классы = все значения ScamType (classes манифеста в порядке ScamType). Класса нет
    в данных → вероятность 0 после калибровки, в отчёте notes."""
    raise NotImplementedError
