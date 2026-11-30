"""Обучение трёх моделей (порядок 3 → 1 → 2), автопроверки, отчёт.

Вход — таблицы признаков (артефакт 2). Выход — пакеты моделей (артефакт 3) в заданной
папке: ``model.cbm`` (CatBoost), ``manifest.json`` (ModelPackageManifest), ``report.json``
(TrainingReport). Оценка модели — сырая вероятность CatBoost (Logloss → сигмоида, MultiClass →
softmax): решения зависят только от порядка оценок (пороги из бюджетов), отдельного шага
пост-обработки вероятностей нет.
Порядок вызовов и подстановку mule_score выполняет слой сборки:

1. train_mule(таблица счетов) и mule_oof_scores(таблица счетов) → оценённая таблица счетов;
2. features.attach_mule_scores(таблица платежей, оценённая таблица) → таблица платежей с mule;
3. train_fraud(таблица платежей с mule);
4. train_scam_type(та же таблица).

Общие правила: CatBoost; категориальные — ``categorical_features`` манифеста таблицы,
null → ti.contracts.CAT_MISSING; пропуски чисел — NaN; вес примера 1; классы не
балансируются; разбиение по времени (as_of) на train/valid/test по params.split_fractions;
метки моложе labels_cutoff − maturation_days исключаются; модель 3 делится по счетам
(group_overlap — блокирующая проверка), её цель 1 — снимки дропа не раньше label_event_time
(более ранние исключены); valid — для early stopping. Таблица с point_in_time_violations > 0 → ContractMismatch
(«признак из будущего» — запуск останавливается).

Проверки в report.checks (blocking=True — одобрить нельзя): log_loss_not_worse и
pr_auc_not_worse (против ``champion_package_dir``, если задан), future_feature, group_overlap (модель 3);
dominant_feature (blocking=False), leakage_without_feature для payee_mule_score,
sender_mule_score, bank_fraud_score (модель 1; blocking=False). Кривая «предсказано против
фактического» и ECE на test пишутся в report.reliability_curve / reliability_error как справка.

Ход обучения: необязательный ``progress`` (ti.contracts.FitProgressCallback) получает итерации
CatBoost «N из M» (фазы ``fit``, ``oof k/n``, ``without:<признак>``); модуль сам ничего не пишет.

Импортирует только ti.contracts.
"""

from __future__ import annotations

from pathlib import Path

from ti.contracts import FeatureTableManifest, FitProgressCallback, ModelName, ModelPackageManifest, TrainingParams
from ti.training._core import train_package as _train_package
from ti.training._data import TrainingDataError
from ti.training._oof import mule_oof as _mule_oof
from ti.training._score import evaluate_scores

__all__ = [
    "TrainingDataError", "evaluate_scores", "mule_oof_scores", "train_fraud", "train_mule", "train_scam_type",
]


def train_mule(
    account_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    """Модель 3 (mule, BINARY): цель MULE=1 (снимки с as_of ≥ label_event_time), NOT_MULE=0 по
    колонке ``label``; строки без метки и снимки дропа до начала активности не используются. Пишет пакет в ``package_dir``; ``version`` — «mule-NNNN» (выдаёт registry)."""
    return _train_package(
        account_table_dir, package_dir, name=ModelName.MULE, version=version, training_run_id=training_run_id,
        params=params, champion_package_dir=champion_package_dir, progress=progress,
    )


def mule_oof_scores(
    account_table_dir: Path,
    out_root: Path,
    *,
    params: TrainingParams | None = None,
    progress: FitProgressCallback | None = None,
) -> FeatureTableManifest:
    """Out-of-fold по времени mule_score для каждой строки таблицы счетов.

    Период делится на ``params.oof_folds`` + 1 частей по as_of; для части k скор считает
    модель 3, обученная только на частях < k (сырая вероятность). Первая часть — NaN.
    Пишет таблицу счетов с дополнительной колонкой ``mule_score`` (extra_columns) в
    ``<out_root>/<ft_NNNN>/``; derived_from = исходная таблица.
    """
    return _mule_oof(account_table_dir, out_root, params, progress)


def train_fraud(
    payment_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    """Модель 1 (fraud, BINARY): FRAUD=1 (и PROBABLE_FRAUD при params.include_probable_fraud),
    HONEST=0, остальные метки не используются. Таблица должна иметь mule_scores_from
    (после attach_mule_scores), иначе ContractMismatch."""
    return _train_package(
        payment_table_dir, package_dir, name=ModelName.FRAUD, version=version, training_run_id=training_run_id,
        params=params, champion_package_dir=champion_package_dir, progress=progress,
    )


def train_scam_type(
    payment_table_dir: Path,
    package_dir: Path,
    *,
    version: str,
    training_run_id: str | None = None,
    params: TrainingParams | None = None,
    champion_package_dir: Path | None = None,
    progress: FitProgressCallback | None = None,
) -> ModelPackageManifest:
    """Модель 2 (scam_type, MULTICLASS): только строки с label=FRAUD и заданным scam_type;
    классы = все значения ScamType (classes манифеста в порядке ScamType). Класса нет
    в train → CatBoost даёт ему вероятность 0 (top_class его не бывает), в отчёте notes; ожидаемое
    сообщение CatBoost об этом в stderr не печатается."""
    return _train_package(
        payment_table_dir, package_dir, name=ModelName.SCAM_TYPE, version=version,
        training_run_id=training_run_id, params=params, champion_package_dir=champion_package_dir, progress=progress,
    )
