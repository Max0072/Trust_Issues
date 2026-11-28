"""Слой решений: вероятность → действие, подбор порогов из бюджетов, контрольные случаи.

Не обучается. Вход — оценки моделей (Prediction), факты платежа (PaymentFacts),
конфигурация решений (артефакт 4). Выход — запись журнала решений (артефакт 5) с Decision;
при подборе — черновик конфигурации решений.

Порядок для платежа (models-and-features.md, «Слой решений»):

1. facts.is_own_account → config.own_account_action (ALLOW), override=OWN_ACCOUNT, модель не нужна;
2. сегмент = первый SegmentPolicy, чей match содержит (customer_type, protection_mode);
   действие по порогам = первый Threshold с risk_score >= min;
3. потолок существенности: amount_eur < materiality_min_amount_eur → не выше WARN, кроме
   MaterialityExceptions (институт CRYPTO_VASP/EMI, зарубежный получатель, payee_mule_score >= порога);
4. watchlist: payee_on_watchlist → HOLD при любой сумме; если payee_established и payee_is_internal и
   сумма ниже порога существенности → COOLING_OFF; итог = максимум из п. 2–3 и правила;
5. holdout (is_holdout): исполняются только п. 1 и 4, решение модели пишется в model_action;
6. режим: SHADOW, если config.mode=SHADOW или request.mode=SHADOW.

Decision.action: type = decision; flow_id = challenge.scam_type_flows[top_class модели 2]
(или default_flow) для CHALLENGE и выше; cooling_off_hours сегмента для COOLING_OFF и выше;
notify_trusted_contact = has_trusted_contact и decision >= notify_trusted_contact_from.

Импортирует только ti.contracts.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd

from ti.contracts import (
    ChallengeAnswer,
    ControlCase,
    ControlCaseResult,
    DecisionConfig,
    DecisionRecord,
    ModelVersions,
    OnlineSnapshot,
    PaymentAction,
    PaymentFacts,
    PaymentRequest,
    Prediction,
    SegmentPolicy,
    ThresholdFitReport,
)
from ti.decision import _decide, _defaults, _fit, _rules
from ti.decision._decide import log_decision
from ti.decision._fit import SegmentSimulation, simulate_detailed


def default_config(models: ModelVersions, *, version: str, created_at: datetime | None = None) -> DecisionConfig:
    """Стартовая конфигурация (system-design.md, YAML decision_config): сегменты
    retail_enhanced (ENHANCED, пауза 48 ч), sme_payment (SME, CORPORATE; существенность 5000),
    retail_payment (RETAIL STANDARD; 1000); бюджеты из примера; пороги из примера (до подбора);
    holdout_share 0.01; сценарии вопросов challenge.flows; account_policy с лестницей
    MONITOR/HOLD_INBOUND/RESTRICT_OUTBOUND/FREEZE_AND_REPORT. status=DRAFT."""
    return _defaults.default_config(models, version=version, created_at=created_at)


def select_segment(config: DecisionConfig, facts: PaymentFacts) -> SegmentPolicy:
    """Первый сегмент, подходящий по customer_type и protection_mode. Нет такого → ValueError."""
    return _rules.select_segment(config, facts)


def threshold_action(segment: SegmentPolicy, risk_score: float) -> PaymentAction:
    """Действие по порогам сегмента."""
    return _rules.threshold_action(segment, risk_score)


def is_holdout(payment_id: str, holdout_share: float) -> bool:
    """Детерминированный выбор holdout: sha256(payment_id) → [0, 1) < holdout_share."""
    return _rules.is_holdout(payment_id, holdout_share)


def decide(
    request: PaymentRequest,
    snapshot: OnlineSnapshot,
    fraud: Prediction | None,
    scam_type: Prediction | None,
    config: DecisionConfig,
    *,
    decision_id: str | None = None,
    now: datetime | None = None,
) -> DecisionRecord:
    """Решение по платежу и запись для журнала.

    ``fraud`` может быть None только при snapshot.facts.is_own_account (иначе ValueError): решений
    без модели 1 («только правила на фактах») нет. ``DecisionRecord.degraded`` = непустой ``snapshot.missing``.
    Версии ``fraud.model_version``/``scam_type.model_version`` должны совпасть с config.models
    (иначе ContractMismatch). risk_score = fraud.probability (0.0 без модели).
    reasons = fraud.reasons; при watchlist первой идёт Reason(PAYEE_ON_WATCHLIST, 1.0).
    scam_type_guess = top_class модели 2 (UNKNOWN без неё). model_version =
    format_model_version(config.models, config.version). latency_ms = 0 (ставит слой сборки).
    ``decision_id`` по умолчанию ``dec_<uuid4 hex[:16]>``; ``now`` — created_at записи.
    """
    return _decide.decide(request, snapshot, fraud, scam_type, config, decision_id=decision_id, now=now)


def apply_challenge_answers(
    record: DecisionRecord,
    answers: Sequence[ChallengeAnswer],
    config: DecisionConfig,
    *,
    now: datetime | None = None,
) -> DecisionRecord:
    """Ответы на вопросы только повышают решение: тревожный ответ (AnswerOption.alarming) →
    challenge.alarming_answer_action (HOLD), override=CUSTOMER_ANSWER. Возвращает новую запись
    журнала с event_type=CHALLENGE_ANSWERED и тем же decision_id. Неизвестный question_id или
    ответ → ValueError."""
    return _decide.apply_challenge_answers(record, answers, config, now=now)


def fit_thresholds(
    payment_table_dir: Path,
    fraud_scores: pd.DataFrame,
    base_config: DecisionConfig,
    *,
    models: ModelVersions,
    version: str,
    now: datetime | None = None,
) -> DecisionConfig:
    """Подобрать пороги каждого сегмента из бюджетов трения; вернуть черновик (status=DRAFT).

    ``payment_table_dir`` — таблица признаков платежей (колонки fact_*, label, as_of);
    ``fraud_scores`` — models.score_feature_table: payment_id + probability.
    Используются платежи без жалобы — label=HONEST (база бюджетов) и FRAUD (спасённые EUR в отчёте) из
    последней трети периода по as_of. Доли считаются по итоговым решениям — после правил
    (свой счёт, существенность, watchlist). Доля CHALLENGE+ у платежей без жалобы ≤ challenge_or_above +
    expected_unreported_fraud_share, COOLING_OFF+ ≤ cooling_off_or_above + expected_unreported_fraud_share
    (не больше 1), HOLD в день ≤ hold_cases_per_day (без поправки);
    WARN-порог = половина самого мягкого останавливающего порога (обычно CHALLENGE). Результат:
    base_config с новыми thresholds, models, version, based_on=base_config.version, fit_report.

    Порог уровня = max(наименьший порог в бюджете — строго выше связки оценок на границе,
    нижняя граница config.threshold_fit.min_<уровень>_score) и строго выше порога более мягкого
    назначенного действия; иначе действие в сегменте не назначается (basis=not_separable) с
    предупреждением — кроме HOLD: он ставится строго выше предыдущего (basis=above_cooling_off). Сегмент меньше threshold_fit.min_segment_payments платежей или
    min_segment_fraud FRAUD подбирается на платежах сегментов того же типа клиента, затем всех
    сегментов (со своими бюджетами и правилами), с предупреждением; нет честных платежей и там —
    пороги base_config. Откуда каждый порог — fit_report.segments[].threshold_source,
    fitted_on, levels.
    Если бюджет на истории недостижим ни при каком пороге (например, у честных платежей оценка
    ровно 1.0 или правила на фактах сами превышают бюджет), действие не назначается, а бюджет
    пишется в fit_report.segments[].unreachable_budgets и fit_report.warnings.
    """
    return _fit.fit_thresholds(payment_table_dir, fraud_scores, base_config, models=models, version=version, now=now)


def simulate(payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig) -> ThresholdFitReport:
    """POST /v1/settings/decision-config/simulate: прогнать конфигурацию на истории без подбора —
    доли вмешательств по сегментам, HOLD в день, спасённые EUR; превышенные бюджеты —
    в unreachable_budgets и warnings. Откуда пороги — из config.fit_report, если пороги сегмента
    с подбора не меняли, иначе threshold_source=config; в warnings — совпадающие пороги, пороги
    ниже нижних границ threshold_fit и сегменты, которые подбор взял бы из общего подбора."""
    return _fit.simulate(payment_table_dir, fraud_scores, config)


def check_control_case(
    case: ControlCase, record: DecisionRecord, config: DecisionConfig | None = None
) -> ControlCaseResult:
    """Сравнить решение с ожиданием контрольного случая (ControlCase.check). С ``config``
    результат показывает порог сегмента на границе ожидания (ControlCaseResult.threshold)."""
    return _decide.check_control_case(case, record, config)
