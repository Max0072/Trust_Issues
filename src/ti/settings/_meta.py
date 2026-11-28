"""Что каталог знает о настройках сверх контракта: раздел, единицы, пределы правки, связь с моделями,
как менять и когда действует. Тексты настроек конфигурации решений — только в ``description`` полей
контракта (ti.contracts.artifacts); здесь — тексты разделов и настроек вне DecisionConfig."""

from __future__ import annotations

from typing import Any

PATCH_ROUTE = {"method": "PATCH", "route": "/v1/settings/decision-config", "key": "admin"}
MODE_ROUTE = {"method": "PUT", "route": "/v1/settings/mode", "key": "admin"}
RETRAIN_ROUTE = {"method": "PUT", "route": "/v1/settings/retraining-policy", "key": "admin"}


def bi(ru: str, en: str) -> dict[str, str]:
    return {"ru": ru, "en": en}


MODE_SECTION = "service-mode"
"""Раздел каталога «режим сервиса» (GET /v1/settings/service-mode; сам режим меняется PUT /v1/settings/mode).
Не ``mode``: GET /v1/settings/mode — маршрут режима, раздел каталога с ним не совпадает."""

SECTIONS: list[dict[str, Any]] = [
    {"id": MODE_SECTION, "title": bi("Режим сервиса", "Service mode"),
     "summary": bi("Тестирование (SHADOW) или бой (LIVE): применяет ли банк решения.",
                   "Testing (SHADOW) or live (LIVE): whether the bank applies decisions.")},
    {"id": "budgets", "title": bi("Бюджеты трения", "Friction budgets"),
     "summary": bi("Сколько платежей без жалобы каждого сегмента можно беспокоить: допустимое трение для честных "
                   "плюс ожидаемая доля незаявленного мошенничества; из бюджетов подбираются пороги.",
                   "How many no-complaint payments per segment may be interrupted: friction allowed for honest "
                   "customers plus the expected unreported fraud share; thresholds are fitted from them.")},
    {"id": "segments", "title": bi("Сегменты и пороги", "Segments and thresholds"),
     "summary": bi("Группы платежей и лестница «оценка риска → действие» для каждой.",
                   "Payment groups and the 'risk score → action' ladder of each.")},
    {"id": "materiality", "title": bi("Существенность и исключения", "Materiality and exceptions"),
     "summary": bi("Мелкие платежи не строже WARN, кроме исключений; перевод себе.",
                   "Small payments capped at WARN unless an exception applies; own-account transfers.")},
    {"id": "watchlist", "title": bi("Watchlist", "Watchlist"),
     "summary": bi("Платежи получателям из списка подтверждённых дропов и внешних списков.",
                   "Payments to payees on the list of confirmed mules and external lists.")},
    {"id": "challenge", "title": bi("Вопросы клиенту", "Customer questions"),
     "summary": bi("Сценарии вопросов, тревожные ответы, срок ответа. Ответы только повышают решение.",
                   "Question flows, alarming answers, answer deadline. Answers only raise the decision.")},
    {"id": "pause", "title": bi("Пауза", "Pause"),
     "summary": bi("Сколько ждёт платёж на паузе и когда уведомлять доверенное лицо.",
                   "How long a paused payment waits and when to notify the trusted contact.")},
    {"id": "accounts", "title": bi("Счета-дропы (модель 3)", "Mule accounts (model 3)"),
     "summary": bi("Пороги алертов по счетам и ёмкость аналитиков.", "Account alert thresholds and analyst capacity.")},
    {"id": "holdout", "title": bi("Контрольная доля", "Holdout"),
     "summary": bi("Доля платежей без вмешательства модели — для честных меток.",
                   "Share of payments without model intervention — for unbiased labels.")},
    {"id": "retrain", "title": bi("Политика переобучения", "Retraining policy"),
     "summary": bi("Когда сервис сам запускает обучение; новая модель всё равно ждёт одобрения человеком.",
                   "When the service starts training by itself; a new model still waits for human approval.")},
    {"id": "service", "title": bi("Служебное (только чтение)", "Internal (read-only)"),
     "summary": bi("Версия, модели, отчёт подбора — меняются сервисом, не правкой.",
                   "Version, models, fit report — set by the service, not by editing.")},
]
SECTION_IDS = [s["id"] for s in SECTIONS]

FIELD_SECTION: dict[str, str] = {
    "DecisionConfig.mode": MODE_SECTION,
    "Budgets.challenge_or_above": "budgets",
    "Budgets.cooling_off_or_above": "budgets",
    "Budgets.hold_cases_per_day": "budgets",
    "Budgets.expected_unreported_fraud_share": "budgets",
    "Budgets.expected_unreported_fraud_source": "budgets",
    "ThresholdFitPolicy.min_challenge_score": "budgets",
    "ThresholdFitPolicy.min_cooling_off_score": "budgets",
    "ThresholdFitPolicy.min_hold_score": "budgets",
    "ThresholdFitPolicy.min_segment_payments": "budgets",
    "ThresholdFitPolicy.min_segment_fraud": "budgets",
    "SegmentPolicy.name": "segments",
    "SegmentMatch.customer_types": "segments",
    "SegmentMatch.protection_modes": "segments",
    "SegmentPolicy.thresholds": "segments",
    "SegmentPolicy.materiality_min_amount_eur": "materiality",
    "MaterialityExceptions.institution_types": "materiality",
    "MaterialityExceptions.foreign_payee": "materiality",
    "MaterialityExceptions.payee_mule_score_min": "materiality",
    "DecisionConfig.own_account_action": "materiality",
    "WatchlistRule.action": "watchlist",
    "WatchlistRule.established_payee_action": "watchlist",
    "ChallengePolicy.answers_can_lower": "challenge",
    "ChallengePolicy.expires_after_minutes": "challenge",
    "ChallengePolicy.alarming_answer_action": "challenge",
    "ChallengePolicy.flows": "challenge",
    "ChallengePolicy.scam_type_flows": "challenge",
    "ChallengePolicy.default_flow": "challenge",
    "SegmentPolicy.cooling_off_hours": "pause",
    "SegmentPolicy.notify_trusted_contact_from": "pause",
    "AccountPolicy.thresholds": "accounts",
    "AccountPolicy.alerts_per_day": "accounts",
    "AccountPolicy.dismissed_suppress_days": "accounts",
    "DecisionConfig.holdout_share": "holdout",
    "DecisionConfig.schema_version": "service",
    "DecisionConfig.version": "service",
    "DecisionConfig.created_at": "service",
    "DecisionConfig.status": "service",
    "DecisionConfig.models": "service",
    "DecisionConfig.based_on": "service",
    "DecisionConfig.fit_report": "service",
}

GROUP_SECTION: dict[str, str] = {
    "DecisionConfig.segments": "segments",
    "SegmentPolicy.match": "segments",
    "SegmentPolicy.budgets": "budgets",
    "DecisionConfig.threshold_fit": "budgets",
    "DecisionConfig.materiality_exceptions": "materiality",
    "DecisionConfig.watchlist": "watchlist",
    "DecisionConfig.challenge": "challenge",
    "DecisionConfig.account_policy": "accounts",
}
"""Поля-контейнеры: их описание — описание группы настроек в разделе."""

READ_ONLY = {
    "SegmentPolicy.name", "ChallengePolicy.answers_can_lower",
    "DecisionConfig.schema_version", "DecisionConfig.version", "DecisionConfig.created_at",
    "DecisionConfig.status", "DecisionConfig.models", "DecisionConfig.based_on", "DecisionConfig.fit_report",
}
VOLATILE = {
    "DecisionConfig.schema_version", "DecisionConfig.version", "DecisionConfig.created_at",
    "DecisionConfig.status", "DecisionConfig.based_on", "DecisionConfig.fit_report",
}
"""Не входят в разницу версий: их ставит сервис при каждой новой версии."""

UNITS: dict[str, str] = {
    "Budgets.challenge_or_above": "share",
    "Budgets.cooling_off_or_above": "share",
    "Budgets.hold_cases_per_day": "cases_per_day",
    "Budgets.expected_unreported_fraud_share": "share",
    "ThresholdFitPolicy.min_challenge_score": "score",
    "ThresholdFitPolicy.min_cooling_off_score": "score",
    "ThresholdFitPolicy.min_hold_score": "score",
    "Threshold.min": "score",
    "AccountThreshold.min": "score",
    "SegmentPolicy.thresholds": "score",
    "AccountPolicy.thresholds": "score",
    "SegmentPolicy.materiality_min_amount_eur": "EUR",
    "MaterialityExceptions.payee_mule_score_min": "score",
    "SegmentPolicy.cooling_off_hours": "hours",
    "ChallengePolicy.expires_after_minutes": "minutes",
    "AccountPolicy.alerts_per_day": "alerts_per_day",
    "AccountPolicy.dismissed_suppress_days": "days",
    "DecisionConfig.holdout_share": "share",
}

UNIT_GLOSSARY: dict[str, dict[str, str]] = {
    "share": bi("доля от 0 до 1: 0.02 = 2 %", "fraction 0 to 1: 0.02 = 2 %"),
    "score": bi("оценка модели от 0 до 1 (вероятность)", "model score 0 to 1 (probability)"),
    "EUR": bi("евро", "euros"),
    "hours": bi("часы", "hours"),
    "minutes": bi("минуты", "minutes"),
    "days": bi("дни", "days"),
    "cases_per_day": bi("кейсов в день", "cases per day"),
    "alerts_per_day": bi("алертов в день", "alerts per day"),
    "decisions": bi("решений", "decisions"),
    "labels": bi("меток", "labels"),
    "psi": bi("индекс стабильности распределения (PSI)", "population stability index (PSI)"),
}

LIMITS: dict[str, dict[str, float]] = {
    "Budgets.hold_cases_per_day": {"max": 100_000},
    "SegmentPolicy.materiality_min_amount_eur": {"min": 0, "max": 10_000_000},
    "SegmentPolicy.cooling_off_hours": {"min": 1, "max": 720},
    "MaterialityExceptions.payee_mule_score_min": {"min": 0, "max": 1},
    "ChallengePolicy.expires_after_minutes": {"min": 1, "max": 1440},
    "AccountPolicy.alerts_per_day": {"min": 0, "max": 100_000},
    "AccountPolicy.dismissed_suppress_days": {"min": 0, "max": 365},
}
"""Пределы правки через API сверх контракта (безопасные значения)."""

MODEL_DEPENDENCY: dict[str, str] = {
    "Budgets.challenge_or_above": "fraud",
    "Budgets.cooling_off_or_above": "fraud",
    "Budgets.hold_cases_per_day": "fraud",
    "Budgets.expected_unreported_fraud_share": "fraud",
    "SegmentPolicy.thresholds": "fraud",
    "ThresholdFitPolicy.min_challenge_score": "fraud",
    "ThresholdFitPolicy.min_cooling_off_score": "fraud",
    "ThresholdFitPolicy.min_hold_score": "fraud",
    "Threshold.min": "fraud",
    "Threshold.action": "fraud",
    "ChallengePolicy.scam_type_flows": "scam_type",
    "MaterialityExceptions.payee_mule_score_min": "mule",
    "AccountPolicy.thresholds": "mule",
    "AccountThreshold.min": "mule",
    "AccountThreshold.action": "mule",
    "AccountPolicy.alerts_per_day": "mule",
    "AccountPolicy.dismissed_suppress_days": "mule",
    "DecisionConfig.models": "fraud+scam_type+mule",
    "DecisionConfig.fit_report": "fraud",
}

_NOW = bi("Сразу: создаётся новая версия конфигурации, движок перезагружается, следующие платежи решаются по ней.",
          "Immediately: a new config version is created, the engine reloads, next payments use it.")
APPLIES: dict[str, dict[str, str]] = {
    "Budgets": bi("Сразу: пороги сегмента пересчитываются из бюджетов на истории модели fraud (как `ti thresholds "
                  "fit`), создаётся новая версия.",
                  "Immediately: segment thresholds are refitted from budgets on the fraud model history "
                  "(as `ti thresholds fit`), a new version is created."),
    "Budgets.expected_unreported_fraud_source": bi("Сразу: новая версия конфигурации; пометка, на пороги не влияет.",
                                                   "Immediately: a new config version; a note, thresholds unchanged."),
    "SegmentPolicy.thresholds": bi("Сразу; версия помечается как ручная. При выпуске новой модели пороги снова "
                                   "подбираются из бюджетов.",
                                   "Immediately; the version is flagged as manual. A new model release refits "
                                   "thresholds from budgets again."),
    "SegmentPolicy.cooling_off_hours": bi("Сразу для новых решений; уже стоящие паузы ведёт guard по прежнему сроку.",
                                          "Immediately for new decisions; existing pauses keep their deadline in guard."),
    "ChallengePolicy.expires_after_minutes": bi("Сразу для новых вопросов; уже заданные — по прежнему сроку.",
                                                "Immediately for new challenges; open ones keep their deadline."),
    "ThresholdFitPolicy": bi("При следующем подборе порогов (выпуск модели или правка бюджетов); текущие пороги "
                             "не меняются.",
                             "At the next threshold fit (model release or budget change); current thresholds "
                             "stay as they are."),
    "AccountPolicy": bi("Сразу для следующего пересчёта оценок счетов (при смене суток или перезагрузке).",
                        "Immediately for the next account rescoring (day change or reload)."),
}
DEFAULT_APPLIES = _NOW
READ_ONLY_APPLIES = bi("Только чтение: меняется сервисом (выпуск моделей, новая версия).",
                       "Read-only: set by the service (model release, new version).")


# --- настройки вне DecisionConfig ---------------------------------------------------------

SERVICE_MODE = {
    "title": bi("Режим сервиса", "Service mode"),
    "description": bi(
        "SHADOW — тестирование: решения считаются и пишутся в журнал, банк применяет ALLOW. LIVE — бой: банк "
        "применяет решение. Новая установка стартует в SHADOW; в LIVE нельзя, пока выпущенные модели не "
        "загружены (без них решения не принимаются вовсе: 503 not_ready).",
        "SHADOW — testing: decisions are computed and logged, the bank applies ALLOW. LIVE — the bank applies "
        "the decision. A new install starts in SHADOW; LIVE needs released models loaded (without them no "
        "decisions are made at all: 503 not_ready)."),
    "applies": bi("Сразу, для следующих платежей.", "Immediately, for next payments."),
}

RETRAIN_TEXTS: dict[str, dict[str, dict[str, str]]] = {
    "enabled": {"title": bi("Автозапуск обучения", "Auto training"), "description": bi(
        "Включено — при срабатывании условий сервис сам запускает обучение; выключено — проверка только пишется.",
        "On — the service starts training when a condition fires; off — the check is only recorded.")},
    "min_new_labels": {"title": bi("Новых меток для запуска", "New labels to trigger"), "description": bi(
        "Сколько новых меток с последнего обучения запускают обучение. Меньше — чаще обучение; больше — реже.",
        "How many new labels since the last training trigger training. Lower — more often; higher — less often.")},
    "max_feature_psi": {"title": bi("Допуск дрейфа признаков", "Feature drift tolerance"), "description": bi(
        "PSI хотя бы одного признака выше — запуск. Меньше — чувствительнее к изменениям данных.",
        "If any feature PSI exceeds this — trigger. Lower is more sensitive to data changes.")},
    "max_score_psi": {"title": bi("Допуск дрейфа оценок", "Score drift tolerance"), "description": bi(
        "PSI оценок модели fraud между окнами выше — запуск. Меньше — чувствительнее.",
        "If fraud score PSI between windows exceeds this — trigger. Lower is more sensitive.")},
    "min_drift_decisions": {"title": bi("Минимум решений для дрейфа", "Min decisions for drift"), "description": bi(
        "Меньше решений в окне — дрейф не оценивается.", "Fewer decisions in the window — drift is not assessed.")},
    "check_interval_minutes": {"title": bi("Интервал проверки", "Check interval"), "description": bi(
        "Проверка не чаще раза в этот интервал (при GET /v1/monitoring).",
        "The check runs at most once per interval (on GET /v1/monitoring).")},
    "window_days": {"title": bi("Окно дрейфа", "Drift window"), "description": bi(
        "Сколько последних дней решений сравнивается с обучением.", "How many recent days of decisions are compared.")},
}
RETRAIN_UNITS = {
    "min_new_labels": "labels", "max_feature_psi": "psi", "max_score_psi": "psi",
    "min_drift_decisions": "decisions", "check_interval_minutes": "minutes", "window_days": "days",
}
RETRAIN_APPLIES = bi("При следующей проверке мониторинга.", "At the next monitoring check.")
RETRAIN_COMING = bi("Появится вместе с маршрутом политики переобучения (ti.monitoring).",
                    "Will appear with the retraining policy route (ti.monitoring).")
