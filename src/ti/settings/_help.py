"""Короткая справка по слою решений: порядок, что работает без моделей, типовые сценарии."""

from __future__ import annotations

from typing import Any

from ti.settings._meta import UNIT_GLOSSARY, bi

ORDER = [
    bi("Перевод на свой счёт → own_account_action (обычно ALLOW); модель не вызывается.",
       "Own-account transfer → own_account_action (usually ALLOW); no model call."),
    bi("Пороги: сегмент платежа и его лестница «оценка риска → действие» (подбираются из бюджетов).",
       "Thresholds: the payment's segment and its 'risk score → action' ladder (fitted from budgets)."),
    bi("Потолок существенности: ниже суммы сегмента — не строже WARN, кроме исключений (крипто/EMI, зарубеж, "
       "подозрительный получатель).",
       "Materiality cap: below the segment amount — at most WARN, unless an exception applies (crypto/EMI, "
       "foreign, suspicious payee)."),
    bi("Watchlist: получатель в списке → строжайшее из решения и действия watchlist (давнему получателю — мягче).",
       "Watchlist: payee on the list → the stricter of the decision and the watchlist action (milder for "
       "established payees)."),
    bi("Контрольная доля: для этих платежей действуют только свой счёт и watchlist, решение модели только пишется.",
       "Holdout: for these payments only own-account and watchlist apply; the model decision is only logged."),
    bi("Ответы клиента только повышают решение: тревожный ответ → alarming_answer_action (HOLD).",
       "Customer answers only raise the decision: an alarming answer → alarming_answer_action (HOLD)."),
]

WITHOUT_MODELS = {
    "works": [
        bi("перевод себе (own_account_action)", "own-account transfers (own_account_action)"),
        bi("watchlist (watchlist.*)", "watchlist (watchlist.*)"),
        bi("режим сервиса SHADOW/LIVE (LIVE только с выпущенными моделями)",
           "service mode SHADOW/LIVE (LIVE only with released models)"),
        bi("сценарий вопросов по умолчанию (challenge.default_flow), тревожные ответы, срок ответа",
           "default question flow (challenge.default_flow), alarming answers, answer deadline"),
        bi("длительность паузы для пауз от watchlist", "pause length for watchlist pauses"),
    ],
    "needs_models": [
        bi("бюджеты и пороги — модель fraud (без неё оценки риска нет)", "budgets and thresholds — fraud model"),
        bi("выбор сценария по типу схемы — модель scam_type", "flow by scam type — scam_type model"),
        bi("пороги счетов-дропов, исключение по mule_score — модель mule", "mule thresholds, mule_score exception — mule model"),
    ],
    "note": bi("Без выпущенных моделей сервис работает в режиме деградации: только жёсткие правила. Правка "
               "конфигурации (PATCH) требует выпуска: пороги привязаны к версиям моделей.",
               "Without released models the service runs degraded: hard rules only. Editing the config (PATCH) "
               "needs a release: thresholds are tied to model versions."),
}

SCENARIOS: list[dict[str, Any]] = [
    {"id": "fewer_pauses", "title": bi("Хочу меньше пауз", "I want fewer pauses"),
     "steps": bi("Уменьшите бюджет пауз — пороги пересчитаются сами; или сократите паузу; или поднимите порог "
                 "существенности. Сначала проверьте с dry_run=true.",
                 "Lower the pause budget — thresholds are refitted; or shorten the pause; or raise the materiality "
                 "floor. Check with dry_run=true first."),
     "settings": ["segments[*].budgets.cooling_off_or_above", "segments[*].cooling_off_hours",
                  "segments[*].materiality_min_amount_eur"]},
    {"id": "fewer_questions", "title": bi("Хочу меньше вопросов клиентам", "I want fewer questions"),
     "steps": bi("Уменьшите бюджет вопросов сегмента.", "Lower the segment's challenge budget."),
     "settings": ["segments[*].budgets.challenge_or_above"]},
    {"id": "stricter_new_payees", "title": bi("Хочу строже для новых получателей", "Stricter for new payees"),
     "steps": bi("Отдельной настройки «новый получатель» нет: новизна получателя — признак модели fraud, она уже "
                 "повышает оценку. Строже можно так: увеличить бюджет вопросов (больше вопросов при той же оценке), "
                 "снизить порог существенности (новые получатели часто получают мелкие «пробные» суммы), "
                 "понизить исключение по mule_score.",
                 "There is no 'new payee' setting: payee novelty is a fraud model feature and already raises the "
                 "score. To be stricter: raise the challenge budget, lower the materiality floor (new payees often "
                 "get small test amounts), lower the mule_score exception."),
     "settings": ["segments[*].budgets.challenge_or_above", "segments[*].materiality_min_amount_eur",
                  "materiality_exceptions.payee_mule_score_min"]},
    {"id": "analysts_overloaded", "title": bi("Аналитики не успевают", "Analysts are overloaded"),
     "steps": bi("Уменьшите кейсы HOLD в день и алерты по счетам в день.",
                 "Lower HOLD cases per day and mule alerts per day."),
     "settings": ["segments[*].budgets.hold_cases_per_day", "account_policy.alerts_per_day"]},
    {"id": "stricter_crypto", "title": bi("Строже к крипто и EMI", "Stricter on crypto and EMI"),
     "steps": bi("Проверьте, что типы есть в списке институтов без потолка.",
                 "Make sure the types are in the list of institutions without cap."),
     "settings": ["materiality_exceptions.institution_types"]},
    {"id": "better_labels", "title": bi("Нужны честные метки для оценки модели", "Unbiased labels for evaluation"),
     "steps": bi("Увеличьте контрольную долю (обычно 0.01–0.05).", "Raise the holdout share (usually 0.01–0.05)."),
     "settings": ["holdout_share"]},
    {"id": "try_safely", "title": bi("Попробовать без риска", "Try without risk"),
     "steps": bi("PATCH с dry_run=true покажет разницу и симуляцию на истории; режим SHADOW — решения без применения.",
                 "PATCH with dry_run=true shows the diff and a simulation on history; SHADOW mode computes "
                 "decisions without applying them."),
     "settings": ["service.mode", "mode"]},
    {"id": "undo", "title": bi("Откатить правку", "Undo a change"),
     "steps": bi("GET /v1/decision-config/versions — история; POST /v1/decision-config/versions/{version}/activate — "
                 "вернуть прежнюю.",
                 "GET /v1/decision-config/versions — history; POST /v1/decision-config/versions/{version}/activate — "
                 "restore a previous one."),
     "settings": []},
]

PATCH_FORMAT = {
    "route": "PATCH /v1/decision-config[?dry_run=true]",
    "key": "admin",
    "body": {"comment": "зачем меняем (обязательно)",
             "changes": [{"path": "segments[retail_payment].materiality_min_amount_eur", "value": 1500}],
             "base_version": "необязательно: dc-NNNN, на которой основана правка (иначе 409)",
             "actor": "необязательно: кто меняет (или заголовок X-Actor)"},
    "description": bi(
        "Список изменений {path, value} по путям каталога; segments[*] — во всех сегментах. Значение заменяет "
        "настройку целиком (списки и словари — целиком). Все изменения проверяются вместе: ошибка → 422 со "
        "списком {path, message, allowed}. Результат — новая версия dc-NNNN, прежние не меняются. Бюджеты → "
        "пороги сегмента пересчитываются; ручная правка порогов помечается. dry_run=true — ничего не сохраняет, "
        "возвращает разницу и симуляцию на истории.",
        "A list of {path, value} changes using catalog paths; segments[*] means every segment. The value replaces "
        "the setting as a whole (lists and dicts too). All changes are validated together: error → 422 with "
        "{path, message, allowed}. The result is a new version dc-NNNN; old ones stay. Budgets → segment "
        "thresholds are refitted; manual threshold edits are flagged. dry_run=true saves nothing and returns "
        "the diff and a simulation on history."),
}


def help_text() -> dict[str, Any]:
    return {
        "order": ORDER,
        "without_models": WITHOUT_MODELS,
        "scenarios": SCENARIOS,
        "units": UNIT_GLOSSARY,
        "patch": PATCH_FORMAT,
        "routes": {
            "catalog": "GET /v1/settings (read)",
            "section": "GET /v1/settings/{section} (read)",
            "edit": "PATCH /v1/decision-config (admin)",
            "versions": "GET /v1/decision-config/versions (read)",
            "activate": "POST /v1/decision-config/versions/{version}/activate (admin)",
            "mode": "PUT /v1/mode (admin)",
            "retrain_policy": "PUT /v1/monitoring/policy (admin)",
        },
    }
