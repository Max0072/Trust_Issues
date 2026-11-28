"""Генератор синтетики в формате контракта загрузки (upload-форма сущностей).

ОТЛОЖЕН решением владельца: в этой версии только заглушка, ``generate`` бросает
NotImplementedError. Данные приходят через загрузку (``ti bootstrap``, ``POST /v1/training/datasets`` и ``/v1/serving/datasets``).

Пишет в ``out_dir`` по файлу на сущность (``<entity>.parquet``, upload-схема из
ti.contracts.entities, IBAN открытым текстом — хеширует datasets при commit) и
``control_cases.json`` (ti.contracts.ControlCaseSet) с тремя контрольными случаями BUILD.md.

Детерминирован: одинаковые аргументы → побайтно одинаковые данные. Персонажи демо
используют идентификаторы ti.contracts.DEMO_PERSONAS.

Импортирует только ti.contracts.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ti.contracts import GenerationSummary

EVAL_END_DEFAULT = datetime(2026, 11, 27, 0, 0, tzinfo=timezone.utc)
"""Конец окна оценки (data-spec.md): история 180 дней + окно оценки 45 дней до этой даты."""


def generate(
    out_dir: Path,
    *,
    customers: int = 2000,
    seed: int = 42,
    history_days: int = 180,
    eval_days: int = 45,
    eval_end: datetime = EVAL_END_DEFAULT,
) -> GenerationSummary:
    """Сгенерировать датасет и контрольные случаи.

    Записывает в ``out_dir``: customers, accounts, devices, sessions, payees, transactions,
    payments, labels (``.parquet``, upload-схема, через ``ti.contracts.write_entity(..., stored=False)``)
    и ``control_cases.json``. decisions не пишет.

    Требования (data-spec.md, «Синтетический датасет»; BUILD.md, «Контрольные случаи»):
    персоны и доли, сценарии мошенничества и ложные срабатывания, инварианты
    (остаток не уходит в минус, притоки/оттоки сбалансированы за месяц и т.д.),
    метки FRAUD/PROBABLE_FRAUD/FRAUD_OTHER с known_at позже event_time, MULE/NOT_MULE
    (подтверждённые дропы + случайная выборка проверенных честных счетов).
    Метки HONEST не пишет: их ставит datasets (созревание).

    Контрольные случаи (requested_at после конца истории, as_of = конец истории):
    ``maria_safe_account`` — Мария, 48 000 EUR на счёт студента-дропа, открытый 9 дней назад,
    on_active_call=True → expect_at_least COOLING_OFF;
    ``andreas_usual_supplier`` — Андреас (RETAIL, самозанятый) платит привычному поставщику → expect_at_most ALLOW;
    ``andreas_new_iban`` — тот же поставщик, новый IBAN, сумма от 1 000 EUR (порог
    существенности RETAIL), VoP CLOSE_MATCH → expect_at_least CHALLENGE.

    Возвращает сводку: число строк по сущностям, период, id персонажей.
    """
    raise NotImplementedError
