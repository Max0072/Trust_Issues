"""Все числа синтетического мира в одном месте.

Каждое поле — значение по умолчанию и пометка «откуда» (``src``), одна из:

* ``факт <ключ> (<надёжность>)`` — значение из записи ``datalab/calibration/findings.json``
  (Кипр или ЕС/еврозона, если ключ ``cy.*``/``eea.*``/``ea.*``/``eu.*``/``boc.*``/``ref.*``);
* ``перенос UK <ключ> (<надёжность>)`` / ``перенос ЕС …`` — факт есть только по другой стране,
  взят как форма распределения;
* ``расчёт из <ключ>`` — посчитано нами из чисел факта (формула рядом);
* ``data-spec`` — допущение спецификации docs/spec/data-spec.md, фактов нет;
* ``допущение`` — наше, ничем не подтверждено;
* ``ЗАВЫШЕНИЕ`` — намеренное отступление от реальной доли ради обучаемости (рядом реальная
  величина); все такие поля собраны в отчёте генератора в раздел ``intentional_inflation``.

``--params <json>`` переопределяет любое поле (вложенным словарём или ключами через точку),
``--profile`` выбирает именованный набор.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def P(default: Any, src: str) -> Any:
    """Поле параметра с пометкой происхождения."""
    if isinstance(default, (dict, list)):
        return field(default_factory=lambda d=default: json.loads(json.dumps(d)), metadata={"src": src})
    return field(default=default, metadata={"src": src})


def S(cls: type) -> Any:
    """Вложенная группа параметров."""
    return field(default_factory=cls, metadata={"src": "группа"})


# ---------------------------------------------------------------------------
# Период и население
# ---------------------------------------------------------------------------


@dataclass
class Period:
    eval_end: str = P("2026-11-27T00:00:00Z", "data-spec «Как считаем метрики»: окно оценки кончается 27.11.2026 00:00")
    history_days: int = P(180, "data-spec: история 180 дней")
    eval_days: int = P(45, "data-spec: окно оценки 45 дней")

    def end_dt(self) -> datetime:
        return datetime.fromisoformat(self.eval_end.replace("Z", "+00:00")).astimezone(timezone.utc)


@dataclass
class Population:
    persona_shares: dict[str, float] = P(
        {"pensioner": 0.175, "business_owner": 0.050, "employee": 0.508, "student": 0.067, "sme": 0.20},
        "розница (80%) — расчёт из cy.pensions.beneficiaries (old_age_total 163,9 тыс.), "
        "cy.labour.professional_status_15_74 (self_employed 46,5 тыс., employees 453,6 тыс.), "
        "cy.labour.activity_status_15_74 (unemployed 23,0 тыс.), cy.students.tertiary_enrolled (62,9 тыс.), все high; "
        "доли среди этих 749,9 тыс. × 0,8. SME 20% — data-spec (числа SME-клиентов BoC нет, gaps)",
    )
    unemployed_share_of_employees: float = P(
        0.048, "расчёт из cy.labour.activity_status_15_74 (high): 23,0 / (453,6 + 23,0)")
    expat_share_of_employees: float = P(
        0.25, "перенос с населения: cy.population.citizenship share_foreign 0,2475 (high); доля иностранцев "
        "среди клиентов BoC неизвестна")
    tourism_share_of_sme: float = P(0.20, "data-spec инварианты: туристический бизнес ~20% SME")
    non_cy_residency_share: float = P(
        0.04, "допущение: доля клиентов с резидентством не CY (boc.deposits.by_business_line: IBU 19,5% "
        "депозитов — это доля по сумме, не по числу клиентов)")
    new_customer_share: float = P(0.05, "допущение: клиенты, пришедшие внутри периода")
    age_bands_adult: dict[str, float] = P(
        {"18-19": 19456, "20-24": 52534, "25-29": 66112, "30-34": 78091, "35-39": 81464, "40-44": 79989,
         "45-49": 66859, "50-54": 63220, "55-59": 59143, "60-64": 58572, "65-69": 52990, "70-74": 45120,
         "75-79": 37785, "80-84": 24382, "85-94": 19293},
        "факт cy.population.age_groups_adult (high): веса возраста внутри диапазона персоны "
        "(пенсионер 65+, сотрудник 22–64, студент 18–24, самозанятый 28–67); 85+ растянуто до 94",
    )
    pensioner_early_share: float = P(
        0.064, "расчёт из cy.pensions.beneficiaries (high): anticipated_old_age 10 493 / old_age_total 163 866 "
        "— пенсионеры 63–64 лет")
    digital_share_by_age: dict[str, float] = P(
        {"18-19": 0.728, "20-24": 0.889, "25-34": 0.930, "35-44": 0.908, "45-54": 0.856, "55-64": 0.685,
         "65-74": 0.413, "75-95": 0.199},
        "факт cy.digital.internet_banking_by_age (high, CY 2025): пользовались интернет-банком за 3 мес. "
        "(веб и приложение вместе); 18–19 — значение 16–24",
    )
    digital_share_sme: float = P(0.95, "допущение: SME с онлайн-банком (фактов по юрлицам нет)")
    android_share: float = P(0.45, "допущение: доля Android среди телефонов (iOS звонок не видит)")
    web_user_share: float = P(0.35, "допущение: доля клиентов, платящих и из браузера")
    savings_share: dict[str, float] = P(
        {"pensioner": 0.85, "business_owner": 0.55, "employee": 0.40, "student": 0.08, "sme": 0.0},
        "допущение: у кого есть сберегательный счёт",
    )
    savings_median_eur: dict[str, float] = P(
        {"pensioner": 22000.0, "business_owner": 30000.0, "employee": 9000.0, "student": 1500.0, "sme": 0.0},
        "допущение: медиана сбережений (логнормаль, sigma 0.9)",
    )
    renter_share: dict[str, float] = P(
        {"pensioner": 0.10, "business_owner": 0.25, "employee": 0.45, "student": 0.60, "sme": 0.0},
        "допущение: платят аренду",
    )
    previous_fraud_victim_share: float = P(0.03, "допущение")
    self_declared_vulnerability_share_elderly: float = P(0.06, "допущение: среди 70+")
    enhanced_mode_share_elderly: float = P(0.04, "допущение: режим ENHANCED среди 70+")
    trusted_contact_share_elderly: float = P(0.12, "допущение: доверенное лицо среди 70+")
    household_shared_device_share: float = P(0.04, "допущение: клиенты с общим планшетом/ПК в семье")
    kyc_shares: dict[str, float] = P({"LOW": 0.80, "MEDIUM": 0.17, "HIGH": 0.03}, "допущение")
    # Доходы
    wage_gross_cy: tuple[float, float] = P(
        (2145.0, 2625.0), "факт cy.earnings.gross_monthly_employees 2025 (high): median/mean киприотов; "
        "логнормаль, sigma = sqrt(2·ln(mean/median))")
    wage_gross_foreign: tuple[float, float] = P(
        (1597.0, 2524.0), "факт cy.earnings.gross_monthly_employees 2025 (high): median/mean не-киприотов (экспаты)")
    wage_floor_gross: float = P(
        900.0, "факт cy.earnings.ses_monthly_distribution D1 = 900 (high, 2022); минималка 1088 — cy.wage.minimum_monthly")
    net_share_of_gross: float = P(
        0.87, "допущение: на счёт приходит ~87% брутто (соцстрах 8,8% + ГЕСИ 2,65% + малый налог); "
        "в findings ставок нет")
    pension_mean_by_sex: dict[str, float] = P(
        {"female": 717.0, "male": 1033.0},
        "факт cy.pensions.average_social_insurance_pension_by_sex (low, пересказ СМИ); логнормаль sigma 0,35 — допущение",
    )
    pension_floor: float = P(429.15, "факт cy.pensions.basic_pension_rates social_pension (low)")


# ---------------------------------------------------------------------------
# Честное поведение
# ---------------------------------------------------------------------------


@dataclass
class Honest:
    card_avg_ticket_eur: float = P(
        65.0, "расчёт из cy.payments.cards.avg_value (high): POS €38 и онлайн €129 при доле 70/30 по числу")
    card_budget_share: float = P(
        0.30, "допущение: доля месячного бюджета на карту; число покупок = бюджет·доля / средний чек. "
        "Всего по Кипру ~22 карточных операции на жителя в месяц (расчёт из cy.payments.noncash.count × 0,75 / "
        "cy.population.total / 6) — при средних доходах это не сходится с бюджетом (там же корпоративные карты), "
        "поэтому число выводим из бюджета")
    atm_per_month: float = P(
        1.4, "расчёт из cy.payments.atm_withdrawal_avg (high): €2,6 млрд за полугодие / €390 / 805 тыс. "
        "взрослых (cy.population.age_groups_adult) / 6 мес.")
    atm_avg_eur: float = P(
        390.0, "факт cy.payments.atm_withdrawal_avg (high); у клиента масштабируется бюджет/медиана бюджета")
    p2p_per_month: dict[str, float] = P(
        {"pensioner": 0.3, "business_owner": 1.5, "employee": 2.5, "student": 3.0, "sme": 0.0},
        "допущение: переводы друзьям/семье в месяц",
    )
    p2p_friend_boc_share: float = P(0.40, "допущение: доля друзей — клиенты BoC (внутренние переводы)")
    person_payee_fintech_share: float = P(
        0.0, "допущение: доля честных внешних получателей (друзья, продавцы, арендодатели) со счётом в необанке "
        "или EMI (Revolut, N26, Wise, Paysera, bunq — записи справочника с фактами ref.institution.*). 0 — все в "
        "кипрских банках (прежнее поведение); доли по Кипру нет (gaps)")
    student_incoming_friends_per_month: float = P(2.5, "data-spec: друзья продолжают мелкие переводы студенту")
    digital_utilities_share: float = P(0.65, "допущение: коммуналку платят из приложения, иначе постоянное поручение")
    marketplace_per_month: float = P(0.25, "допущение: покупки у частных лиц (новый получатель, €20–800)")
    large_first_payment_per_100_per_45d: float = P(
        6.0, "data-spec допущения: крупные первые платежи новому получателю ~6 на 100 клиентов за 45 дней"
    )
    large_first_test_transfer_share: float = P(0.5, "data-spec допущения: тест €1 у половины крупных первых платежей")
    large_first_savings_move_share: float = P(0.5, "допущение: перед крупной покупкой переводят сбережения на текущий")
    large_first_balance_share: tuple[float, float] = P((0.55, 0.95), "допущение: доля баланса в честной крупной покупке")
    large_first_loan_share: float = P(0.15, "допущение: крупная покупка с кредитом")
    small_crypto_share: float = P(0.08, "data-spec допущения: ~8% сотрудников и студентов")
    small_crypto_per_month: tuple[float, float] = P((1.0, 3.0), "data-spec допущения: 1–3 в месяц")
    small_crypto_amount: tuple[float, float] = P((50.0, 500.0), "data-spec допущения: €50–500")
    small_crypto_start_in_eval_share: float = P(0.33, "data-spec допущения: у трети привычка начинается в окне оценки")
    expat_remittance_amount: tuple[float, float] = P((100.0, 700.0), "допущение: перевод семье за рубеж в месяц")
    honest_investor_share: float = P(0.05, "допущение: честные пополнения брокерского счёта (ключевое слово invest)")
    savings_deposit_share: float = P(0.5, "допущение: доля клиентов со сбережениями, откладывающих ежемесячно")
    savings_withdraw_per_month: float = P(0.08, "допущение: честный перевод со сбережений на текущий")
    limit_raise_per_month: float = P(0.02, "допущение: честное повышение лимита")
    new_phone_per_year: float = P(0.35, "допущение: смена телефона")
    new_web_fingerprint_per_year: float = P(1.5, "допущение: новый отпечаток браузера")
    new_device_untrusted_share: float = P(0.25, "допущение: новое честное устройство не подтверждено")
    supplier_iban_change_share: float = P(0.05, "допущение: поставщик честно сменил банк за период")
    supplier_iban_change_vop_close: float = P(0.15, "допущение: при честной смене VoP CLOSE_MATCH")
    vop_retail: dict[str, float] = P(
        {"CLOSE_MATCH": 0.08, "NO_MATCH": 0.05},
        "перенос ЕС: eu.vop.outcome_shares_q2_2026 (low) close 16,2% / no 15,4%, lu.vop.outcome_shares_initial "
        "(medium) 19%/14%, eu.vop.outcome_shares_launch_worldline (medium) 25%/14%. Эти доли — по всем запросам, "
        "включая бизнес-платежи (торговые названия ≠ юр. имя) и первые недели VoP. Для розничного плательщика "
        "(друзья, арендодатель, коммуналка — сохранённые получатели) берём половину ЕС-средней: 8% / 5%. "
        "Было 4% / 1% (data-spec) — в 3–15 раз ниже любых данных")
    vop_business: dict[str, float] = P(
        {"CLOSE_MATCH": 0.16, "NO_MATCH": 0.14},
        "перенос ЕС: для бизнес-плательщиков (SME и счета BUSINESS самозанятых) — уровень ЕС-средней "
        "eu.vop.outcome_shares_q2_2026 (low) и lu.vop.outcome_shares_initial (medium): поставщики платят по "
        "юр. именам, которые расходятся с торговыми; ЕС-средняя и есть смесь, где бизнес преобладает по числу")
    vop_override_share: float = P(0.5, "data-spec допущения: половину клиент подтверждает, остальные отменяет "
                                       "(gaps: доля «вопреки предупреждению» не публикуется). Результат VoP — "
                                       "свойство пары клиент–получатель; решение — на первом платеже пары, "
                                       "дальше знакомого получателя клиент подтверждает (допущение)")
    on_call_share: float = P(0.02, "data-spec допущения: честные звонки 2% платежей из приложения")
    remote_access_share: float = P(0.004, "допущение: честный удалённый доступ (поддержка, ИТ)")
    screen_sharing_share: float = P(0.006, "допущение")
    password_reset_share: float = P(0.01, "допущение")
    iban_pasted_new_payee: float = P(0.55, "допущение: IBAN нового получателя вставлен")
    new_payee_added_in_session: float = P(0.8, "допущение: новый честный получатель добавлен прямо в сессии")
    no_payee_record_new: float = P(
        0.30, "допущение: новому честному получателю платят «разовым переводом» — IBAN набран или вставлен, "
        "получатель не сохранён (записи payees нет ни у первого, ни у повторных платежей). Доли по Кипру нет (gaps)")
    no_payee_record_established: float = P(
        0.15, "допущение: привычному получателю (семья, арендодатель) платят без сохранённой записи — "
        "повтором из истории или набором IBAN. Доли по Кипру нет (gaps)")
    round_amount_p2p: float = P(0.5, "допущение: круглые суммы в P2P")
    instant_share: float = P(
        0.32, "факт cy.payments.sct_inst.share_of_ct_count (high, CY H2 2025): ~32% переводов — SEPA Instant")
    abroad_ip_share: float = P(0.03, "допущение: сессия из-за рубежа (поездка)")
    honest_cancel_share: float = P(0.004, "допущение: честные отмены без причины (UNKNOWN)")
    dispute_share: float = P(0.0008, "допущение: жалоба на честную покупку → DISPUTE")
    false_claim_share: float = P(0.0003, "допущение: ложная жалоба → FALSE_CLAIM")
    honest_crypto_passthrough_share: float = P(0.02, "допущение: честные сотрудники быстро переводят зарплату на биржу")
    student_many_senders_share: float = P(0.15, "допущение: студенты с частыми мелкими входящими (складчина)")
    sme_regular_payers: tuple[int, int] = P((10, 40), "data-spec инварианты: у SME 10–40 постоянных плательщиков")
    tourism_new_senders_per_week: float = P(4.0, "допущение: новые отправители у туристического бизнеса")


@dataclass
class BankScore:
    available_share: float = P(0.7, "допущение: доля платежей со скором фрод-системы банка (поле необязательно, "
                                    "в контрольных случаях null — модель должна видеть пропуск в обучении)")
    honest_noise_share: float = P(0.5, "data-spec допущения: шум 0–0,1 у половины честных")
    honest_noise_max: float = P(0.1, "data-spec допущения")
    honest_tail_share: float = P(0.04, "допущение: честные ложные тревоги фрод-системы банка 0,1–0,6")
    fraud_range: tuple[float, float] = P((0.0, 0.3), "data-spec допущения: 0–0,3 у мошеннических")
    fraud_zero_share: float = P(0.35, "допущение: часть фрода фрод-система банка не оценила выше 0")


# ---------------------------------------------------------------------------
# Мошенничество
# ---------------------------------------------------------------------------


@dataclass
class Scheme:
    """Параметры одной схемы. Вероятности — у отдельного платежа или случая; ``src`` — откуда поля."""

    share_of_cases: float = 0.1
    min_cases_per_1000: float = 0.0
    victim_weights: dict[str, float] = field(default_factory=dict)
    invoice_factor: tuple[float, float] = (0.8, 1.4)  # INVOICE: сумма = типичный платёж поставщику × множитель
    invoice_pick_large: bool = False  # INVOICE: поставщика выбирают с весом по типичной сумме (подменяют крупные счета)
    wealth_weight: float = 0.0  # допущение: во сколько раз чаще жертва — клиент со сбережениями (вес ×(1+w)); 0 — не учитывать
    payments: tuple[int, int] = (1, 1)
    span_days: tuple[float, float] = (0.0, 0.0)
    amount: tuple[float, float] = (100.0, 1000.0)
    growth: tuple[float, float] = (1.0, 1.0)
    balance_share: tuple[float, float] | None = None
    dest: dict[str, float] = field(default_factory=dict)
    new_device: float = 0.0
    limit_raised: float = 0.0
    on_call: float = 0.0
    remote_access: float = 0.0
    screen_sharing: float = 0.0
    iban_pasted: float = 0.5
    added_in_session: float = 0.9
    savings_move: float = 0.0
    loan: float = 0.0
    keyword: float = 0.0
    vop: dict[str, float] = field(default_factory=lambda: {"MATCH": 0.9, "CLOSE_MATCH": 0.07, "NO_MATCH": 0.03})
    instant: float = 0.30
    web_share: float = 0.2
    round_amount: float = 0.6
    hours: tuple[int, int] = (9, 21)
    no_complaint: float = 0.1
    cancel_by_victim: float = 0.04
    complaint_delay_days_median: float = 3.0
    uk_avg_loss_per_case_gbp: float | None = None
    src: dict[str, str] = field(default_factory=dict)


# Общие пометки для полей схем.
_INSTANT = ("расчёт из cy.fraud.instant_credit_transfer.h2_2025 и cy.fraud.credit_transfer.h2_2025 (high): "
            "фрод-ставка instant по сумме вдвое выше обычной при доле instant 9% по сумме → ~16,5% суммы фрода; "
            "при среднем фрод-instant €3 400 и среднем фрод-переводе €6 300 это ~30% по числу")
_SHARE = ("перенос UK uk.app.by_type.2025.share_by_count (medium); сопоставление типов: {m}. "
          "Структуры по Кипру/ЕС нет (gaps); на Кипре покупок через перевод меньше, а средний фрод-перевод выше")
_AMOUNT = "перенос UK uk.app.by_type.2025.avg_loss_per_case (medium): £{gbp} на случай × 1,17 €/£ (курс — допущение)"
_ASSUME = "допущение (data-spec «Сценарии» / предыдущая версия генератора)"


def _schemes() -> dict[str, Scheme]:
    return {
        "SAFE_ACCOUNT": Scheme(
            share_of_cases=0.0243, min_cases_per_1000=16.0, uk_avg_loss_per_case_gbp=9225.0,
            victim_weights={"pensioner": 6.0, "employee": 1.0, "business_owner": 0.6, "student": 0.2, "sme": 0.0},
            payments=(1, 1), amount=(0, 0), balance_share=(0.70, 0.95),
            dest={"boc_mule": 0.40, "cy_person": 0.40, "foreign_person": 0.15, "emi": 0.05},
            new_device=0.40, limit_raised=0.50, on_call=0.60, remote_access=0.10, screen_sharing=0.10,
            iban_pasted=0.45, added_in_session=0.95, savings_move=0.65, keyword=0.08,
            vop={"MATCH": 0.85, "CLOSE_MATCH": 0.10, "NO_MATCH": 0.05},
            web_share=0.10, round_amount=0.7, hours=(9, 18),
            no_complaint=0.05, cancel_by_victim=0.05, complaint_delay_days_median=2.0,
            src={"share_of_cases": _SHARE.format(m="impersonation_police_bank 2,43%"),
                 "min_cases_per_1000": "ЗАВЫШЕНИЕ: пол числа случаев ради ≥50 размеченных платежей схемы в valid/test модели 2",
                 "balance_share": "data-spec 70–95% баланса; порядок суммы сверяется с cy.fraud.credit_transfer.h2_2025 "
                                  "(€6 300 на фрод-перевод, high) и nl.bank_helpdesk_fraud.2025 (€4 373 на жертву, medium)",
                 "on_call/new_device/limit_raised": "data-spec «Признаки SAFE_ACCOUNT»", "instant": _INSTANT,
                 "остальное": _ASSUME},
        ),
        "INVESTMENT": Scheme(
            share_of_cases=0.0600, min_cases_per_1000=9.0, uk_avg_loss_per_case_gbp=14873.0,
            victim_weights={"pensioner": 1.0, "employee": 2.0, "business_owner": 1.2, "student": 0.5, "sme": 0.0},
            payments=(3, 8), span_days=(14, 42), amount=(250, 2000), growth=(1.2, 2.0),
            dest={"crypto": 0.55, "emi": 0.25, "foreign_company": 0.20},
            new_device=0.10, remote_access=0.25, screen_sharing=0.15, iban_pasted=0.70, added_in_session=0.6,
            savings_move=0.30, loan=0.15, keyword=0.30,
            vop={"MATCH": 0.80, "CLOSE_MATCH": 0.12, "NO_MATCH": 0.08},
            web_share=0.4, round_amount=0.7, hours=(8, 23),
            no_complaint=0.25, complaint_delay_days_median=3.0,
            src={"share_of_cases": _SHARE.format(m="investment 6,0%"),
                 "amount/growth": _AMOUNT.format(gbp="14 873") + "; первый платёж €250–2 000 × рост 1,2–2,0 "
                                  "≈ €17 тыс. на случай до ограничения остатком",
                 "victim_weights": "перенос UK uk.victim_age.investment.barclays_2024 (low): 48% заявлений 21–40 лет "
                                   "— сотрудники чаще пенсионеров",
                 "span_days": "data-spec 2–6 недель (длительность investment — gaps)", "instant": _INSTANT,
                 "остальное": _ASSUME},
        ),
        "ROMANCE": Scheme(
            share_of_cases=0.0255, min_cases_per_1000=6.0, uk_avg_loss_per_case_gbp=6188.0,
            victim_weights={"pensioner": 2.0, "employee": 1.2, "business_owner": 0.5, "student": 0.3, "sme": 0.0},
            payments=(6, 14), span_days=(40, 84), amount=(180, 950), growth=(1.0, 1.2),
            dest={"foreign_person": 0.60, "emi": 0.30, "cy_person": 0.10},
            new_device=0.05, iban_pasted=0.75, added_in_session=0.7, savings_move=0.15, keyword=0.20,
            vop={"MATCH": 0.85, "CLOSE_MATCH": 0.10, "NO_MATCH": 0.05},
            web_share=0.25, round_amount=0.7, hours=(17, 24),
            no_complaint=0.35, complaint_delay_days_median=3.0,
            src={"share_of_cases": _SHARE.format(m="romance 2,55%"),
                 "min_cases_per_1000": "ЗАВЫШЕНИЕ: пол числа случаев ради модели 2",
                 "payments": "перенос UK uk.app.romance.payments_per_case (medium): 9,7 платежа на случай → 6–14, среднее 10",
                 "span_days": "перенос UK uk.romance.tsb.payment_span_days (low): 62 дня от первого до последнего → 40–84",
                 "amount/growth": _AMOUNT.format(gbp="6 188") + "; ≈ €7,2 тыс. на случай, ~€730 на платёж",
                 "victim_weights": "перенос UK uk.victim_age.romance.lloyds_2025_26 (low): 24% жертв 18–34, "
                                   "55% потерь у 65+ — пенсионеры по сумме, молодые по числу",
                 "instant": _INSTANT, "остальное": _ASSUME},
        ),
        "INVOICE": Scheme(
            share_of_cases=0.0101, min_cases_per_1000=18.0, uk_avg_loss_per_case_gbp=17918.0,
            victim_weights={"sme": 3.0, "business_owner": 2.0, "pensioner": 0.0, "employee": 0.0, "student": 0.0},
            payments=(1, 2), span_days=(0, 14), amount=(0, 0), growth=(1.0, 1.0),
            dest={"cy_company": 0.45, "foreign_company": 0.55},
            iban_pasted=0.85, added_in_session=0.65, keyword=0.0,
            vop={"CLOSE_MATCH": 0.40, "NO_MATCH": 0.15, "MATCH": 0.25, "NOT_AVAILABLE": 0.20},
            web_share=0.6, round_amount=0.2, hours=(8, 18),
            no_complaint=0.10, complaint_delay_days_median=6.0,
            src={"share_of_cases": _SHARE.format(m="invoice_mandate 0,93% + ceo 0,08%"),
                 "min_cases_per_1000": "ЗАВЫШЕНИЕ: пол числа случаев ради модели 2 (реально ~1% случаев)",
                 "amount": "сумма — типичный платёж этому поставщику ×0,8–1,4; сверка с " + _AMOUNT.format(gbp="17 918"),
                 "instant": _INSTANT, "остальное": _ASSUME},
        ),
        "PURCHASE": Scheme(
            share_of_cases=0.7087, uk_avg_loss_per_case_gbp=672.0,
            victim_weights={"student": 2.0, "employee": 1.5, "business_owner": 0.8, "pensioner": 0.6, "sme": 0.1},
            payments=(1, 2), span_days=(0, 3), amount=(60, 1800), growth=(0.8, 1.5),
            dest={"cy_person": 0.55, "boc_mule": 0.30, "emi": 0.15},
            iban_pasted=0.80, added_in_session=0.85, keyword=0.0,
            vop={"MATCH": 0.85, "CLOSE_MATCH": 0.10, "NO_MATCH": 0.05},
            web_share=0.25, round_amount=0.6, hours=(8, 23),
            no_complaint=0.40, complaint_delay_days_median=5.0,
            src={"share_of_cases": _SHARE.format(m="purchase 70,9%") + " (доля UK-специфична: маркетплейсы без карты)",
                 "dest": "допущение, сверено с eea.fraud.credit_transfer.cross_border_share (high): за рубеж 13–21% "
                         "фрод-переводов по числу → у самой массовой схемы EMI (LT) 15%",
                 "amount/growth": _AMOUNT.format(gbp="672") + "; ≈ €790 на случай",
                 "instant": _INSTANT, "остальное": _ASSUME},
        ),
        "OTHER": Scheme(
            share_of_cases=0.1714, uk_avg_loss_per_case_gbp=2242.0,
            victim_weights={"employee": 1.0, "pensioner": 1.2, "student": 1.0, "business_owner": 0.5, "sme": 0.0},
            payments=(1, 3), span_days=(0, 10), amount=(250, 2800), growth=(1.0, 1.8),
            dest={"emi": 0.45, "foreign_person": 0.30, "cy_person": 0.15, "crypto": 0.10},
            new_device=0.05, remote_access=0.10, iban_pasted=0.70, added_in_session=0.85, keyword=0.40,
            vop={"MATCH": 0.85, "CLOSE_MATCH": 0.10, "NO_MATCH": 0.05},
            web_share=0.25, round_amount=0.6, hours=(8, 22),
            no_complaint=0.30, complaint_delay_days_median=4.0,
            src={"share_of_cases": _SHARE.format(m="advance_fee 9,71% + impersonation_other 7,43%"),
                 "amount/growth": "перенос UK uk.app.by_type.2025.avg_loss_per_case (medium): взвешенно по числу "
                                  "advance_fee £2 425 и impersonation_other £2 002 → £2 242 × 1,17 ≈ €2,6 тыс. на случай",
                 "instant": _INSTANT, "остальное": _ASSUME},
        ),
    }


@dataclass
class Fraud:
    schemes: dict[str, Scheme] = field(default_factory=_schemes, metadata={"src": "группа"})
    cases_per_1000_customers: float = P(
        100.0, "ЗАВЫШЕНИЕ: случаев на 1000 клиентов за период (225 дней), до пола по схемам. Реально: UK ~4,5 "
        "случая APP на 1000 взрослых в год (расчёт из uk.app.total.2025: 248 070 случаев; население UK ~55 млн "
        "взрослых — допущение), Кипр ~0,8 фрод-перевода на 1000 взрослых в год (расчёт из "
        "cy.fraud.credit_transfer.h1_2025/h2_2025: 347 + 317 переводов / 805 тыс.)")
    gbp_eur: float = P(1.17, "допущение: курс £→€ для сверки сумм с UK Finance (в findings курса нет)")
    previous_victim_multiplier: float = P(2.5, "допущение: повторные жертвы («вернём ваши деньги»)")
    no_payee_record_share: float = P(
        0.30, "допущение: жертва платит мошеннику без сохранения получателя (IBAN из сообщения вставлен в "
        "разовый перевод). Как у новых честных получателей (no_payee_record_new): сам пропуск записи не "
        "должен отличать мошенничество от честного платежа — иначе модель выучит «нет записи = честно»")
    split_share: float = P(0.30, "data-spec: SAFE_ACCOUNT 2–3 перевода подряд ~30%")
    analyst_lag_days: tuple[float, float] = P((0.5, 5.0), "допущение: от жалобы до метки аналитика")
    complaint_delay_sigma: float = P(0.8, "допущение: логнормаль задержки жалобы (медиана — у схемы; "
                                          "распределения нет нигде — gaps)")
    weak_signal_scale: float = P(1.0, "профиль: множитель вероятностей признаков схем (1 = как в data-spec)")


def scheme_rates(fp: Fraud) -> dict[str, float]:
    """Случаев на 1000 клиентов по схемам: общая частота × доля схемы, не ниже пола схемы."""
    tot = sum(s.share_of_cases for s in fp.schemes.values()) or 1.0
    return {k: max(fp.cases_per_1000_customers * s.share_of_cases / tot, s.min_cases_per_1000)
            for k, s in fp.schemes.items()}


@dataclass
class Mules:
    share_of_customers: float = P(
        0.015, "data-spec объёмы: дропы ~1,5% клиентов (доли дропов среди счетов нет нигде — gaps)")
    age_band_shares: dict[str, float] = P(
        {"18-25": 0.328, "26-39": 0.392, "40-49": 0.156, "50-60": 0.0725, "61-95": 0.0145},
        "перенос UK uk.mules.age_profile_offboarded (high, FCA 2025): 18–25 32,8%, 26–39 39,2%, 40–49 15,6% "
        "(37 274 / 238 396); остаток 50+ 8,7% поделен 5:1 по uk.mules.age_share_cifas_2019 (high: 51–60 5%, 61+ 1%). "
        "Сверка: uk.mules.age_share_cifas_h1_2026 — 57% моложе 30",
    )
    student_weight_in_band: float = P(
        2.0, "допущение: внутри возрастной полосы студентов вербуют вдвое чаще (data-spec «студенты»)")
    tenure_shares: dict[str, float] = P(
        {"new_account": 0.214, "recent_3_6m": 0.111, "recent_6_12m": 0.120, "old_1_2y": 0.101, "old_2y_plus": 0.454},
        "расчёт из uk.mules.account_tenure_at_offboarding (high, FCA 2025): retail_bank_share_over_2y 45,4% — "
        "«старый счёт, завербованный позже»; 1–2 года 10,1% — допущение (между 52,9% старше года по всем фирмам "
        "и 45,4% у банков); младше года 44,5% поделены как у всех фирм 22,7 : 11,8 : 12,7 (≤3 / 3–6 / 6–12 мес.)",
    )
    new_account_lead_days: tuple[float, float] = P(
        (2.0, 90.0), "сценарий new_account: счёт открыт за 2–90 дней до активности (≤3 мес. — та же запись FCA)")
    active_days: tuple[float, float] = P((3.0, 25.0), "допущение: длительность активности")
    external_victim_inflows: float = P(6.0, "допущение: среднее число входящих от жертв других банков")
    external_inflow_amount: tuple[float, float] = P(
        (200.0, 9000.0), "допущение (логравномерно, среднее ~€2,3 тыс.); сверка: eu.mules.emma9_results — "
        "~€9,3 тыс. заявленных потерь на дропа (high, расчёт)")
    dwell_minutes_median: float = P(
        45.0, "перенос UK uk.mules.onward_transfer.channel_split (medium): «больше половины уходит за час» → медиана < 60 мин")
    passthrough_share: tuple[float, float] = P(
        (0.85, 0.98), "перенос UK uk.mules.dwell_time.share_value_remaining_after_24h (low): через 24 ч остаётся < 15%")
    cashout_dest: dict[str, float] = P(
        {"crypto": 0.27, "emi": 0.18, "boc_mule": 0.12, "foreign_person": 0.13, "card": 0.20, "cash": 0.10},
        "перенос UK uk.mules.onward_transfer.channel_split (medium): переводы 57%, дебетовая карта 20%, "
        "наличные 10%, прочее 13% (отнесено к переводам → 70%). Внутри переводов крипта ~27% "
        "(uk.app.cashout.crypto_exchange_losses, low), остальное — допущение; цепочки — uk.mules.hops_before_cashout (high, мода 2)",
    )
    shared_device_share: float = P(0.35, "допущение: дропом управляют с общего устройства")
    herder_cluster_size: tuple[int, int] = P((2, 4), "допущение: счетов на одном устройстве дроповода")
    device_added_share: float = P(0.25, "допущение: новое устройство перед активностью")
    remittance_salary_share: float = P(0.15, "допущение: «зарплата» в назначении входящих (фейковая вакансия)")
    detected_share: float = P(0.75, "допущение: доля дропов, подтверждённых AML до конца периода")
    aml_detect_days: tuple[float, float] = P((2.0, 20.0), "допущение: от начала активности до алерта AML")
    review_lag_days: tuple[float, float] = P((0.2, 3.0), "допущение: от жалобы/алерта до решения")
    not_mule_per_mule: float = P(4.0, "допущение: ложных алертов AML (NOT_MULE) на один подтверждённый дроп")
    not_mule_persona_floor: float = P(0.2, "допущение: вес в выборе ложных алертов = вес дропа + пол")
    not_mule_tenure_floor: float = P(0.02, "допущение: стаж счёта у закрытых алертов повторяет стаж дропов (+пол)")
    not_mule_business_weight: float = P(0.1, "допущение: алерты AML на бизнес-счетах редки (дропы — розница)")
    not_mule_lookalike_boost: float = P(3.0, "допущение: алерты чаще на счетах с многими отправителями / туризмом")
    mule_dismissed_before_share: float = P(0.2, "допущение: доля дропов, по которым раньше был закрытый алерт (NOT_MULE)")

@dataclass
class Sdk:
    app_sdk_share: float = P(0.80, "допущение: доля сессий приложения с нашим SDK")
    web_paste_known_share: float = P(0.8, "допущение: вставку IBAN видно в браузере")
    ios_signals: bool = P(
        False, "допущение: на iOS SDK тоже видит звонок (CXCallObserver сообщает состояние вызова без разрешений) и "
        "захват экрана (UIScreen.isCaptured). False — сигналы только на Android с SDK (прежнее поведение)")
    vpn_known: bool = P(False, "models-and-features: VPN — платный сервис, откладываем → null")


@dataclass
class Refdata:
    """Справочник учреждений по коду банка в IBAN; у каждой записи своя пометка ``src``."""

    banks: list[dict[str, Any]] = P(
        [
            {"code": "CY:002", "country": "CY", "bic": "BCYPCY2N", "name": "Bank of Cyprus", "type": "BANK", "weight": 0.0,
             "src": "факт ref.institution.bank_of_cyprus (high)"},
            {"code": "CY:005", "country": "CY", "bic": "HEBACY2N", "name": "Eurobank Limited", "type": "BANK", "weight": 0.55,
             "src": "факт ref.institution.eurobank_limited_ex_hellenic (high): бывший Hellenic Bank, код 005; вес — допущение"},
            {"code": "CY:018", "country": "CY", "bic": "ERBKCY2N", "name": "Eurobank Cyprus", "type": "BANK", "weight": 0.10,
             "src": "факт ref.institution.eurobank_cyprus_legacy (low): код до слияния; вес — допущение"},
            {"code": "CY:009", "country": "CY", "bic": "ABKLCY2N", "name": "Alpha Bank Cyprus", "type": "BANK", "weight": 0.12,
             "src": "факт ref.institution.alpha_bank_cyprus (low): BIC; код IBAN неизвестен — 009 условный"},
            {"code": "CY:006", "country": "CY", "bic": "NBGRCY2N", "name": "National Bank of Greece (Cyprus)", "type": "BANK", "weight": 0.06,
             "src": "факт ref.cy_credit_institutions.cbc_register (high): учреждение; код и BIC условные"},
            {"code": "CY:115", "country": "CY", "bic": "ANCOCY2N", "name": "Ancoria Bank", "type": "BANK", "weight": 0.05,
             "src": "факт ref.cy_credit_institutions.cbc_register (high): учреждение; код и BIC условные"},
            {"code": "CY:004", "country": "CY", "bic": "CYDBCY2N", "name": "Cyprus Development Bank", "type": "BANK", "weight": 0.04,
             "src": "факт ref.cy_credit_institutions.cbc_register (high): учреждение; код и BIC условные"},
            {"code": "CY:050", "country": "CY", "bic": "SOGECY2N", "name": "Societe Generale Bank-Cyprus", "type": "BANK", "weight": 0.04,
             "src": "факт ref.cy_credit_institutions.cbc_register (high): учреждение; код и BIC условные"},
            {"code": "CY:019", "country": "CY", "bic": "HFICCY2N", "name": "Housing Finance Corporation", "type": "BANK", "weight": 0.0,
             "src": "факт ref.institution.housing_finance_corporation (low): BIC; код условный; только кредиты — вес 0"},
            {"code": "CY:080", "country": "CY", "bic": "CYPAYCY2", "name": "CyPay EMI", "type": "EMI", "weight": 0.0,
             "src": "условный: в CY 38 платёжных и e-money учреждений (факт cy.payments.payment_emoney_institutions, high), кодов нет"},
            {"code": "GR:011", "country": "GR", "bic": "ETHNGRAA", "name": "Greek Bank A", "type": "BANK", "weight": 0.35, "src": "условный"},
            {"code": "GR:017", "country": "GR", "bic": "PIRBGRAA", "name": "Greek Bank B", "type": "BANK", "weight": 0.25, "src": "условный"},
            {"code": "DE:10010010", "country": "DE", "bic": "PBNKDEFF", "name": "German Bank", "type": "BANK", "weight": 0.10, "src": "условный"},
            {"code": "DE:10011001", "country": "DE", "bic": "NTSBDEB1", "name": "N26 Bank", "type": "NEOBANK", "weight": 0.10,
             "src": "факт ref.institution.n26 (high)"},
            {"code": "GB:MONZ", "country": "GB", "bic": "MONZGB2L", "name": "UK Bank", "type": "BANK", "weight": 0.10, "src": "условный"},
            {"code": "LT:32500", "country": "LT", "bic": "REVOLT21", "name": "Revolut Bank UAB", "type": "NEOBANK", "weight": 0.0,
             "src": "факт ref.institution.revolut (high); что резиденты CY получают LT IBAN — не подтверждено"},
            {"code": "LT:35000", "country": "LT", "bic": "EVIULT2V", "name": "Paysera LT UAB", "type": "EMI", "weight": 0.0,
             "src": "факт ref.institution.paysera (high)"},
            {"code": "LT:39809", "country": "LT", "bic": "UAPALT22", "name": "UAB PayrNet", "type": "EMI", "weight": 0.0,
             "src": "факт ref.lt_codes.selected (high); тип EMI — наша классификация"},
            {"code": "LT:31300", "country": "LT", "bic": "BZENLT22", "name": "UAB ZEN.COM", "type": "EMI", "weight": 0.0,
             "src": "факт ref.lt_codes.selected (high)"},
            {"code": "LT:37400", "country": "LT", "bic": "CNUALT21", "name": "UAB ConnectPay", "type": "EMI", "weight": 0.0,
             "src": "факт ref.lt_codes.selected (high)"},
            {"code": "BE:967", "country": "BE", "bic": "TRWIBEB1", "name": "Wise Europe SA", "type": "EMI", "weight": 0.0,
             "src": "факт ref.institution.wise (medium)"},
            {"code": "NL:BUNQ", "country": "NL", "bic": "BUNQNL2A", "name": "bunq B.V.", "type": "NEOBANK", "weight": 0.0,
             "src": "факт ref.institution.bunq (high)"},
            {"code": "MT:PAYS", "country": "MT", "bic": "PAYSMTM1", "name": "Malta EMI", "type": "EMI", "weight": 0.0, "src": "условный"},
            {"code": "LT:39100", "country": "LT", "bic": "CXCHLT21", "name": "Coin Exchange UAB", "type": "CRYPTO_VASP", "weight": 0.0,
             "src": "условный: у реальных бирж своих IBAN нет, пополнение идёт через банки/EMI-партнёров "
                    "(ref.institution.crypto_com, low) — тип CRYPTO_VASP по коду банка в проде не вывести"},
            {"code": "EE:77", "country": "EE", "bic": "BTXEEE22", "name": "Bitbridge OU", "type": "CRYPTO_VASP", "weight": 0.0, "src": "условный (см. LT:39100)"},
            {"code": "MT:CRYP", "country": "MT", "bic": "CRYPMTM1", "name": "Crypto Malta Ltd", "type": "CRYPTO_VASP", "weight": 0.0, "src": "условный (см. LT:39100)"},
            {"code": "RO:BTRL", "country": "RO", "bic": "BTRLRO22", "name": "Romanian Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
            {"code": "BG:UNCR", "country": "BG", "bic": "UNCRBGSF", "name": "Bulgarian Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
            {"code": "PL:1020", "country": "PL", "bic": "BPKOPLPW", "name": "Polish Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
            {"code": "UA:305299", "country": "UA", "bic": "PBANUA2X", "name": "Ukrainian Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
            {"code": "GE:TB", "country": "GE", "bic": "TBCBGE22", "name": "Georgian Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
            {"code": "PK:MEZN", "country": "PK", "bic": "MEZNPKKA", "name": "Pakistani Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
            {"code": "IL:010", "country": "IL", "bic": "LUMIILIT", "name": "Israeli Bank", "type": "BANK", "weight": 0.0, "src": "условный"},
        ],
        "справочник «код банка → тип учреждения»: факты ref.* там, где есть (пометка src у записи), иначе условный; "
        "weight — выбор банка у честных CY-получателей (доли рынка нет — допущение)",
    )
    euro_countries: list[str] = P(["CY", "GR", "DE", "LT", "EE", "MT", "BE", "NL"], "VoP есть только в зоне евро")
    sepa_countries: list[str] = P(
        ["CY", "GR", "DE", "LT", "EE", "MT", "BE", "NL", "GB", "RO", "BG", "PL"], "SEPA; остальные — SWIFT"
    )
    expat_country_weights: dict[str, float] = P(
        {"GR": 0.047, "RO": 0.022, "GB": 0.020, "BG": 0.018, "UA": 0.008, "GE": 0.006, "PK": 0.006, "PL": 0.006},
        "факт cy.census2021.citizenship (high): GR 4,7%, RO 2,2%, UK 2,0%, BG 1,8%; UA/GE/PK/PL — допущение; "
        "SY 1,4% и RU 1,3% не моделируем (нет IBAN/SEPA в мире)",
    )
    foreign_person_countries: dict[str, float] = P(
        {"GB": 0.25, "DE": 0.15, "GR": 0.15, "RO": 0.1, "BG": 0.1, "PL": 0.1, "UA": 0.05, "IL": 0.05, "GE": 0.05},
        "допущение: банки «зарубежных частных лиц» (роман, мошенники)",
    )
    names: str = P(
        "findings", "имена и фамилии — факты ref.names.cy_surnames_top60, ref.names.cy_first_names_male/female "
        "(medium, Forebears) с весами по частоте (refdata.py); коммуналка — ref.payees.cy_electricity, "
        "ref.payees.cy_water_local_gov, ref.payees.cy_telecoms (high)")


# ---------------------------------------------------------------------------
# Корень
# ---------------------------------------------------------------------------


@dataclass
class WorldParams:
    period: Period = S(Period)
    population: Population = S(Population)
    honest: Honest = S(Honest)
    bank_score: BankScore = S(BankScore)
    fraud: Fraud = S(Fraud)
    mules: Mules = S(Mules)
    sdk: Sdk = S(Sdk)
    refdata: Refdata = S(Refdata)


# ---------------------------------------------------------------------------
# Переопределения, профили, отчёт
# ---------------------------------------------------------------------------


def _set_path(obj: Any, path: list[str], value: Any) -> None:
    head, rest = path[0], path[1:]
    if dataclasses.is_dataclass(obj):
        names = {f.name for f in dataclasses.fields(obj)}
        if head not in names:
            raise KeyError(f"неизвестный параметр {head!r} в {type(obj).__name__}; есть: {sorted(names)}")
        cur = getattr(obj, head)
        if rest:
            _set_path(cur, rest, value)
        elif dataclasses.is_dataclass(cur) and isinstance(value, dict):
            apply_overrides(cur, value)
        elif isinstance(cur, dict) and isinstance(value, dict) and cur and dataclasses.is_dataclass(next(iter(cur.values()))):
            for k, v in value.items():
                if k not in cur:
                    raise KeyError(f"неизвестная схема {k!r}")
                apply_overrides(cur[k], v)
        else:
            if isinstance(cur, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(obj, head, value)
    elif isinstance(obj, dict):
        if head not in obj:
            raise KeyError(f"неизвестный ключ {head!r}; есть: {sorted(obj)}")
        if rest:
            _set_path(obj[head], rest, value)
        elif dataclasses.is_dataclass(obj[head]) and isinstance(value, dict):
            apply_overrides(obj[head], value)
        else:
            obj[head] = value
    else:
        raise KeyError(f"нельзя задать {head!r} у {type(obj).__name__}")


def apply_overrides(params: Any, overrides: dict[str, Any]) -> Any:
    """Переопределить поля: вложенный словарь или ключи через точку (``fraud.schemes.ROMANCE.on_call``)."""
    for key, value in overrides.items():
        if key.startswith("_"):
            continue  # комментарии в json
        path = key.split(".")
        if len(path) == 1 and isinstance(value, dict) and dataclasses.is_dataclass(params):
            cur = getattr(params, key, None)
            if dataclasses.is_dataclass(cur):
                apply_overrides(cur, value)
                continue
        _set_path(params, path, value)
    return params


# Профили сдвига — отклонение от откалиброванной базы в правдоподобную сторону, не поломка.
PROFILES: dict[str, dict[str, Any]] = {
    "base": {},
    # Сдвиг 1 — «другая страна / другой год»: смесь схем ближе к Кипру и ЕС (мало покупок через
    # перевод, больше дорогих impersonation и инвестиций: средний фрод-перевод на Кипре €5,5–8 тыс.,
    # cy.fraud.credit_transfer.h2_2025; investment +55% за год, uk.app.h1_2025.totals), мошенники
    # подстроились (слабее признаки, VoP у подмены чаще MATCH), фрод-системы банка нет; дропы —
    # чаще старые завербованные счета, медленнее вывод, старше (FCA: 40–59 лет +61% к 2023).
    "shift_schemes": {
        "fraud.weak_signal_scale": 0.5,
        "fraud.schemes.PURCHASE.share_of_cases": 0.40,
        "fraud.schemes.INVESTMENT.share_of_cases": 0.12,
        "fraud.schemes.SAFE_ACCOUNT.share_of_cases": 0.08,
        "fraud.schemes.ROMANCE.share_of_cases": 0.04,
        "fraud.schemes.INVOICE.share_of_cases": 0.02,
        "fraud.schemes.SAFE_ACCOUNT.balance_share": [0.35, 0.85],
        "fraud.schemes.SAFE_ACCOUNT.dest": {"boc_mule": 0.2, "cy_person": 0.5, "foreign_person": 0.2, "emi": 0.1},
        "fraud.schemes.INVESTMENT.dest": {"crypto": 0.3, "emi": 0.3, "foreign_company": 0.4},
        "fraud.schemes.INVOICE.vop": {"CLOSE_MATCH": 0.2, "NO_MATCH": 0.05, "MATCH": 0.5, "NOT_AVAILABLE": 0.25},
        "fraud.schemes.ROMANCE.dest": {"foreign_person": 0.3, "emi": 0.3, "cy_person": 0.4},
        "bank_score.available_share": 0.0,
        "mules.dwell_minutes_median": 240.0,
        "mules.passthrough_share": [0.6, 0.95],
        "mules.tenure_shares": {"new_account": 0.10, "recent_3_6m": 0.08, "recent_6_12m": 0.10, "old_1_2y": 0.12,
                                "old_2y_plus": 0.60},
        "mules.age_band_shares": {"18-25": 0.25, "26-39": 0.38, "40-49": 0.20, "50-60": 0.13, "61-95": 0.04},
        "mules.shared_device_share": 0.15,
    },
    # Сдвиг 2 — «другой банк / регион через пару лет»: старше клиенты и больше иностранцев (Пафос:
    # 40% иностранцев, cy.census2021.foreign_share_by_district), пожилые чаще в цифровом банке,
    # VoP на раннем этапе (eu.vop.outcome_shares_launch_worldline: close 25%), SDK реже, больше
    # честных «похожих на фрод» платежей.
    "shift_demography": {
        "population.persona_shares": {
            "pensioner": 0.25, "business_owner": 0.07, "employee": 0.42, "student": 0.06, "sme": 0.20,
        },
        "population.expat_share_of_employees": 0.40,
        "population.digital_share_by_age": {
            "18-19": 0.80, "20-24": 0.92, "25-34": 0.95, "35-44": 0.94, "45-54": 0.90, "55-64": 0.80,
            "65-74": 0.60, "75-95": 0.35,
        },
        "population.android_share": 0.6,
        "honest.vop_retail": {"CLOSE_MATCH": 0.16, "NO_MATCH": 0.15},
        "honest.vop_business": {"CLOSE_MATCH": 0.25, "NO_MATCH": 0.14},
        "honest.large_first_payment_per_100_per_45d": 12.0,
        "honest.small_crypto_share": 0.16,
        "honest.on_call_share": 0.04,
        "honest.remote_access_share": 0.01,
        "honest.savings_withdraw_per_month": 0.15,
        "honest.limit_raise_per_month": 0.05,
        "honest.honest_investor_share": 0.10,
        "honest.supplier_iban_change_share": 0.12,
        "honest.tourism_new_senders_per_week": 8.0,
        "honest.student_many_senders_share": 0.30,
        "population.tourism_share_of_sme": 0.35,
        "sdk.app_sdk_share": 0.5,
    },
}
PROFILES["shift_combined"] = {**PROFILES["shift_schemes"], **PROFILES["shift_demography"]}


def make_params(profile: str = "base", overrides: dict[str, Any] | None = None) -> WorldParams:
    if profile not in PROFILES:
        raise KeyError(f"неизвестный профиль {profile!r}; есть: {sorted(PROFILES)}")
    p = WorldParams()
    apply_overrides(p, PROFILES[profile])
    if overrides:
        apply_overrides(p, overrides)
    return p


def load_overrides(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def params_report(p: Any) -> Any:
    """Все параметры со значениями и пометкой «откуда» (для generator_report.json)."""
    if dataclasses.is_dataclass(p):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(p):
            v = getattr(p, f.name)
            src = f.metadata.get("src")
            if dataclasses.is_dataclass(v) or (isinstance(v, dict) and v and dataclasses.is_dataclass(next(iter(v.values())))):
                out[f.name] = params_report(v)
            elif src and src != "группа":
                out[f.name] = {"value": _jsonable(v), "src": src}
            else:
                out[f.name] = _jsonable(v)
        return out
    if isinstance(p, dict):
        return {k: params_report(v) for k, v in p.items()}
    return _jsonable(p)


def _jsonable(v: Any) -> Any:
    if isinstance(v, tuple):
        return list(v)
    return v
