"""All numbers of the synthetic world in one place.

Each field has a default value and a "where from" note (``src``), one of:

* ``fact <key> (<reliability>)``: a value from a ``datalab/calibration/findings.json`` record
  (Cyprus or EU/euro area, if the key is ``cy.*``/``eea.*``/``ea.*``/``eu.*``/``boc.*``/``ref.*``);
* ``borrowed from UK <key> (<reliability>)`` / ``borrowed from EU …``: the fact exists only for another
  country and is taken as the shape of the distribution;
* ``computed from <key>``: computed by us from the fact's numbers (the formula is next to it);
* ``data-spec``: an assumption of the docs/spec/data-spec.md specification, no facts;
* ``assumption``: our own, not backed by anything;
* ``INFLATED``: a deliberate deviation from the real share for the sake of learnability (the real
  value is next to it); all such fields are collected in the generator report under ``intentional_inflation``.

``--params <json>`` overrides any field (as a nested dict or as dotted keys),
``--profile`` selects a named set.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def P(default: Any, src: str) -> Any:
    """A parameter field with a provenance note."""
    if isinstance(default, (dict, list)):
        return field(default_factory=lambda d=default: json.loads(json.dumps(d)), metadata={"src": src})
    return field(default=default, metadata={"src": src})


def S(cls: type) -> Any:
    """A nested group of parameters."""
    return field(default_factory=cls, metadata={"src": "group"})


# ---------------------------------------------------------------------------
# Period and population
# ---------------------------------------------------------------------------


@dataclass
class Period:
    eval_end: str = P("2026-11-27T00:00:00Z", "data-spec 'How we compute metrics': evaluation window ends 27.11.2026 00:00")
    history_days: int = P(180, "data-spec: 180 days of history")
    eval_days: int = P(45, "data-spec: 45-day evaluation window")

    def end_dt(self) -> datetime:
        return datetime.fromisoformat(self.eval_end.replace("Z", "+00:00")).astimezone(timezone.utc)


@dataclass
class Population:
    persona_shares: dict[str, float] = P(
        {"pensioner": 0.175, "business_owner": 0.050, "employee": 0.508, "student": 0.067, "sme": 0.20},
        "retail (80%) — computed from cy.pensions.beneficiaries (old_age_total 163.9k), "
        "cy.labour.professional_status_15_74 (self_employed 46.5k, employees 453.6k), "
        "cy.labour.activity_status_15_74 (unemployed 23.0k), cy.students.tertiary_enrolled (62.9k), all high; "
        "shares among these 749.9k × 0.8. SME 20% — data-spec (no BoC SME customer count, gaps)",
    )
    unemployed_share_of_employees: float = P(
        0.048, "computed from cy.labour.activity_status_15_74 (high): 23.0 / (453.6 + 23.0)")
    expat_share_of_employees: float = P(
        0.25, "borrowed from population: cy.population.citizenship share_foreign 0.2475 (high); share of foreigners "
        "among BoC customers is unknown")
    tourism_share_of_sme: float = P(0.20, "data-spec invariants: tourism business ~20% of SME")
    non_cy_residency_share: float = P(
        0.04, "assumption: share of customers not resident in CY (boc.deposits.by_business_line: IBU 19.5% "
        "of deposits — a share by amount, not by customer count)")
    new_customer_share: float = P(0.05, "assumption: customers who joined within the period")
    age_bands_adult: dict[str, float] = P(
        {"18-19": 19456, "20-24": 52534, "25-29": 66112, "30-34": 78091, "35-39": 81464, "40-44": 79989,
         "45-49": 66859, "50-54": 63220, "55-59": 59143, "60-64": 58572, "65-69": 52990, "70-74": 45120,
         "75-79": 37785, "80-84": 24382, "85-94": 19293},
        "fact cy.population.age_groups_adult (high): age weights within the persona's range "
        "(pensioner 65+, employee 22–64, student 18–24, self-employed 28–67); 85+ stretched to 94",
    )
    pensioner_early_share: float = P(
        0.064, "computed from cy.pensions.beneficiaries (high): anticipated_old_age 10,493 / old_age_total 163,866 "
        "— pensioners aged 63–64")
    digital_share_by_age: dict[str, float] = P(
        {"18-19": 0.728, "20-24": 0.889, "25-34": 0.930, "35-44": 0.908, "45-54": 0.856, "55-64": 0.685,
         "65-74": 0.413, "75-95": 0.199},
        "fact cy.digital.internet_banking_by_age (high, CY 2025): used internet banking in the last 3 months "
        "(web and app combined); 18–19 — the 16–24 value",
    )
    digital_share_sme: float = P(0.95, "assumption: SME with online banking (no facts for legal entities)")
    android_share: float = P(0.45, "assumption: share of Android among phones (iOS does not see calls)")
    web_user_share: float = P(0.35, "assumption: share of customers who also pay from a browser")
    savings_share: dict[str, float] = P(
        {"pensioner": 0.85, "business_owner": 0.55, "employee": 0.40, "student": 0.08, "sme": 0.0},
        "assumption: who has a savings account",
    )
    savings_median_eur: dict[str, float] = P(
        {"pensioner": 22000.0, "business_owner": 30000.0, "employee": 9000.0, "student": 1500.0, "sme": 0.0},
        "assumption: median savings (lognormal, sigma 0.9)",
    )
    renter_share: dict[str, float] = P(
        {"pensioner": 0.10, "business_owner": 0.25, "employee": 0.45, "student": 0.60, "sme": 0.0},
        "assumption: pay rent",
    )
    previous_fraud_victim_share: float = P(0.03, "assumption")
    self_declared_vulnerability_share_elderly: float = P(0.06, "assumption: among 70+")
    enhanced_mode_share_elderly: float = P(0.04, "assumption: ENHANCED mode among 70+")
    trusted_contact_share_elderly: float = P(0.12, "assumption: trusted person among 70+")
    household_shared_device_share: float = P(0.04, "assumption: customers with a shared family tablet/PC")
    kyc_shares: dict[str, float] = P({"LOW": 0.80, "MEDIUM": 0.17, "HIGH": 0.03}, "assumption")
    # Incomes
    wage_gross_cy: tuple[float, float] = P(
        (2145.0, 2625.0), "fact cy.earnings.gross_monthly_employees 2025 (high): median/mean for Cypriots; "
        "lognormal, sigma = sqrt(2·ln(mean/median))")
    wage_gross_foreign: tuple[float, float] = P(
        (1597.0, 2524.0), "fact cy.earnings.gross_monthly_employees 2025 (high): median/mean for non-Cypriots (expats)")
    wage_floor_gross: float = P(
        900.0, "fact cy.earnings.ses_monthly_distribution D1 = 900 (high, 2022); minimum wage 1088 — cy.wage.minimum_monthly")
    net_share_of_gross: float = P(
        0.87, "assumption: ~87% of gross reaches the account (social insurance 8.8% + GESY 2.65% + minor tax); "
        "no rates in findings")
    pension_mean_by_sex: dict[str, float] = P(
        {"female": 717.0, "male": 1033.0},
        "fact cy.pensions.average_social_insurance_pension_by_sex (low, media retelling); lognormal sigma 0.35 — assumption",
    )
    pension_floor: float = P(429.15, "fact cy.pensions.basic_pension_rates social_pension (low)")


# ---------------------------------------------------------------------------
# Honest behaviour
# ---------------------------------------------------------------------------


@dataclass
class Honest:
    card_avg_ticket_eur: float = P(
        65.0, "computed from cy.payments.cards.avg_value (high): POS €38 and online €129 at a 70/30 split by count")
    card_budget_share: float = P(
        0.30, "assumption: share of the monthly budget spent by card; number of purchases = budget·share / average ticket. "
        "Across Cyprus ~22 card transactions per resident per month (computed from cy.payments.noncash.count × 0.75 / "
        "cy.population.total / 6) — at average incomes this does not match the budget (corporate cards are included "
        "there), so the count is derived from the budget")
    atm_per_month: float = P(
        1.4, "computed from cy.payments.atm_withdrawal_avg (high): €2.6bn per half-year / €390 / 805k "
        "adults (cy.population.age_groups_adult) / 6 months")
    atm_avg_eur: float = P(
        390.0, "fact cy.payments.atm_withdrawal_avg (high); per customer scaled by budget/median budget")
    p2p_per_month: dict[str, float] = P(
        {"pensioner": 0.3, "business_owner": 1.5, "employee": 2.5, "student": 3.0, "sme": 0.0},
        "assumption: transfers to friends/family per month",
    )
    p2p_friend_boc_share: float = P(0.40, "assumption: share of friends who are BoC customers (internal transfers)")
    person_payee_fintech_share: float = P(
        0.0, "assumption: share of honest external recipients (friends, sellers, landlords) with an account at a neobank "
        "or EMI (Revolut, N26, Wise, Paysera, bunq — directory entries with ref.institution.* facts). 0 — all at "
        "Cypriot banks (previous behaviour); no Cyprus share (gaps)")
    student_incoming_friends_per_month: float = P(2.5, "data-spec: friends keep sending small transfers to the student")
    digital_utilities_share: float = P(0.65, "assumption: utilities paid from the app, otherwise a standing order")
    marketplace_per_month: float = P(0.25, "assumption: purchases from private individuals (new recipient, €20–800)")
    large_first_payment_per_100_per_45d: float = P(
        6.0, "data-spec assumptions: large first payments to a new recipient ~6 per 100 customers over 45 days"
    )
    large_first_test_transfer_share: float = P(0.5, "data-spec assumptions: €1 test for half of large first payments")
    large_first_savings_move_share: float = P(0.5, "assumption: savings moved to current account before a large purchase")
    large_first_balance_share: tuple[float, float] = P((0.55, 0.95), "assumption: balance share in an honest large purchase")
    large_first_loan_share: float = P(0.15, "assumption: large purchase with a loan")
    small_crypto_share: float = P(0.08, "data-spec assumptions: ~8% of employees and students")
    small_crypto_per_month: tuple[float, float] = P((1.0, 3.0), "data-spec assumptions: 1–3 per month")
    small_crypto_amount: tuple[float, float] = P((50.0, 500.0), "data-spec assumptions: €50–500")
    small_crypto_start_in_eval_share: float = P(0.33, "data-spec assumptions: for a third, the habit starts in the evaluation window")
    expat_remittance_amount: tuple[float, float] = P((100.0, 700.0), "assumption: transfer to family abroad per month")
    honest_investor_share: float = P(0.05, "assumption: honest brokerage account top-ups (keyword invest)")
    savings_deposit_share: float = P(0.5, "assumption: share of customers with savings who save monthly")
    savings_withdraw_per_month: float = P(0.08, "assumption: honest transfer from savings to current account")
    limit_raise_per_month: float = P(0.02, "assumption: honest limit increase")
    new_phone_per_year: float = P(0.35, "assumption: phone change")
    new_web_fingerprint_per_year: float = P(1.5, "assumption: new browser fingerprint")
    new_device_untrusted_share: float = P(0.25, "assumption: new honest device not confirmed")
    supplier_iban_change_share: float = P(0.05, "assumption: supplier honestly changed bank during the period")
    supplier_iban_change_vop_close: float = P(0.15, "assumption: on an honest change VoP CLOSE_MATCH")
    vop_retail: dict[str, float] = P(
        {"CLOSE_MATCH": 0.08, "NO_MATCH": 0.05},
        "borrowed from EU: eu.vop.outcome_shares_q2_2026 (low) close 16.2% / no 15.4%, lu.vop.outcome_shares_initial "
        "(medium) 19%/14%, eu.vop.outcome_shares_launch_worldline (medium) 25%/14%. These shares cover all requests, "
        "including business payments (trade names ≠ legal name) and the first weeks of VoP. For a retail payer "
        "(friends, landlord, utilities — saved recipients) we take half the EU average: 8% / 5%. "
        "Was 4% / 1% (data-spec) — 3–15 times below any data")
    vop_business: dict[str, float] = P(
        {"CLOSE_MATCH": 0.16, "NO_MATCH": 0.14},
        "borrowed from EU: for business payers (SME and BUSINESS accounts of the self-employed) — the EU average "
        "eu.vop.outcome_shares_q2_2026 (low) and lu.vop.outcome_shares_initial (medium): suppliers are paid by "
        "legal names that differ from trade names; the EU average is itself a mix where business dominates by count")
    vop_override_share: float = P(0.5, "data-spec assumptions: the customer confirms half, cancels the rest "
                                       "(gaps: the share 'despite the warning' is not published). The VoP result is "
                                       "a property of the customer–recipient pair; the decision is made on the pair's first payment, "
                                       "after that the customer confirms the familiar recipient (assumption)")
    on_call_share: float = P(0.02, "data-spec assumptions: honest calls on 2% of app payments")
    remote_access_share: float = P(0.004, "assumption: honest remote access (support, IT)")
    screen_sharing_share: float = P(0.006, "assumption")
    password_reset_share: float = P(0.01, "assumption")
    iban_pasted_new_payee: float = P(0.55, "assumption: new recipient's IBAN pasted")
    new_payee_added_in_session: float = P(0.8, "assumption: new honest recipient added right in the session")
    no_payee_record_new: float = P(
        0.30, "assumption: a new honest recipient is paid via a 'one-off transfer' — IBAN typed or pasted, "
        "recipient not saved (no payees record for the first or repeat payments). No Cyprus share (gaps)")
    no_payee_record_established: float = P(
        0.15, "assumption: a usual recipient (family, landlord) is paid without a saved record — "
        "repeated from history or by typing the IBAN. No Cyprus share (gaps)")
    round_amount_p2p: float = P(0.5, "assumption: round amounts in P2P")
    instant_share: float = P(
        0.32, "fact cy.payments.sct_inst.share_of_ct_count (high, CY H2 2025): ~32% of transfers are SEPA Instant")
    abroad_ip_share: float = P(0.03, "assumption: session from abroad (travel)")
    honest_cancel_share: float = P(0.004, "assumption: honest cancellations without a reason (UNKNOWN)")
    dispute_share: float = P(0.0008, "assumption: complaint about an honest purchase → DISPUTE")
    false_claim_share: float = P(0.0003, "assumption: false complaint → FALSE_CLAIM")
    honest_crypto_passthrough_share: float = P(0.02, "assumption: honest employees quickly move salary to an exchange")
    student_many_senders_share: float = P(0.15, "assumption: students with frequent small incoming transfers (group collections)")
    sme_regular_payers: tuple[int, int] = P((10, 40), "data-spec invariants: SME have 10–40 regular payers")
    tourism_new_senders_per_week: float = P(4.0, "assumption: new senders for tourism businesses")


@dataclass
class BankScore:
    available_share: float = P(0.7, "assumption: share of payments with a bank fraud-system score (the field is optional, "
                                    "null in control cases — the model must see missing values in training)")
    honest_noise_share: float = P(0.5, "data-spec assumptions: noise 0–0.1 for half of honest ones")
    honest_noise_max: float = P(0.1, "data-spec assumptions")
    honest_tail_share: float = P(0.04, "assumption: honest false alarms of the bank fraud system 0.1–0.6")
    fraud_range: tuple[float, float] = P((0.0, 0.3), "data-spec assumptions: 0–0.3 for fraudulent ones")
    fraud_zero_share: float = P(0.35, "assumption: part of fraud not scored above 0 by the bank fraud system")


# ---------------------------------------------------------------------------
# Fraud
# ---------------------------------------------------------------------------


@dataclass
class Scheme:
    """Parameters of one scheme. Probabilities are per payment or case; ``src`` says where fields come from."""

    share_of_cases: float = 0.1
    min_cases_per_1000: float = 0.0
    victim_weights: dict[str, float] = field(default_factory=dict)
    invoice_factor: tuple[float, float] = (0.8, 1.4)  # INVOICE: amount = typical payment to the supplier × multiplier
    invoice_pick_large: bool = False  # INVOICE: supplier picked weighted by typical amount (large invoices get swapped)
    wealth_weight: float = 0.0  # assumption: how much more often the victim has savings (weight ×(1+w)); 0 = ignore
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


# Shared notes for scheme fields.
_INSTANT = ("computed from cy.fraud.instant_credit_transfer.h2_2025 and cy.fraud.credit_transfer.h2_2025 (high): "
            "instant fraud rate by value is twice the regular one with instant at 9% of value → ~16.5% of fraud value; "
            "with an average fraudulent instant of €3,400 and an average fraudulent transfer of €6,300 this is ~30% by count")
_SHARE = ("borrowed from UK uk.app.by_type.2025.share_by_count (medium); type mapping: {m}. "
          "No structure for Cyprus/EU (gaps); in Cyprus fewer purchases go via transfer, and the average fraudulent "
          "transfer is higher")
_AMOUNT = "borrowed from UK uk.app.by_type.2025.avg_loss_per_case (medium): £{gbp} per case × 1.17 €/£ (rate is an assumption)"
_ASSUME = "assumption (data-spec 'Scenarios' / previous generator version)"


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
            src={"share_of_cases": _SHARE.format(m="impersonation_police_bank 2.43%"),
                 "min_cases_per_1000": "INFLATED: case count floor for ≥50 labelled payments of the scheme in valid/test of model 2",
                 "balance_share": "data-spec 70–95% of balance; the amount's order of magnitude is checked against cy.fraud.credit_transfer.h2_2025 "
                                  "(€6,300 per fraudulent transfer, high) and nl.bank_helpdesk_fraud.2025 (€4,373 per victim, medium)",
                 "on_call/new_device/limit_raised": "data-spec 'SAFE_ACCOUNT features'", "instant": _INSTANT,
                 "other": _ASSUME},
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
            src={"share_of_cases": _SHARE.format(m="investment 6.0%"),
                 "amount/growth": _AMOUNT.format(gbp="14,873") + "; first payment €250–2,000 × growth 1.2–2.0 "
                                  "≈ €17k per case before capping by balance",
                 "victim_weights": "borrowed from UK uk.victim_age.investment.barclays_2024 (low): 48% of claims aged 21–40 "
                                   "— employees more often than pensioners",
                 "span_days": "data-spec 2–6 weeks (investment duration — gaps)", "instant": _INSTANT,
                 "other": _ASSUME},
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
            src={"share_of_cases": _SHARE.format(m="romance 2.55%"),
                 "min_cases_per_1000": "INFLATED: case count floor for model 2",
                 "payments": "borrowed from UK uk.app.romance.payments_per_case (medium): 9.7 payments per case → 6–14, mean 10",
                 "span_days": "borrowed from UK uk.romance.tsb.payment_span_days (low): 62 days from first to last → 40–84",
                 "amount/growth": _AMOUNT.format(gbp="6,188") + "; ≈ €7.2k per case, ~€730 per payment",
                 "victim_weights": "borrowed from UK uk.victim_age.romance.lloyds_2025_26 (low): 24% of victims aged 18–34, "
                                   "55% of losses among 65+ — pensioners by value, young people by count",
                 "instant": _INSTANT, "other": _ASSUME},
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
            src={"share_of_cases": _SHARE.format(m="invoice_mandate 0.93% + ceo 0.08%"),
                 "min_cases_per_1000": "INFLATED: case count floor for model 2 (actually ~1% of cases)",
                 "amount": "amount — typical payment to this supplier ×0.8–1.4; checked against " + _AMOUNT.format(gbp="17,918"),
                 "instant": _INSTANT, "other": _ASSUME},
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
            src={"share_of_cases": _SHARE.format(m="purchase 70.9%") + " (UK-specific share: marketplaces without cards)",
                 "dest": "assumption, checked against eea.fraud.credit_transfer.cross_border_share (high): 13–21% of "
                         "fraudulent transfers by count go abroad → for the most common scheme EMI (LT) 15%",
                 "amount/growth": _AMOUNT.format(gbp="672") + "; ≈ €790 per case",
                 "instant": _INSTANT, "other": _ASSUME},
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
            src={"share_of_cases": _SHARE.format(m="advance_fee 9.71% + impersonation_other 7.43%"),
                 "amount/growth": "borrowed from UK uk.app.by_type.2025.avg_loss_per_case (medium): weighted by count "
                                  "advance_fee £2,425 and impersonation_other £2,002 → £2,242 × 1.17 ≈ €2.6k per case",
                 "instant": _INSTANT, "other": _ASSUME},
        ),
    }


@dataclass
class Fraud:
    schemes: dict[str, Scheme] = field(default_factory=_schemes, metadata={"src": "group"})
    cases_per_1000_customers: float = P(
        100.0, "INFLATED: cases per 1000 customers over the period (225 days), before per-scheme floors. Actual: UK ~4.5 "
        "APP cases per 1000 adults per year (computed from uk.app.total.2025: 248,070 cases; UK population ~55M "
        "adults — assumption), Cyprus ~0.8 fraudulent transfers per 1000 adults per year (computed from "
        "cy.fraud.credit_transfer.h1_2025/h2_2025: 347 + 317 transfers / 805k)")
    gbp_eur: float = P(1.17, "assumption: £→€ rate for checking amounts against UK Finance (no rate in findings)")
    previous_victim_multiplier: float = P(2.5, "assumption: repeat victims ('we'll get your money back')")
    no_payee_record_share: float = P(
        0.30, "assumption: the victim pays the fraudster without saving the recipient (IBAN from a message pasted into "
        "a one-off transfer). As with new honest recipients (no_payee_record_new): a missing record alone must not "
        "distinguish fraud from an honest payment — otherwise the model learns 'no record = honest'")
    split_share: float = P(0.30, "data-spec: SAFE_ACCOUNT 2–3 transfers in a row ~30%")
    analyst_lag_days: tuple[float, float] = P((0.5, 5.0), "assumption: from complaint to analyst label")
    complaint_delay_sigma: float = P(0.8, "assumption: lognormal complaint delay (median is per scheme; "
                                          "no distribution anywhere — gaps)")
    weak_signal_scale: float = P(1.0, "profile: multiplier for scheme feature probabilities (1 = as in data-spec)")


def scheme_rates(fp: Fraud) -> dict[str, float]:
    """Cases per 1000 customers by scheme: overall rate × scheme share, no lower than the scheme floor."""
    tot = sum(s.share_of_cases for s in fp.schemes.values()) or 1.0
    return {k: max(fp.cases_per_1000_customers * s.share_of_cases / tot, s.min_cases_per_1000)
            for k, s in fp.schemes.items()}


@dataclass
class Mules:
    share_of_customers: float = P(
        0.015, "data-spec volumes: mules ~1.5% of customers (no share of mules among accounts anywhere — gaps)")
    age_band_shares: dict[str, float] = P(
        {"18-25": 0.328, "26-39": 0.392, "40-49": 0.156, "50-60": 0.0725, "61-95": 0.0145},
        "borrowed from UK uk.mules.age_profile_offboarded (high, FCA 2025): 18–25 32.8%, 26–39 39.2%, 40–49 15.6% "
        "(37,274 / 238,396); remaining 50+ (8.7%) split 5:1 by uk.mules.age_share_cifas_2019 (high: 51–60 5%, 61+ 1%). "
        "Check: uk.mules.age_share_cifas_h1_2026 — 57% under 30",
    )
    student_weight_in_band: float = P(
        2.0, "assumption: within the age band students are recruited twice as often (data-spec 'students')")
    tenure_shares: dict[str, float] = P(
        {"new_account": 0.214, "recent_3_6m": 0.111, "recent_6_12m": 0.120, "old_1_2y": 0.101, "old_2y_plus": 0.454},
        "computed from uk.mules.account_tenure_at_offboarding (high, FCA 2025): retail_bank_share_over_2y 45.4% — "
        "'old account recruited later'; 1–2 years 10.1% — assumption (between 52.9% older than a year across all "
        "firms and 45.4% at banks); under a year (44.5%) split as for all firms 22.7 : 11.8 : 12.7 (≤3 / 3–6 / 6–12 months)",
    )
    new_account_lead_days: tuple[float, float] = P(
        (2.0, 90.0), "new_account scenario: account opened 2–90 days before activity (≤3 months — same FCA record)")
    active_days: tuple[float, float] = P((3.0, 25.0), "assumption: activity duration")
    external_victim_inflows: float = P(6.0, "assumption: average number of incoming transfers from victims at other banks")
    external_inflow_amount: tuple[float, float] = P(
        (200.0, 9000.0), "assumption (log-uniform, mean ~€2.3k); check: eu.mules.emma9_results — "
        "~€9.3k reported losses per mule (high, computed)")
    dwell_minutes_median: float = P(
        45.0, "borrowed from UK uk.mules.onward_transfer.channel_split (medium): 'more than half leaves within an hour' → median < 60 min")
    passthrough_share: tuple[float, float] = P(
        (0.85, 0.98), "borrowed from UK uk.mules.dwell_time.share_value_remaining_after_24h (low): < 15% of value remains after 24 h")
    cashout_dest: dict[str, float] = P(
        {"crypto": 0.27, "emi": 0.18, "boc_mule": 0.12, "foreign_person": 0.13, "card": 0.20, "cash": 0.10},
        "borrowed from UK uk.mules.onward_transfer.channel_split (medium): transfers 57%, debit card 20%, "
        "cash 10%, other 13% (assigned to transfers → 70%). Within transfers crypto ~27% "
        "(uk.app.cashout.crypto_exchange_losses, low), the rest is an assumption; chains — uk.mules.hops_before_cashout (high, mode 2)",
    )
    shared_device_share: float = P(0.35, "assumption: mule controlled from a shared device")
    herder_cluster_size: tuple[int, int] = P((2, 4), "assumption: accounts on one mule herder's device")
    device_added_share: float = P(0.25, "assumption: new device before activity")
    remittance_salary_share: float = P(0.15, "assumption: 'salary' in the reference of incoming transfers (fake job)")
    detected_share: float = P(0.75, "assumption: share of mules confirmed by AML before the end of the period")
    aml_detect_days: tuple[float, float] = P((2.0, 20.0), "assumption: from activity start to AML alert")
    review_lag_days: tuple[float, float] = P((0.2, 3.0), "assumption: from complaint/alert to decision")
    not_mule_per_mule: float = P(4.0, "assumption: false AML alerts (NOT_MULE) per confirmed mule")
    not_mule_persona_floor: float = P(0.2, "assumption: weight in choosing false alerts = mule weight + floor")
    not_mule_tenure_floor: float = P(0.02, "assumption: account tenure of closed alerts follows mule tenure (+floor)")
    not_mule_business_weight: float = P(0.1, "assumption: AML alerts on business accounts are rare (mules are retail)")
    not_mule_lookalike_boost: float = P(3.0, "assumption: alerts more often on accounts with many senders / tourism")
    mule_dismissed_before_share: float = P(0.2, "assumption: share of mules with an earlier closed alert (NOT_MULE)")

@dataclass
class Sdk:
    app_sdk_share: float = P(0.80, "assumption: share of app sessions with our SDK")
    web_paste_known_share: float = P(0.8, "assumption: IBAN paste is visible in the browser")
    ios_signals: bool = P(
        False, "assumption: on iOS the SDK also sees calls (CXCallObserver reports call state without permissions) and "
        "screen capture (UIScreen.isCaptured). False — signals only on Android with SDK (previous behaviour)")
    vpn_known: bool = P(False, "models-and-features: VPN is a paid service, postponed → null")


@dataclass
class Refdata:
    """Institution directory by the bank code in the IBAN; each record has its own ``src`` note."""

    banks: list[dict[str, Any]] = P(
        [
            {"code": "CY:002", "country": "CY", "bic": "BCYPCY2N", "name": "Bank of Cyprus", "type": "BANK", "weight": 0.0,
             "src": "fact ref.institution.bank_of_cyprus (high)"},
            {"code": "CY:005", "country": "CY", "bic": "HEBACY2N", "name": "Eurobank Limited", "type": "BANK", "weight": 0.55,
             "src": "fact ref.institution.eurobank_limited_ex_hellenic (high): former Hellenic Bank, code 005; weight — assumption"},
            {"code": "CY:018", "country": "CY", "bic": "ERBKCY2N", "name": "Eurobank Cyprus", "type": "BANK", "weight": 0.10,
             "src": "fact ref.institution.eurobank_cyprus_legacy (low): pre-merger code; weight — assumption"},
            {"code": "CY:009", "country": "CY", "bic": "ABKLCY2N", "name": "Alpha Bank Cyprus", "type": "BANK", "weight": 0.12,
             "src": "fact ref.institution.alpha_bank_cyprus (low): BIC; IBAN code unknown — 009 is a placeholder"},
            {"code": "CY:006", "country": "CY", "bic": "NBGRCY2N", "name": "National Bank of Greece (Cyprus)", "type": "BANK", "weight": 0.06,
             "src": "fact ref.cy_credit_institutions.cbc_register (high): institution; code and BIC are placeholders"},
            {"code": "CY:115", "country": "CY", "bic": "ANCOCY2N", "name": "Ancoria Bank", "type": "BANK", "weight": 0.05,
             "src": "fact ref.cy_credit_institutions.cbc_register (high): institution; code and BIC are placeholders"},
            {"code": "CY:004", "country": "CY", "bic": "CYDBCY2N", "name": "Cyprus Development Bank", "type": "BANK", "weight": 0.04,
             "src": "fact ref.cy_credit_institutions.cbc_register (high): institution; code and BIC are placeholders"},
            {"code": "CY:050", "country": "CY", "bic": "SOGECY2N", "name": "Societe Generale Bank-Cyprus", "type": "BANK", "weight": 0.04,
             "src": "fact ref.cy_credit_institutions.cbc_register (high): institution; code and BIC are placeholders"},
            {"code": "CY:019", "country": "CY", "bic": "HFICCY2N", "name": "Housing Finance Corporation", "type": "BANK", "weight": 0.0,
             "src": "fact ref.institution.housing_finance_corporation (low): BIC; code is a placeholder; loans only — weight 0"},
            {"code": "CY:080", "country": "CY", "bic": "CYPAYCY2", "name": "CyPay EMI", "type": "EMI", "weight": 0.0,
             "src": "placeholder: CY has 38 payment and e-money institutions (fact cy.payments.payment_emoney_institutions, high), no codes"},
            {"code": "GR:011", "country": "GR", "bic": "ETHNGRAA", "name": "Greek Bank A", "type": "BANK", "weight": 0.35, "src": "placeholder"},
            {"code": "GR:017", "country": "GR", "bic": "PIRBGRAA", "name": "Greek Bank B", "type": "BANK", "weight": 0.25, "src": "placeholder"},
            {"code": "DE:10010010", "country": "DE", "bic": "PBNKDEFF", "name": "German Bank", "type": "BANK", "weight": 0.10, "src": "placeholder"},
            {"code": "DE:10011001", "country": "DE", "bic": "NTSBDEB1", "name": "N26 Bank", "type": "NEOBANK", "weight": 0.10,
             "src": "fact ref.institution.n26 (high)"},
            {"code": "GB:MONZ", "country": "GB", "bic": "MONZGB2L", "name": "UK Bank", "type": "BANK", "weight": 0.10, "src": "placeholder"},
            {"code": "LT:32500", "country": "LT", "bic": "REVOLT21", "name": "Revolut Bank UAB", "type": "NEOBANK", "weight": 0.0,
             "src": "fact ref.institution.revolut (high); that CY residents get an LT IBAN is not confirmed"},
            {"code": "LT:35000", "country": "LT", "bic": "EVIULT2V", "name": "Paysera LT UAB", "type": "EMI", "weight": 0.0,
             "src": "fact ref.institution.paysera (high)"},
            {"code": "LT:39809", "country": "LT", "bic": "UAPALT22", "name": "UAB PayrNet", "type": "EMI", "weight": 0.0,
             "src": "fact ref.lt_codes.selected (high); EMI type is our classification"},
            {"code": "LT:31300", "country": "LT", "bic": "BZENLT22", "name": "UAB ZEN.COM", "type": "EMI", "weight": 0.0,
             "src": "fact ref.lt_codes.selected (high)"},
            {"code": "LT:37400", "country": "LT", "bic": "CNUALT21", "name": "UAB ConnectPay", "type": "EMI", "weight": 0.0,
             "src": "fact ref.lt_codes.selected (high)"},
            {"code": "BE:967", "country": "BE", "bic": "TRWIBEB1", "name": "Wise Europe SA", "type": "EMI", "weight": 0.0,
             "src": "fact ref.institution.wise (medium)"},
            {"code": "NL:BUNQ", "country": "NL", "bic": "BUNQNL2A", "name": "bunq B.V.", "type": "NEOBANK", "weight": 0.0,
             "src": "fact ref.institution.bunq (high)"},
            {"code": "MT:PAYS", "country": "MT", "bic": "PAYSMTM1", "name": "Malta EMI", "type": "EMI", "weight": 0.0, "src": "placeholder"},
            {"code": "LT:39100", "country": "LT", "bic": "CXCHLT21", "name": "Coin Exchange UAB", "type": "CRYPTO_VASP", "weight": 0.0,
             "src": "placeholder: real exchanges have no IBANs of their own, top-ups go through partner banks/EMIs "
                    "(ref.institution.crypto_com, low) — the CRYPTO_VASP type cannot be inferred from the bank code in production"},
            {"code": "EE:77", "country": "EE", "bic": "BTXEEE22", "name": "Bitbridge OU", "type": "CRYPTO_VASP", "weight": 0.0, "src": "placeholder (see LT:39100)"},
            {"code": "MT:CRYP", "country": "MT", "bic": "CRYPMTM1", "name": "Crypto Malta Ltd", "type": "CRYPTO_VASP", "weight": 0.0, "src": "placeholder (see LT:39100)"},
            {"code": "RO:BTRL", "country": "RO", "bic": "BTRLRO22", "name": "Romanian Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
            {"code": "BG:UNCR", "country": "BG", "bic": "UNCRBGSF", "name": "Bulgarian Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
            {"code": "PL:1020", "country": "PL", "bic": "BPKOPLPW", "name": "Polish Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
            {"code": "UA:305299", "country": "UA", "bic": "PBANUA2X", "name": "Ukrainian Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
            {"code": "GE:TB", "country": "GE", "bic": "TBCBGE22", "name": "Georgian Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
            {"code": "PK:MEZN", "country": "PK", "bic": "MEZNPKKA", "name": "Pakistani Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
            {"code": "IL:010", "country": "IL", "bic": "LUMIILIT", "name": "Israeli Bank", "type": "BANK", "weight": 0.0, "src": "placeholder"},
        ],
        "directory 'bank code → institution type': ref.* facts where available (src mark on the entry), "
        "otherwise placeholder; weight — bank choice for honest CY recipients (no market shares — assumption)",
    )
    euro_countries: list[str] = P(["CY", "GR", "DE", "LT", "EE", "MT", "BE", "NL"], "VoP exists only in the euro area")
    sepa_countries: list[str] = P(
        ["CY", "GR", "DE", "LT", "EE", "MT", "BE", "NL", "GB", "RO", "BG", "PL"], "SEPA; the rest — SWIFT"
    )
    expat_country_weights: dict[str, float] = P(
        {"GR": 0.047, "RO": 0.022, "GB": 0.020, "BG": 0.018, "UA": 0.008, "GE": 0.006, "PK": 0.006, "PL": 0.006},
        "fact cy.census2021.citizenship (high): GR 4.7%, RO 2.2%, UK 2.0%, BG 1.8%; UA/GE/PK/PL — assumption; "
        "SY 1.4% and RU 1.3% are not modelled (no IBAN/SEPA in the world)",
    )
    foreign_person_countries: dict[str, float] = P(
        {"GB": 0.25, "DE": 0.15, "GR": 0.15, "RO": 0.1, "BG": 0.1, "PL": 0.1, "UA": 0.05, "IL": 0.05, "GE": 0.05},
        "assumption: banks of 'foreign private individuals' (romance, fraudsters)",
    )
    names: str = P(
        "findings", "first names and surnames — facts ref.names.cy_surnames_top60, ref.names.cy_first_names_male/female "
        "(medium, Forebears) weighted by frequency (refdata.py); utilities — ref.payees.cy_electricity, "
        "ref.payees.cy_water_local_gov, ref.payees.cy_telecoms (high)")


# ---------------------------------------------------------------------------
# Root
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
# Overrides, profiles, report
# ---------------------------------------------------------------------------


def _set_path(obj: Any, path: list[str], value: Any) -> None:
    head, rest = path[0], path[1:]
    if dataclasses.is_dataclass(obj):
        names = {f.name for f in dataclasses.fields(obj)}
        if head not in names:
            raise KeyError(f"unknown parameter {head!r} in {type(obj).__name__}; available: {sorted(names)}")
        cur = getattr(obj, head)
        if rest:
            _set_path(cur, rest, value)
        elif dataclasses.is_dataclass(cur) and isinstance(value, dict):
            apply_overrides(cur, value)
        elif isinstance(cur, dict) and isinstance(value, dict) and cur and dataclasses.is_dataclass(next(iter(cur.values()))):
            for k, v in value.items():
                if k not in cur:
                    raise KeyError(f"unknown scheme {k!r}")
                apply_overrides(cur[k], v)
        else:
            if isinstance(cur, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(obj, head, value)
    elif isinstance(obj, dict):
        if head not in obj:
            raise KeyError(f"unknown key {head!r}; available: {sorted(obj)}")
        if rest:
            _set_path(obj[head], rest, value)
        elif dataclasses.is_dataclass(obj[head]) and isinstance(value, dict):
            apply_overrides(obj[head], value)
        else:
            obj[head] = value
    else:
        raise KeyError(f"cannot set {head!r} on {type(obj).__name__}")


def apply_overrides(params: Any, overrides: dict[str, Any]) -> Any:
    """Override fields: a nested dict or dotted keys (``fraud.schemes.ROMANCE.on_call``)."""
    for key, value in overrides.items():
        if key.startswith("_"):
            continue  # comments in the json
        path = key.split(".")
        if len(path) == 1 and isinstance(value, dict) and dataclasses.is_dataclass(params):
            cur = getattr(params, key, None)
            if dataclasses.is_dataclass(cur):
                apply_overrides(cur, value)
                continue
        _set_path(params, path, value)
    return params


# Shift profiles: a deviation from the calibrated base in a plausible direction, not a breakage.
PROFILES: dict[str, dict[str, Any]] = {
    "base": {},
    # Shift 1, "another country / another year": a scheme mix closer to Cyprus and the EU (few purchases via
    # transfer, more expensive impersonation and investment: the average fraudulent transfer in Cyprus is €5.5–8k,
    # cy.fraud.credit_transfer.h2_2025; investment +55% year on year, uk.app.h1_2025.totals), fraudsters have
    # adapted (weaker indicators, VoP on impersonation is more often MATCH), no bank fraud system; mules are
    # more often old recruited accounts, cash out slower, are older (FCA: ages 40–59 +61% by 2023).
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
    # Shift 2, "another bank / region in a couple of years": older customers and more foreigners (Paphos:
    # 40% foreigners, cy.census2021.foreign_share_by_district), the elderly use digital banking more often,
    # VoP at an early stage (eu.vop.outcome_shares_launch_worldline: close 25%), less SDK, more
    # honest "fraud-like" payments.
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
        raise KeyError(f"unknown profile {profile!r}; available: {sorted(PROFILES)}")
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
    """All parameters with their values and "where from" notes (for generator_report.json)."""
    if dataclasses.is_dataclass(p):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(p):
            v = getattr(p, f.name)
            src = f.metadata.get("src")
            if dataclasses.is_dataclass(v) or (isinstance(v, dict) and v and dataclasses.is_dataclass(next(iter(v.values())))):
                out[f.name] = params_report(v)
            elif src and src != "group":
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
