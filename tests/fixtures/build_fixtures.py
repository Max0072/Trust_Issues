"""Builds samples of the six artifacts in tests/fixtures/. The output is committed as files.

Run: ``uv run python tests/fixtures/build_fixtures.py``. Deterministic (seed 7).

What it writes:

* ``upload/`` — an upload in upload form (IBAN in clear text): all 9 entities + control_cases.json;
* ``data/`` — a ready TI_DATA_DIR:
  - ``datasets/ds_0001/`` — a dataset version (stored form, manifest, labels, control_cases);
  - ``features/ft_0001`` (payments, without mule), ``ft_0002`` (accounts), ``ft_0003`` (accounts + mule_score),
    ``ft_0004`` (payments with mule_score);
  - ``models/mule-0001``, ``fraud-0001``, ``scam_type-0001`` — real tiny CatBoost packages;
  - ``config/decision/dc-0001.json``; ``decisions/2026-11-26.jsonl``; ``labels/labels_0001.parquet``;
  - ``registry/registry.json`` (three CHAMPIONs, dc-0001 active); ``training_runs/tr_0001.json``;
* ``fixture_info.json`` — the samples' HMAC key (not a secret) and key identifiers.

Phase 2 modules are not used: everything is built from ti.contracts, numpy, pandas, catboost.
"""

from __future__ import annotations

import json
import math
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from ti.contracts import (
    ACCOUNT_LABEL_COLUMNS,
    ACCOUNT_SIGNAL_COLUMNS,
    CAT_MISSING,
    DEMO_PERSONAS,
    FEATURE_SET_VERSION,
    MARIA_SAVINGS_ACCOUNT_ID,
    PAYMENT_LABEL_COLUMNS,
    AccountAction,
    AccountPolicy,
    AccountThreshold,
    Action,
    ActiveRelease,
    AnswerOption,
    Budgets,
    ChallengePolicy,
    CheckResult,
    ControlCase,
    ControlCaseResult,
    ControlCaseSet,
    MANIFEST_FILE,
    DatasetManifest,
    DatasetPurpose,
    DatasetStatus,
    Decision,
    DecisionConfig,
    DecisionMode,
    DecisionRecord,
    EntityFile,
    EntityReport,
    FeatureImportance,
    FeatureKind,
    FeatureTableManifest,
    FlowId,
    LabelRow,
    LabelSource,
    Metrics,
    ModelEntry,
    ModelName,
    ModelPackageManifest,
    ModelStatus,
    ModelTask,
    ModelVersions,
    OverrideCode,
    PaymentAction,
    PaymentFacts,
    PaymentRequest,
    Period,
    Prediction,
    Question,
    Reason,
    ReasonCode,
    RegistryEvent,
    ReliabilityBin,
    RegistryState,
    ScamType,
    ScamTypeGuess,
    SegmentMatch,
    SegmentPolicy,
    SessionInfo,
    SplitInfo,
    SubjectType,
    Threshold,
    TrainingReport,
    TrainingRun,
    TrainingRunStatus,
    ValidationReport,
    append_decision_records,
    redact_control_cases,
    redact_decision_record,
    categorical_feature_names,
    dataset_entity_path,
    fact_columns,
    feature_names,
    format_model_version,
    hash_iban,
    iban_bank_code,
    iban_country,
    iban_key_fingerprint,
    payment_facts_to_row,
    render_reason_text,
    write_control_cases,
    write_dataset_manifest,
    write_decision_config,
    write_entity,
    write_feature_table,
    write_json,
    write_labels,
    write_model_manifest,
    write_training_report,
)
from ti.contracts import features as F
from ti.contracts import paths as P

HERE = Path(__file__).resolve().parent
UPLOAD = HERE / "upload"
DATA = HERE / "data"
IBAN_KEY = b"ti-fixture-iban-key"
DATASET_ID = "ds_0001"
SERVING_DATASET_ID = "ds_0002"
UTC = timezone.utc
T0 = datetime(2026, 9, 1, tzinfo=UTC)  # start of the sample history
T_END = datetime(2026, 11, 26, 23, 0, tzinfo=UTC)  # end of the history
AS_OF_CASES = datetime(2026, 11, 27, 0, 0, tzinfo=UTC)
CREATED = datetime(2026, 11, 27, 6, 0, tzinfo=UTC)
VERSIONS = ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
CONFIG_VERSION = "dc-0001"
RUN_ID = "tr_0001"

rng = np.random.default_rng(7)
# Features added after the first build take their values from their own stream: the main rng is drawn
# in the original order, so the other samples (account features, the mule model, mule_score) do not
# change when a feature is added. A new feature goes at the end of the tuple (seed = its position).
_LATER_FEATURES = ("payee_prior_payments_180d", "days_since_first_payment_to_payee")  # fs-1.3
_later_rng = {name: np.random.default_rng([7, 1000 + i]) for i, name in enumerate(_LATER_FEATURES)}


def ts(days: float, hours: float = 10.0) -> datetime:
    return T0 + timedelta(days=days, hours=hours)


def cy_iban(n: int, bank: str = "002") -> str:
    return f"CY{10 + n % 89:02d}{bank}00128{n:016d}"


def foreign_iban(country: str, bank: str, n: int) -> str:
    return f"{country}{20 + n % 79:02d}{bank}{n:012d}"


# ===========================================================================
# Entities (upload form)
# ===========================================================================

MARIA, ANDREAS, STUDENT = (DEMO_PERSONAS[k] for k in ("maria", "andreas", "mule_student"))
SUPPLIER_TIN = {"Olive Supplies Ltd": "CY-10035612L"}
ANDREAS_NEW_IBAN_DATA = cy_iban(778, bank="005")
"""New IBAN of «Olive Supplies» in the data (pmt_0032); the control case uses a different one, cy_iban(777)."""
ANDREAS_NEW_IBAN_PAYMENT = "pmt_0032"


def build_entities() -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, str]]:
    customers: list[dict] = []
    accounts: list[dict] = []
    devices: list[dict] = []

    def add_customer(cid: str, ctype: str, age: int, emp: str, income: str, channel: str, name: str,
                     since: date, digital: date | None, mode: str = "STANDARD", **kw) -> None:
        ev = datetime(since.year, since.month, since.day, tzinfo=UTC)
        customers.append(dict(
            customer_id=cid, customer_type=ctype, age=age, customer_since=since, residency_country="CY",
            kyc_risk_rating=kw.get("kyc", "LOW"), employment_status=emp, income_band_monthly_eur=income,
            primary_channel=channel, digital_since=digital, self_declared_vulnerability=kw.get("sdv", False),
            protection_mode=mode, trusted_contact_id=kw.get("tc"), previous_fraud_victim=kw.get("pfv", False),
            display_name=name, event_time=ev, known_at=ev,
        ))

    add_customer(MARIA.customer_id, "RETAIL", 78, "RETIRED", "1000-2500", "BRANCH", MARIA.display_name,
                 date(1995, 4, 3), date(2026, 5, 20), tc="tc_nikos")
    add_customer(ANDREAS.customer_id, "RETAIL", 41, "SELF_EMPLOYED", "5000+", "MOBILE", ANDREAS.display_name,
                 date(2012, 6, 1), date(2014, 1, 10))
    add_customer(STUDENT.customer_id, "RETAIL", 20, "STUDENT", "<1000", "MOBILE", STUDENT.display_name,
                 date(2026, 11, 17), date(2026, 11, 17))
    archetypes = [
        ("RETAIL", "EMPLOYED", "2500-5000", "MOBILE"),
        ("RETAIL", "RETIRED", "1000-2500", "BRANCH"),
        ("RETAIL", "STUDENT", "<1000", "MOBILE"),
        ("SME", "SELF_EMPLOYED", "5000+", "WEB"),
        ("RETAIL", "EMPLOYED", "1000-2500", "WEB"),
    ]
    for i in range(1, 22):
        ctype, emp, inc, ch = archetypes[i % len(archetypes)]
        age = {"RETIRED": 66 + i % 20, "STUDENT": 19 + i % 5}.get(emp, 28 + (i * 3) % 30)
        add_customer(f"cust_r{i:02d}", ctype, age, emp, inc, ch, f"Customer {i}", date(2010 + i % 15, 1 + i % 12, 1),
                     None if i % 7 == 0 else date(2020, 1 + i % 12, 1),
                     mode="ENHANCED" if i == 4 else "STANDARD", kyc=["LOW", "MEDIUM", "HIGH"][i % 3],
                     pfv=(i == 9), sdv=(i == 4))

    acc_iban: dict[str, str] = {}

    def add_account(aid: str, cid: str, atype: str, balance: float, opened: date, n: int, **kw) -> None:
        iban = cy_iban(n)
        acc_iban[aid] = iban
        ev = datetime(opened.year, opened.month, opened.day, tzinfo=UTC)
        accounts.append(dict(
            account_id=aid, customer_id=cid, iban=iban, account_type=atype, currency="EUR", balance=balance,
            opened_at=opened, daily_limit=kw.get("limit", 5000.0), limit_changed_at=kw.get("limit_at"),
            event_time=ev, known_at=T_END,
        ))

    add_account(MARIA.account_id, MARIA.customer_id, "CURRENT", 2400.0, date(1995, 4, 3), 1)
    add_account(MARIA_SAVINGS_ACCOUNT_ID, MARIA.customer_id, "SAVINGS", 56000.0, date(2001, 2, 1), 2)
    add_account(ANDREAS.account_id, ANDREAS.customer_id, "BUSINESS", 145000.0, date(2012, 6, 1), 3, limit=100000.0)
    add_account(STUDENT.account_id, STUDENT.customer_id, "CURRENT", 420.0, date(2026, 11, 17), 4)
    for i in range(1, 22):
        cid = f"cust_r{i:02d}"
        add_account(f"acc_r{i:02d}", cid, "BUSINESS" if i % 5 == 3 else "CURRENT",
                    float(round(rng.uniform(300, 20000), 2)), date(2015 + i % 10, 1 + i % 12, 5), 10 + i,
                    limit_at=ts(60) if i == 6 else None)
    add_account("acc_r05_sav", "cust_r05", "SAVINGS", 12000.0, date(2018, 3, 1), 40)
    add_account("acc_r08_loan", "cust_r08", "LOAN", -8000.0, date(2026, 10, 1), 41)

    for c in customers:
        cid = c["customer_id"]
        plat = "ANDROID" if sum(map(ord, cid)) % 2 else "IOS"
        if cid == MARIA.customer_id:
            plat = "ANDROID"
        first = ts(-30) if cid != STUDENT.customer_id else datetime(2026, 11, 17, 12, tzinfo=UTC)
        devices.append(dict(device_id=f"dev_{cid[5:]}", customer_id=cid, first_seen_at=first, platform=plat,
                            is_trusted=True, remote_access_detected=False, ip_hash=f"ip_{cid[5:]}",
                            event_time=first, known_at=first))
    # Shared device: the student mule and one more customer
    devices.append(dict(device_id="dev_student_mule", customer_id="cust_r03", first_seen_at=ts(80), platform="ANDROID",
                        is_trusted=False, remote_access_detected=None, ip_hash="ip_student_mule",
                        event_time=ts(80), known_at=ts(80)))
    # Maria's new device (appeared before the payment)
    devices.append(dict(device_id="dev_maria_new", customer_id=MARIA.customer_id, first_seen_at=ts(85, 9),
                        platform="ANDROID", is_trusted=False, remote_access_detected=None, ip_hash="ip_maria",
                        event_time=ts(85, 9), known_at=ts(85, 9)))

    # --- payees ---------------------------------------------------------------
    payees: list[dict] = []
    payee_iban: dict[str, str] = {}

    def add_payee(pid: str, cid: str, iban: str, name: str, inst: str = "BANK", bic: str = "BCYPCY2N",
                  own: bool = False, created: datetime | None = None, name_type: str | None = "COMPANY",
                  paid: int = 0, total: float = 0.0, tin: str | None = None, vat: str | None = None) -> None:
        payee_iban[pid] = iban
        created = created or ts(1)
        payees.append(dict(
            payee_id=pid, customer_id=cid, iban=iban, name=name, bank_bic=bic, bank_country=iban[:2],
            institution_type=inst, first_paid_at=(created + timedelta(hours=1)) if paid else None,
            payments_count=paid, total_paid_eur=total, is_own_account=own, created_at=created,
            name_type=name_type, supplier_tin=tin, supplier_vat=vat, supplier_reg_no=None,
            event_time=created, known_at=created,
        ))

    for k, nm in enumerate(["EAC Electricity", "CYTA Telecom", "Water Board Nicosia"]):
        add_payee(f"pay_maria_util{k}", MARIA.customer_id, cy_iban(100 + k), nm, paid=5, total=5 * 80.0)
    for k, nm in enumerate(["Pharmacy Kyriakou", "Pharmacy Ioannou"]):
        add_payee(f"pay_maria_ph{k}", MARIA.customer_id, cy_iban(110 + k), nm, paid=3, total=3 * 45.0)
    add_payee("pay_maria_own", MARIA.customer_id, acc_iban[MARIA_SAVINGS_ACCOUNT_ID], "Maria savings", own=True,
              name_type="PERSON", paid=1, total=500.0)
    # Andreas's suppliers: Olive has a TIN, Limassol a VAT (with spaces: the key is normalized),
    # Nicosia has no details — the key is by name.
    for k, nm in enumerate(["Olive Supplies Ltd", "Limassol Packaging", "Nicosia Logistics"]):
        add_payee(f"pay_andreas_sup{k}", ANDREAS.customer_id, cy_iban(120 + k, bank="005"), nm, paid=6,
                  total=6 * 20000.0, tin=SUPPLIER_TIN["Olive Supplies Ltd"] if k == 0 else None,
                  vat="CY 1004 7733 K" if k == 1 else None)
    for i in range(1, 22):
        cid = f"cust_r{i:02d}"
        if i % 4 == 0:
            add_payee(f"pay_r{i:02d}_c", cid, foreign_iban("LT", "32500", 200 + i), "Crypto Exchange UAB",
                      inst="CRYPTO_VASP", bic="CRYXLT22", created=ts(70))
        else:
            add_payee(f"pay_r{i:02d}_a", cid, cy_iban(200 + i), f"Landlord {i}", name_type="PERSON", paid=2,
                      total=1800.0)
    add_payee("pay_r03_mule", "cust_r03", acc_iban[STUDENT.account_id], "Student Mule", name_type="PERSON",
              created=ts(79))

    # --- transactions -----------------------------------------------------------
    tx: list[dict] = []
    bal: dict[str, float] = {a["account_id"]: a["balance"] for a in accounts}

    def add_tx(tid: str, aid: str, when: datetime, direction: str, amount: float, cp_iban: str, cp_name: str,
               ptype: str = "SEPA_CT", cat: str | None = None, remit: str | None = None, label: str = "LEGIT",
               device: str | None = None) -> None:
        bal[aid] = bal[aid] + (amount if direction == "CREDIT" else -amount)
        tx.append(dict(
            transaction_id=tid, account_id=aid, booking_datetime=when, direction=direction, amount=amount,
            currency="EUR", amount_eur=amount, counterparty_iban=cp_iban, counterparty_name=cp_name,
            payment_type=ptype, category=cat, channel="MOBILE", remittance_info=remit, fraud_label=label,
            device_id=device, balance_after=round(bal[aid], 2), event_time=when, known_at=when + timedelta(seconds=2),
        ))

    n = 0
    for m in range(3):
        n += 1
        add_tx(f"tx_{n:04d}", MARIA.account_id, ts(m * 30, 8), "CREDIT", 1450.0, cy_iban(900), "Social Insurance",
               cat="PENSION")
        for k in range(3):
            n += 1
            add_tx(f"tx_{n:04d}", MARIA.account_id, ts(m * 30 + 3 + k, 11), "DEBIT", 60.0 + 10 * k,
                   payee_iban[f"pay_maria_util{k}"], ["EAC Electricity", "CYTA Telecom", "Water Board Nicosia"][k],
                   cat="UTILITIES", device="dev_maria")
    for m in range(4):
        for k in range(3):
            n += 1
            add_tx(f"tx_{n:04d}", ANDREAS.account_id, ts(m * 21 + k, 9), "DEBIT", float(8000 + 4000 * k + 500 * m),
                   payee_iban[f"pay_andreas_sup{k}"], ["Olive Supplies Ltd", "Limassol Packaging",
                                                       "Nicosia Logistics"][k], cat="SUPPLIER", device="dev_andreas")
    for i in range(1, 22):
        aid = f"acc_r{i:02d}"
        n += 1
        add_tx(f"tx_{n:04d}", aid, ts(i * 3 % 80, 9), "CREDIT", 2200.0, cy_iban(901), "Employer Ltd", cat="SALARY")
        n += 1
        add_tx(f"tx_{n:04d}", aid, ts(i * 3 % 80 + 2, 15), "DEBIT", 150.0 + i * 7, cy_iban(902), "Supermarket",
               ptype="CARD", cat="GROCERIES")
    # Student mule: two small incoming transfers (up to €300)
    for k, sender in enumerate(["acc_r03", "acc_r07"]):
        n += 1
        add_tx(f"tx_{n:04d}", STUDENT.account_id, ts(80 + k, 13), "CREDIT", 250.0 + 20 * k, acc_iban[sender],
               f"Sender {k}", cat="TRANSFER", remit="job payment")
    # Transfer from Maria's savings to her current account (SAVINGS_DRAINED)
    n += 1
    add_tx(f"tx_{n:04d}", MARIA_SAVINGS_ACCOUNT_ID, ts(84, 10), "DEBIT", 45000.0, acc_iban[MARIA.account_id],
           "Maria", ptype="INTERNAL", cat="OWN_TRANSFER")
    n += 1
    add_tx(f"tx_{n:04d}", MARIA.account_id, ts(84, 10), "CREDIT", 45000.0, acc_iban[MARIA_SAVINGS_ACCOUNT_ID],
           "Maria", ptype="INTERNAL", cat="OWN_TRANSFER")
    n += 1
    add_tx(f"tx_{n:04d}", "acc_r08", ts(75, 10), "CREDIT", 8000.0, acc_iban["acc_r08_loan"], "Loan",
           ptype="INTERNAL", cat="LOAN_DISBURSEMENT")

    # --- payments and sessions --------------------------------------------------
    payments: list[dict] = []
    sessions: list[dict] = []
    fraud_plan: dict[str, tuple[str, str | None]] = {}  # payment_id -> (label, scam_type)

    def add_payment(pid: str, cid: str, aid: str, amount: float, iban: str, name: str, when: datetime,
                    vop: str = "MATCH", vop_over: bool = False, ptype: str = "SEPA_INSTANT", device: str | None = None,
                    remit: str | None = None, call: bool | None = None, added: bool = False,
                    label: tuple[str, str | None] | None = None, outcome: str = "EXECUTED",
                    tin: str | None = None) -> None:
        sid = f"ses_{pid[4:]}"
        dev = device or f"dev_{cid[5:]}"
        login = when - timedelta(minutes=int(rng.integers(1, 20)))
        sessions.append(dict(
            session_id=sid, customer_id=cid, device_id=dev, login_at=login, payee_added_in_session=added,
            iban_pasted=added, limit_changed_in_session=False, password_reset_last_7d=False, on_active_call=call,
            remote_access_active=None, screen_sharing_active=None, ip_country="CY", vpn_or_proxy=False,
            session_duration_s=None, amount_pasted=None, event_time=login, known_at=login,
        ))
        payments.append(dict(
            payment_id=pid, customer_id=cid, debtor_account_id=aid, amount=amount, currency="EUR", amount_eur=amount,
            creditor_iban=iban, creditor_name=name, creditor_bic=None, remittance_info=remit, payment_type=ptype,
            vop_result=vop, vop_overridden=vop_over, channel="MOBILE", device_id=dev, session_id=sid,
            requested_at=when, mode="LIVE", bank_fraud_score=float(round(rng.uniform(0, 0.1), 3)), outcome=outcome,
            transaction_id=None, supplier_tin=tin, supplier_vat=None, supplier_reg_no=None,
            event_time=when, known_at=when,
        ))
        if label:
            fraud_plan[pid] = label

    k = 0
    for i in range(1, 22):
        cid, aid = f"cust_r{i:02d}", f"acc_r{i:02d}"
        pid = next(p["payee_id"] for p in payees if p["customer_id"] == cid and p["payee_id"] != "pay_r03_mule")
        k += 1
        add_payment(f"pmt_{k:04d}", cid, aid, float(300 + i * 40), payee_iban[pid], "Payee", ts(10 + i * 3, 12))
    # Fraudulent payments of different schemes
    frauds = [
        ("cust_r02", "acc_r02", 9500.0, foreign_iban("LT", "32500", 501), "AI Invest Ltd", "INVESTMENT", "investment"),
        ("cust_r07", "acc_r07", 6200.0, foreign_iban("LT", "32500", 502), "Crypto Wallet", "INVESTMENT", "crypto"),
        ("cust_r12", "acc_r12", 14000.0, cy_iban(503), "Safe Account", "SAFE_ACCOUNT", "safe account"),
        ("cust_r17", "acc_r17", 11800.0, cy_iban(504), "Bank Security", "SAFE_ACCOUNT", None),
        ("cust_r13", "acc_r13", 22000.0, cy_iban(505, bank="005"), "Olive Supplies Ltd", "INVOICE", "invoice 1182"),
        ("cust_r18", "acc_r18", 3100.0, foreign_iban("GB", "MONZ", 506), "John Smith", "ROMANCE", "for flight"),
        ("cust_r10", "acc_r10", 2600.0, foreign_iban("GB", "MONZ", 507), "Love Partner", "ROMANCE", None),
        ("cust_r01", "acc_r01", 780.0, foreign_iban("DE", "10011001", 508), "Fake Shop GmbH", "PURCHASE", "order"),
    ]
    for j, (cid, aid, amt, iban, name, st, remit) in enumerate(frauds):
        k += 1
        add_payment(f"pmt_{k:04d}", cid, aid, amt, iban, name, ts(40 + j * 4, 14), vop="NO_MATCH" if j % 3 == 0 else "MATCH",
                    vop_over=j % 3 == 0, remit=remit, call=True if j % 2 == 0 else None, added=True,
                    label=("FRAUD", st))
    # Habitual payments of Andreas and Maria
    for j in range(2):
        k += 1
        add_payment(f"pmt_{k:04d}", ANDREAS.customer_id, ANDREAS.account_id, float(9000 + 1500 * j),
                    payee_iban[f"pay_andreas_sup{j}"], ["Olive Supplies Ltd", "Limassol Packaging"][j],
                    ts(70 + j, 9), ptype="SEPA_CT")
    # Andreas pays a habitual supplier (Olive Supplies, TIN from the invoice) to a new IBAN: the payee
    # is not in the directory, the IBAN was pasted. The outcome is not yet known — no label (the payment
    # is younger than the maturity window).
    k += 1
    add_payment(f"pmt_{k:04d}", ANDREAS.customer_id, ANDREAS.account_id, 12000.0, ANDREAS_NEW_IBAN_DATA,
                "Olive Supplies Ltd", ts(72, 9), vop="CLOSE_MATCH", vop_over=True, ptype="SEPA_CT",
                added=True, tin=SUPPLIER_TIN["Olive Supplies Ltd"])
    for j in range(2):
        k += 1
        add_payment(f"pmt_{k:04d}", MARIA.customer_id, MARIA.account_id, 52.0 + j, payee_iban[f"pay_maria_ph{j}"],
                    ["Pharmacy Kyriakou", "Pharmacy Ioannou"][j], ts(60 + j, 11), ptype="SEPA_CT", device="dev_maria")
    # A payment cancelled by the customer under pressure, and an own-account payment
    k += 1
    add_payment(f"pmt_{k:04d}", "cust_r09", "acc_r09", 4000.0, cy_iban(509), "Tax Office Refund", ts(77, 16),
                remit="tax refund", call=True, added=True, label=("PROBABLE_FRAUD", None),
                outcome="CANCELLED_BY_CUSTOMER")
    k += 1
    add_payment(f"pmt_{k:04d}", "cust_r05", "acc_r05", 1000.0, cy_iban(40), "Own savings", ts(78, 10), ptype="INTERNAL")
    # Mule cash-out (FRAUD_OTHER) from another account, already labelled MULE
    k += 1
    add_payment(f"pmt_{k:04d}", "cust_r14", "acc_r14", 1900.0, foreign_iban("LT", "32500", 510), "Crypto Exchange UAB",
                ts(82, 18), label=("FRAUD_OTHER", None))

    # --- past decisions (optional entity) ---------------------------------------
    decisions: list[dict] = []
    for j, p in enumerate(payments[:6]):
        when = p["requested_at"] + timedelta(milliseconds=40)
        decisions.append(dict(
            decision_id=f"dec_hist_{j:02d}", payment_id=p["payment_id"], decision="ALLOW", risk_score=0.01 + j / 100,
            scam_type_guess="UNKNOWN", action_type="ALLOW", flow_id=None, reasons="[]",
            model_version="legacy-rules", mode="SHADOW", latency_ms=12, event_time=when, known_at=when,
        ))

    # --- labels -----------------------------------------------------------------
    labels: list[dict] = []
    for pid, (lab, st) in fraud_plan.items():
        p = next(x for x in payments if x["payment_id"] == pid)
        labels.append(dict(subject_type="PAYMENT", subject_id=pid, label=lab, scam_type=st, case_id=f"CASE-{pid[4:]}",
                           source="ANALYST" if lab != "FRAUD_OTHER" else "AML", event_time=p["requested_at"],
                           known_at=p["requested_at"] + timedelta(days=3)))
    for aid, lab in (("acc_r14", "MULE"), ("acc_r19", "MULE"), ("acc_r06", "NOT_MULE"), ("acc_r11", "NOT_MULE"),
                     ("acc_r16", "NOT_MULE"), ("acc_r20", "NOT_MULE")):
        labels.append(dict(subject_type="ACCOUNT", subject_id=aid, label=lab, scam_type=None, case_id=None, source="AML",
                           event_time=ts(30), known_at=ts(50)))
    # Label replacement: HONEST after maturity, then a complaint
    first_pid = payments[0]["payment_id"]
    labels.append(dict(subject_type="PAYMENT", subject_id=first_pid, label="HONEST", scam_type=None, case_id=None,
                       source="MATURATION", event_time=payments[0]["requested_at"],
                       known_at=payments[0]["requested_at"] + timedelta(days=30)))

    def df(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame.from_records(rows)

    return {
        "customers": df(customers), "accounts": df(accounts), "devices": df(devices), "sessions": df(sessions),
        "payees": df(payees), "transactions": df(tx), "payments": df(payments), "decisions": df(decisions),
        "labels": df(labels),
    }, acc_iban, payee_iban


def to_stored(entity: str, d: pd.DataFrame) -> pd.DataFrame:
    """upload → stored: IBAN → hash + derived fields (what datasets.commit does)."""
    from ti.contracts import IBAN_COLUMNS, SUPPLIER_COLUMNS, stored_spec, supplier_hashes

    d = d.copy()
    sup = SUPPLIER_COLUMNS.get(entity)
    if sup is not None:
        def ids(r: pd.Series) -> list:
            vals = [None if pd.isna(r.get(c)) else r.get(c) for c in sup.id_columns]
            return vals + [None] * (3 - len(vals))

        hashes = [supplier_hashes(*ids(r), r[sup.name_column], IBAN_KEY) for _, r in d.iterrows()]
        if sup.id_hash:
            d[sup.id_hash] = [h[0] for h in hashes]
        d[sup.name_hash] = [h[1] for h in hashes]
        d = d.drop(columns=[c for c in sup.id_columns if c in d.columns])
    for raw, (h, country, bank) in IBAN_COLUMNS.get(entity, {}).items():
        d[h] = d[raw].map(lambda v: hash_iban(v, IBAN_KEY))
        if country:
            d[country] = d[raw].map(iban_country)
        if bank:
            d[bank] = d[raw].map(iban_bank_code)
        d = d.drop(columns=[raw])
    order = [c for c in stored_spec(entity).column_names if c in d.columns]
    return d[order]


# ===========================================================================
# Control cases
# ===========================================================================


def control_cases(acc_iban: dict[str, str], payee_iban: dict[str, str]) -> ControlCaseSet:
    def req(pid: str, cust: str, acct: str, amount: float, iban: str, name: str, vop: str, call: bool | None,
            added: bool, ptype: str = "SEPA_INSTANT", device: str = "dev_maria") -> PaymentRequest:
        at = AS_OF_CASES + timedelta(hours=14, minutes=5)
        return PaymentRequest(
            payment_id=pid, customer_id=cust, debtor_account_id=acct, amount=amount, currency="EUR",
            creditor_iban=iban, creditor_name=name, remittance_info=None, payment_type=ptype, vop_result=vop,
            vop_overridden=vop != "MATCH", channel="MOBILE", device_id=device,
            session=SessionInfo(session_id=f"ses_{pid}", login_at=at - timedelta(minutes=3),
                                payee_added_in_session=added, iban_pasted=added, on_active_call=call),
            requested_at=at, mode=DecisionMode.LIVE,
        )

    return ControlCaseSet(as_of=AS_OF_CASES, cases=[
        ControlCase(case_id="maria_safe_account",
                    description="Maria transfers 48,000 EUR to an account opened 9 days ago, while on a call",
                    request=req("cc_maria", MARIA.customer_id, MARIA.account_id, 48000.0, acc_iban[STUDENT.account_id],
                                "Student Mule", "MATCH", True, True, device="dev_maria_new"),
                    expect_at_least=PaymentAction.COOLING_OFF),
        ControlCase(case_id="andreas_usual_supplier",
                    description="Andreas (RETAIL, self-employed) pays his usual supplier",
                    request=req("cc_andreas_usual", ANDREAS.customer_id, ANDREAS.account_id, 12000.0,
                                payee_iban["pay_andreas_sup0"], "Olive Supplies Ltd", "MATCH", None, False,
                                ptype="SEPA_CT", device="dev_andreas"),
                    expect_at_most=PaymentAction.ALLOW),
        ControlCase(case_id="andreas_new_iban",
                    description="Andreas pays the same supplier to a new IBAN, amount from 1,000 EUR "
                                "(RETAIL materiality threshold)",
                    request=req("cc_andreas_new_iban", ANDREAS.customer_id, ANDREAS.account_id, 12000.0,
                                cy_iban(777, bank="005"), "Olive Supplies Ltd", "CLOSE_MATCH", None, True,
                                ptype="SEPA_CT", device="dev_andreas"),
                    expect_at_least=PaymentAction.CHALLENGE),
    ])


# ===========================================================================
# Feature tables
# ===========================================================================

_CAT_VALUES: dict[str, list[str]] = {
    "payment_type": ["SEPA_INSTANT", "SEPA_CT", "SWIFT", "INTERNAL"],
    "remittance_keywords": ["NONE", "INVESTMENT", "SAFE_ACCOUNT", "TAX"],
    "channel": ["MOBILE", "WEB", "BRANCH"],
    "payee_institution_type": ["BANK", "NEOBANK", "EMI", "CRYPTO_VASP"],
    "payee_bank_code": ["CY:002", "CY:005", "LT:32500", "GB:MONZ"],
    "payee_country": ["CY", "LT", "GB", "DE"],
    "vop_result": ["MATCH", "CLOSE_MATCH", "NO_MATCH", "NOT_AVAILABLE"],
    "payee_name_type": ["PERSON", "COMPANY", "UNKNOWN"],
    "protection_mode": ["STANDARD", "ENHANCED"],
    "customer_type": ["RETAIL", "SME"],
    "employment_status": ["EMPLOYED", "RETIRED", "STUDENT", "SELF_EMPLOYED"],
    "kyc_risk_rating": ["LOW", "MEDIUM", "HIGH"],
    "device_platform": ["IOS", "ANDROID", "WEB"],
}


def _fake_value(spec: F.FeatureSpec, risky: bool):
    g = _later_rng.get(spec.name, rng)
    if spec.kind == FeatureKind.CATEGORY:
        vals = _CAT_VALUES.get(spec.name, ["A", "B"])
        return None if g.random() < 0.05 else str(vals[int(g.integers(0, len(vals)))])
    if spec.kind == FeatureKind.BOOL:
        if g.random() < 0.15:
            return math.nan
        return float(g.random() < (0.7 if risky else 0.2))
    if spec.name in F.MULE_DERIVED_PAYMENT_FEATURES:
        return math.nan
    base = float(g.lognormal(0, 1))
    return base * (8 if risky else 1)


def payment_table(ent: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pays = ent["payments"]
    cust = ent["customers"].set_index("customer_id")
    acc = ent["accounts"]
    iban_to_acc = {hash_iban(r.iban, IBAN_KEY): r.account_id for r in acc.itertuples()}
    labels = ent["labels"]
    lab = labels[labels.subject_type == "PAYMENT"].sort_values("known_at").groupby("subject_id").last()
    rows = []
    for p in pays.itertuples():
        ih = hash_iban(p.creditor_iban, IBAN_KEY)
        payee_acc = iban_to_acc.get(ih)
        label = lab.label.get(p.payment_id) if p.payment_id in lab.index else None
        risky = label in ("FRAUD", "PROBABLE_FRAUD")
        c = cust.loc[p.customer_id]
        facts = PaymentFacts(
            amount_eur=p.amount_eur, customer_type=c.customer_type, protection_mode=c.protection_mode,
            is_own_account=bool(payee_acc and acc.set_index("account_id").loc[payee_acc].customer_id == p.customer_id),
            payee_is_internal=payee_acc is not None, payee_account_id=payee_acc, payee_on_watchlist=False,
            payee_established=not risky, payee_institution_type="CRYPTO_VASP" if p.creditor_iban.startswith("LT") else "BANK",
            payee_country_differs=not p.creditor_iban.startswith("CY"), payee_mule_score=None,
            has_trusted_contact=c.trusted_contact_id is not None and not pd.isna(c.trusted_contact_id),
        )
        row = dict(payment_id=p.payment_id, customer_id=p.customer_id, debtor_account_id=p.debtor_account_id,
                   payee_account_id=payee_acc, payee_iban_hash=ih, as_of=p.requested_at)
        row.update(payment_facts_to_row(facts))
        for spec in F.PAYMENT_FEATURES:
            row[spec.name] = _fake_value(spec, risky)
        if p.payment_id == ANDREAS_NEW_IBAN_PAYMENT:
            # IBAN swap at a habitual supplier (values as in the real feature computation)
            row.update(supplier_known=1.0, supplier_prior_payments_count=5.0, iban_new_for_known_supplier=1.0,
                       supplier_distinct_ibans_count=1.0, supplier_iban_changed_days_ago=math.nan,
                       payee_is_new=1.0)
        row["amount_eur_log"] = math.log1p(p.amount_eur)
        row["payment_type"] = p.payment_type
        row["vop_result"] = p.vop_result
        row["customer_type"] = c.customer_type
        row["age"] = float(c.age)
        row["label"] = label
        row["scam_type"] = (lab.scam_type.get(p.payment_id) if p.payment_id in lab.index else None)
        row["label_known_at"] = lab.known_at.get(p.payment_id) if p.payment_id in lab.index else None
        rows.append(row)
    out = pd.DataFrame.from_records(rows)
    for col in ("scam_type", "label"):
        out[col] = out[col].astype(object).where(out[col].notna(), None)
    out["label_known_at"] = pd.to_datetime(out["label_known_at"], utc=True)
    return out


_SIGNAL_SPEC = F.FeatureSpec(name="reported_fraud_count", kind=FeatureKind.NUMBER, group="signal", reason_code=None,
                             description="service column of the account table")


def account_table(ent: dict[str, pd.DataFrame]) -> pd.DataFrame:
    acc = ent["accounts"]
    labels = ent["labels"]
    lab = labels[labels.subject_type == "ACCOUNT"].set_index("subject_id")
    cust = ent["customers"].set_index("customer_id")
    rows = []
    for day in (datetime(2026, 11, 20, tzinfo=UTC), datetime(2026, 11, 26, tzinfo=UTC)):
        for a in acc.itertuples():
            if a.account_type == "LOAN":
                continue
            label = lab.label.get(a.account_id) if a.account_id in lab.index else None
            risky = label == "MULE"
            row = dict(account_id=a.account_id, customer_id=a.customer_id, as_of=day)
            for spec in F.ACCOUNT_FEATURES:
                row[spec.name] = _fake_value(spec, risky)
                if spec.name == "dormant_then_active":
                    # service column (not a feature since fs-1.2); the value is still drawn at its former position
                    # so the rng sequence and the other samples do not change
                    row["reported_fraud_count"] = float(round(_fake_value(_SIGNAL_SPEC, risky)))
            c = cust.loc[a.customer_id]
            row["age"] = float(c.age)
            row["customer_type"] = c.customer_type
            row["employment_status"] = c.employment_status
            row["contact_change_days"] = math.nan
            row["label"] = label
            row["label_derived"] = False
            row["label_event_time"] = lab.event_time.get(a.account_id) if label else None
            row["label_known_at"] = lab.known_at.get(a.account_id) if label else None
            rows.append(row)
    out = pd.DataFrame.from_records(rows)
    out["label"] = out["label"].astype(object).where(out["label"].notna(), None)
    for col in ("label_event_time", "label_known_at"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out


def _normalize_types(df: pd.DataFrame, subject: SubjectType) -> pd.DataFrame:
    for spec in F.FEATURES_BY_SUBJECT[subject]:
        if spec.kind == FeatureKind.CATEGORY:
            df[spec.name] = df[spec.name].astype(object).where(df[spec.name].notna(), None)
        else:
            df[spec.name] = df[spec.name].astype("float64")
    return df


def write_table(table_id: str, subject: SubjectType, df: pd.DataFrame, *, extra: list[str] | None = None,
                derived_from: str | None = None, mule_from: str | None = None) -> FeatureTableManifest:
    keys = list(F.KEY_COLUMNS_BY_SUBJECT[subject])
    facts = fact_columns() if subject == SubjectType.PAYMENT else []
    feats = feature_names(subject)
    labels = list(PAYMENT_LABEL_COLUMNS if subject == SubjectType.PAYMENT else ACCOUNT_LABEL_COLUMNS)
    extra = extra or []
    df = _normalize_types(df[keys + facts + feats + labels + extra].copy(), subject)
    m = FeatureTableManifest(
        feature_table_id=table_id, subject=subject, feature_set_version=FEATURE_SET_VERSION, dataset_id=DATASET_ID,
        created_at=CREATED, key_columns=keys, fact_columns=facts, feature_columns=feats,
        categorical_features=categorical_feature_names(subject), label_columns=labels, extra_columns=extra,
        rows=len(df), as_of_from=df["as_of"].min().to_pydatetime(), as_of_to=df["as_of"].max().to_pydatetime(),
        labels_cutoff=T_END, derived_from=derived_from, mule_scores_from=mule_from,
    )
    write_feature_table(P.feature_table_dir(table_id, DATA), df, m)
    return m


# ===========================================================================
# Model packages
# ===========================================================================


def _model_input(df: pd.DataFrame, subject: SubjectType) -> pd.DataFrame:
    x = df[feature_names(subject)].copy()
    for c in categorical_feature_names(subject):
        x[c] = x[c].astype(object).where(x[c].notna(), CAT_MISSING).astype(str)
    return x


def build_package(name: ModelName, version: str, df: pd.DataFrame, target: pd.Series, subject: SubjectType,
                  table: FeatureTableManifest) -> None:
    pkg = P.model_package_dir(version, DATA)
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    x = _model_input(df, subject)
    multiclass = name == ModelName.SCAM_TYPE
    params = dict(iterations=20, depth=3, learning_rate=0.3, random_seed=7, verbose=False, allow_writing_files=False,
                  thread_count=1)
    if multiclass:
        params["loss_function"] = "MultiClass"
        params["class_names"] = [s.value for s in ScamType]
    model = CatBoostClassifier(cat_features=categorical_feature_names(subject), **params)
    model.fit(x, target.astype(str) if multiclass else target.astype(int))
    model.save_model(str(pkg / "model.cbm"))

    proba = model.predict_proba(x)
    if multiclass:
        classes = [str(c) for c in model.classes_]
        metrics = {"accuracy": float((np.array(classes)[proba.argmax(1)] == target.astype(str).values).mean())}
        rel_bins: list[ReliabilityBin] = []
    else:
        classes = ["0", "1"]
        raw = proba[:, 1]
        yv = target.values.astype(float)
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        metrics = {"log_loss": float(-(yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean()),
                   "brier": float(((p - yv) ** 2).mean()), "pr_auc": 1.0}
        rel_bins = [ReliabilityBin(bin_lo=0.0, bin_hi=0.5, mean_predicted=float(p[p < .5].mean() if (p < .5).any() else 0),
                                   fraction_positive=float(yv[p < .5].mean() if (p < .5).any() else 0),
                                   count=int((p < .5).sum())),
                    ReliabilityBin(bin_lo=0.5, bin_hi=1.0, mean_predicted=float(p[p >= .5].mean() if (p >= .5).any() else 0),
                                   fraction_positive=float(yv[p >= .5].mean() if (p >= .5).any() else 0),
                                   count=int((p >= .5).sum()))]
    imp = model.get_feature_importance()
    manifest = ModelPackageManifest(
        name=name, version=version, task=ModelTask.MULTICLASS if multiclass else ModelTask.BINARY,
        feature_set_version=FEATURE_SET_VERSION, features=feature_names(subject),
        categorical_features=categorical_feature_names(subject), classes=classes,
        metrics=metrics, dataset_id=DATASET_ID, feature_table_id=table.feature_table_id, training_run_id=RUN_ID,
        trained_at=CREATED, train_period=Period(**{"from": table.as_of_from, "to": table.as_of_to}),
        params={k: v for k, v in params.items() if k != "class_names"}, cat_missing_token=CAT_MISSING,
    )
    write_model_manifest(pkg, manifest)
    report = TrainingReport(
        model_version=version, name=name, dataset_id=DATASET_ID, feature_table_id=table.feature_table_id,
        splits={"train": SplitInfo(rows=len(df), positives=None if multiclass else int(target.sum()))},
        metrics={"train": Metrics(**{k: v for k, v in metrics.items()})}, reliability_curve=rel_bins,
        feature_importance=sorted([FeatureImportance(feature=f, importance=float(v))
                                   for f, v in zip(feature_names(subject), imp)], key=lambda t: -t.importance)[:10],
        checks=[CheckResult(check_id="future_feature", passed=True, blocking=True, value=0, threshold=0),
                CheckResult(check_id="dominant_feature", passed=True, blocking=False, value=float(imp.max() / 100),
                            threshold=0.5)],
        control_cases=[
            ControlCaseResult(case_id="maria_safe_account", passed=True, decision=PaymentAction.COOLING_OFF,
                              expect_at_least=PaymentAction.COOLING_OFF, risk_score=0.81,
                              threshold_action=PaymentAction.COOLING_OFF, segment="retail_payment"),
            ControlCaseResult(case_id="andreas_usual_supplier", passed=True, decision=PaymentAction.ALLOW,
                              expect_at_most=PaymentAction.ALLOW, risk_score=0.01, threshold_action=PaymentAction.ALLOW,
                              segment="retail_payment"),
            ControlCaseResult(case_id="andreas_new_iban", passed=True, decision=PaymentAction.CHALLENGE,
                              expect_at_least=PaymentAction.CHALLENGE, risk_score=0.2,
                              threshold_action=PaymentAction.CHALLENGE, segment="retail_payment"),
        ],
        decision_config_version=CONFIG_VERSION,
        notes=["Sample: trained on a tiny table, metrics on train."],
    )
    write_training_report(pkg, report)


# ===========================================================================
# Decision configuration, log, registry
# ===========================================================================


def _q(qid: str, text: str, answers: list[str]) -> Question:
    return Question(question_id=qid, text=text,
                    answers=[AnswerOption(code=a.lstrip("!"), alarming=a.startswith("!")) for a in answers])


def decision_config() -> DecisionConfig:
    called = _q("called_by", "Did someone call you and ask you to transfer money?", ["no", "!bank_police_support", "other_person"])
    helper = _q("helper", "Is someone helping you with this transfer?", ["no", "relative", "!remote_access"])
    flows = {
        FlowId.SAFE_ACCOUNT_SCAM: [called, _q("purpose", "What is this transfer for?",
                                              ["purchase", "family", "!safe_or_new_account", "other"]), helper],
        FlowId.INVESTMENT_SCAM: [_q("purpose", "What is this transfer for?",
                                    ["own_account", "purchase", "!promised_income_or_recovery", "other"]), helper],
        FlowId.ROMANCE_SCAM: [_q("met_payee", "Have you met the recipient in person?", ["yes", "!online_only"]),
                              _q("purpose", "What is this transfer for?",
                                 ["family", "purchase", "!promised_income_or_recovery", "other"])],
        FlowId.INVOICE_CHANGE: [_q("details_source", "Where did you get these payment details?",
                                   ["contract_or_known", "!new_details_by_message"])],
        FlowId.GENERAL_SCAM: [called, _q("purpose", "What is this transfer for?",
                                         ["purchase", "family", "!safe_or_new_account", "!promised_income_or_recovery",
                                          "other"])],
    }
    th = [Threshold(min=0.62, action=PaymentAction.HOLD), Threshold(min=0.31, action=PaymentAction.COOLING_OFF),
          Threshold(min=0.12, action=PaymentAction.CHALLENGE), Threshold(min=0.04, action=PaymentAction.WARN),
          Threshold(min=0.0, action=PaymentAction.ALLOW)]
    return DecisionConfig(
        version=CONFIG_VERSION, created_at=CREATED, models=VERSIONS, holdout_share=0.01,
        segments=[
            SegmentPolicy(name="retail_enhanced", match=SegmentMatch(customer_types=["RETAIL"], protection_modes=["ENHANCED"]),
                          budgets=Budgets(challenge_or_above=0.04, cooling_off_or_above=0.02, hold_cases_per_day=10),
                          thresholds=th, materiality_min_amount_eur=1000, cooling_off_hours=48),
            SegmentPolicy(name="sme_payment",
                          match=SegmentMatch(customer_types=["SME", "CORPORATE"], protection_modes=["STANDARD", "ENHANCED"]),
                          budgets=Budgets(challenge_or_above=0.02, cooling_off_or_above=0.01, hold_cases_per_day=10),
                          thresholds=th, materiality_min_amount_eur=5000, cooling_off_hours=24),
            SegmentPolicy(name="retail_payment", match=SegmentMatch(customer_types=["RETAIL"], protection_modes=["STANDARD"]),
                          budgets=Budgets(challenge_or_above=0.02, cooling_off_or_above=0.01, hold_cases_per_day=40),
                          thresholds=th, materiality_min_amount_eur=1000, cooling_off_hours=24),
        ],
        challenge=ChallengePolicy(flows=flows, scam_type_flows={
            ScamType.SAFE_ACCOUNT: FlowId.SAFE_ACCOUNT_SCAM, ScamType.INVESTMENT: FlowId.INVESTMENT_SCAM,
            ScamType.ROMANCE: FlowId.ROMANCE_SCAM, ScamType.INVOICE: FlowId.INVOICE_CHANGE,
            ScamType.PURCHASE: FlowId.GENERAL_SCAM, ScamType.OTHER: FlowId.GENERAL_SCAM}),
        account_policy=AccountPolicy(thresholds=[
            AccountThreshold(min=0.9, action=AccountAction.FREEZE_AND_REPORT),
            AccountThreshold(min=0.75, action=AccountAction.RESTRICT_OUTBOUND),
            AccountThreshold(min=0.5, action=AccountAction.HOLD_INBOUND),
            AccountThreshold(min=0.3, action=AccountAction.MONITOR)]),
    )


def _vector(row: pd.Series) -> dict:
    out = {}
    for name in feature_names(SubjectType.PAYMENT):
        v = row[name]
        out[name] = None if v is None or (isinstance(v, float) and math.isnan(v)) else (v if isinstance(v, str) else float(v))
    return out


def decision_records(pay: pd.DataFrame, ent: dict[str, pd.DataFrame], cfg: DecisionConfig) -> list[DecisionRecord]:
    from ti.contracts import payment_facts_from_row

    pays = ent["payments"].set_index("payment_id")
    sess = ent["sessions"].set_index("session_id")
    recs = []
    picks = [("pmt_0022", 0.34, PaymentAction.COOLING_OFF, None), ("pmt_0001", 0.02, PaymentAction.ALLOW, None),
             ("pmt_0033", 0.07, PaymentAction.WARN, OverrideCode.MATERIALITY_CAP),
             ("pmt_0036", 0.0, PaymentAction.ALLOW, OverrideCode.OWN_ACCOUNT),
             ("pmt_0026", 0.71, PaymentAction.HOLD, None), ("pmt_0030", 0.01, PaymentAction.ALLOW, None)]
    for j, (pid, score, action, override) in enumerate(picks):
        p = pays.loc[pid]
        s = sess.loc[p.session_id]
        row = pay.set_index("payment_id").loc[pid]
        req = PaymentRequest(
            payment_id=pid, customer_id=p.customer_id, debtor_account_id=p.debtor_account_id, amount=p.amount,
            currency="EUR", creditor_iban=p.creditor_iban, creditor_name=p.creditor_name, payment_type=p.payment_type,
            vop_result=p.vop_result, vop_overridden=bool(p.vop_overridden), channel=p.channel, device_id=p.device_id,
            session=SessionInfo(session_id=p.session_id, login_at=s.login_at.to_pydatetime(),
                                payee_added_in_session=bool(s.payee_added_in_session),
                                on_active_call=None if pd.isna(s.on_active_call) else bool(s.on_active_call)),
            requested_at=p.requested_at.to_pydatetime(), mode=DecisionMode.LIVE,
        )
        vec = _vector(row)
        own = override == OverrideCode.OWN_ACCOUNT
        reasons = [] if own else [
            Reason(code=ReasonCode.AMOUNT_X_P95, weight=0.5, text=render_reason_text("AMOUNT_X_P95", vec)),
            Reason(code=ReasonCode.NEW_PAYEE, weight=0.3, text=render_reason_text("NEW_PAYEE")),
            Reason(code=ReasonCode.ON_ACTIVE_CALL, weight=0.1, text=render_reason_text("ON_ACTIVE_CALL")),
        ]
        fraud = None if own else Prediction(model_name=ModelName.FRAUD, model_version=VERSIONS.fraud,
                                            probability=score, reasons=reasons)
        probs = {s.value: (0.5 if s == ScamType.SAFE_ACCOUNT else 0.1) for s in ScamType}
        scam = None if own else Prediction(model_name=ModelName.SCAM_TYPE, model_version=VERSIONS.scam_type,
                                           probability=0.5, class_probabilities=probs, top_class="SAFE_ACCOUNT")
        facts = payment_facts_from_row(row)
        seg = {"SME": "sme_payment"}.get(facts.customer_type.value, "retail_payment")
        flow = FlowId.SAFE_ACCOUNT_SCAM if action.rank >= PaymentAction.CHALLENGE.rank else None
        dec = Decision(
            decision_id=f"dec_fixture_{j:02d}", payment_id=pid, decision=action, risk_score=score, reasons=reasons,
            scam_type_guess=ScamTypeGuess.UNKNOWN if own else ScamTypeGuess.SAFE_ACCOUNT,
            action=Action(type=action, flow_id=flow,
                          cooling_off_hours=24 if action.rank >= PaymentAction.COOLING_OFF.rank else None,
                          notify_trusted_contact=facts.has_trusted_contact and action.rank >= PaymentAction.COOLING_OFF.rank),
            override=override, model_version=format_model_version(VERSIONS, cfg.version), mode=DecisionMode.LIVE,
            latency_ms=8 + j,
        )
        recs.append(redact_decision_record(DecisionRecord(
            decision_id=dec.decision_id, payment_id=pid, created_at=datetime(2026, 11, 26, 9, j, tzinfo=UTC), request=req,
            feature_set_version=FEATURE_SET_VERSION, features=vec, facts=facts, fraud=fraud, scam_type=scam,
            segment=seg, threshold_action=None if own else action, applied_rules=[override] if override else [],
            model_action=action, decision=dec, models=VERSIONS, decision_config_version=cfg.version,
        ), IBAN_KEY))  # log without the clear-text IBAN, as DecisionEngine writes it
    return recs


# ===========================================================================
# main
# ===========================================================================


def main() -> None:
    for d in (UPLOAD, DATA):
        if d.exists():
            shutil.rmtree(d)
    ent, acc_iban, payee_iban = build_entities()
    cases = control_cases(acc_iban, payee_iban)

    # upload
    for name, d in ent.items():
        write_entity(UPLOAD / f"{name}.parquet", d, name, stored=False)
    write_control_cases(UPLOAD / "control_cases.json", cases)

    # dataset version
    ds_dir = P.dataset_dir(DATASET_ID, DATA)
    files: dict[str, EntityFile] = {}
    reports: dict[str, EntityReport] = {}
    for name, d in ent.items():
        if name == "labels":
            continue
        stored = to_stored(name, d)
        rows = write_entity(dataset_entity_path(ds_dir, name), stored, name, stored=True)
        files[name] = EntityFile(file=f"{name}.parquet", rows=rows, columns=list(stored.columns))
        reports[name] = EntityReport(rows=rows)
    label_rows = [LabelRow.model_validate({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
                  for r in ent["labels"].to_dict("records")]
    # Maturity (as datasets.commit would do it): HONEST for unlabelled payments older than 30 days
    labelled = {r.subject_id for r in label_rows if r.subject_type == SubjectType.PAYMENT}
    for p in ent["payments"].itertuples():
        t = p.requested_at.to_pydatetime()
        if p.payment_id not in labelled and t + timedelta(days=30) <= T_END:
            label_rows.append(LabelRow(subject_type=SubjectType.PAYMENT, subject_id=p.payment_id, label="HONEST",
                                       event_time=t, known_at=t + timedelta(days=30), source=LabelSource.MATURATION))
    n_labels = write_labels(ds_dir / "labels.parquet", label_rows)
    files["labels"] = EntityFile(file="labels.parquet", rows=n_labels, columns=list(ent["labels"].columns))
    reports["labels"] = EntityReport(rows=n_labels)
    # in the dataset version, requests without the clear-text IBAN — as datasets.commit writes them (schema 1.1)
    write_control_cases(ds_dir / "control_cases.json", redact_control_cases(cases, IBAN_KEY))
    period = Period(**{"from": T0, "to": T_END})
    report = ValidationReport(dataset_id=DATASET_ID, upload_id="up_0001", status=DatasetStatus.COMMITTED, version=1,
                              entities=reports, period=period)
    manifest = DatasetManifest(
        dataset_id=DATASET_ID, version=1, created_at=CREATED, source="fixture", entities=files, period=period,
        report=report, iban_key_fingerprint=iban_key_fingerprint(IBAN_KEY), control_cases_file="control_cases.json")
    # ds_0001 — an old-style manifest (schema 1.1, no purpose): like a stand dataset uploaded before
    # purpose existed; read as TRAINING.
    old = json.loads(manifest.model_dump_json(by_alias=True, exclude={"purpose"}))
    old["schema_version"] = old["report"]["schema_version"] = "1.1"
    (ds_dir / MANIFEST_FILE).write_text(json.dumps(old, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ds_0002 — the same data with purpose SERVING (decision engine history; the tracks are independent,
    # the data is uploaded twice, once for each — as `ti bootstrap` does). No rng: nothing else changes.
    srv_dir = P.dataset_dir(SERVING_DATASET_ID, DATA)
    shutil.copytree(ds_dir, srv_dir)
    srv_report = report.model_copy(update={"dataset_id": SERVING_DATASET_ID, "upload_id": "up_0002", "version": 2})
    write_dataset_manifest(srv_dir, manifest.model_copy(update={
        "dataset_id": SERVING_DATASET_ID, "version": 2, "report": srv_report, "purpose": DatasetPurpose.SERVING}))

    # feature tables: labels as in the dataset version (with maturity)
    lab_df = pd.DataFrame([r.model_dump(mode="json") for r in label_rows])
    for c in ("event_time", "known_at"):
        lab_df[c] = pd.to_datetime(lab_df[c], utc=True)
    ent = {**ent, "labels": lab_df}
    pay = payment_table(ent)
    t_pay = write_table("ft_0001", SubjectType.PAYMENT, pay)
    acct = account_table(ent)
    t_acc = write_table("ft_0002", SubjectType.ACCOUNT, acct, extra=list(ACCOUNT_SIGNAL_COLUMNS))

    mule_target = acct["label"].map({"MULE": 1, "NOT_MULE": 0})
    mask = mule_target.notna()
    build_package(ModelName.MULE, VERSIONS.mule, acct[mask], mule_target[mask], SubjectType.ACCOUNT, t_acc)

    # scored accounts (as training.mule_oof_scores / mule.score_accounts would do it)
    scored = acct.copy()
    scored["mule_score"] = np.where(scored["label"] == "MULE", 0.95, rng.uniform(0, 0.3, len(scored))).round(4)
    t_sc = write_table("ft_0003", SubjectType.ACCOUNT, scored, extra=[*ACCOUNT_SIGNAL_COLUMNS, "mule_score"],
                       derived_from="ft_0002",
                       mule_from=VERSIONS.mule)
    latest = scored.sort_values("as_of").groupby("account_id")["mule_score"].last()
    pay_m = pay.copy()
    pay_m["payee_mule_score"] = pay_m["payee_account_id"].map(latest).astype("float64")
    pay_m["sender_mule_score"] = pay_m["debtor_account_id"].map(latest).astype("float64")
    t_pm = write_table("ft_0004", SubjectType.PAYMENT, pay_m, derived_from="ft_0001", mule_from=t_sc.feature_table_id)

    fraud_target = pay_m["label"].map({"FRAUD": 1, "HONEST": 0})
    m = fraud_target.notna()
    build_package(ModelName.FRAUD, VERSIONS.fraud, pay_m[m], fraud_target[m], SubjectType.PAYMENT, t_pm)
    fr = pay_m[(pay_m["label"] == "FRAUD") & pay_m["scam_type"].notna()]
    build_package(ModelName.SCAM_TYPE, VERSIONS.scam_type, fr, fr["scam_type"], SubjectType.PAYMENT, t_pm)

    # decision config, decision log, label store
    cfg = decision_config()
    write_decision_config(P.decision_config_path(cfg.version, DATA), cfg)
    append_decision_records(P.decision_log_dir(DATA), decision_records(pay_m, ent, cfg))
    write_labels(P.labels_dir(DATA) / "labels_0001.parquet", [
        LabelRow(subject_type=SubjectType.PAYMENT, subject_id="pmt_0001", label="FRAUD", scam_type=ScamType.PURCHASE,
                 case_id="CASE-late", event_time=ent["payments"].requested_at.iloc[0].to_pydatetime(),
                 known_at=datetime(2026, 11, 26, 12, tzinfo=UTC), source=LabelSource.CUSTOMER_COMPLAINT),
        LabelRow(subject_type=SubjectType.ACCOUNT, subject_id=STUDENT.account_id, label="MULE",
                 event_time=datetime(2026, 11, 18, tzinfo=UTC), known_at=datetime(2026, 11, 28, 10, tzinfo=UTC),
                 source=LabelSource.ANALYST),
    ])

    # registry + training run
    entries, history = [], []
    for name, v in ((ModelName.MULE, VERSIONS.mule), (ModelName.FRAUD, VERSIONS.fraud),
                    (ModelName.SCAM_TYPE, VERSIONS.scam_type)):
        entries.append(ModelEntry(name=name, version=v, status=ModelStatus.CHAMPION, package_dir=f"models/{v}",
                                  training_run_id=RUN_ID, feature_set_version=FEATURE_SET_VERSION,
                                  decision_config_version=CONFIG_VERSION, registered_at=CREATED))
        for action in ("register", "approve", "promote"):
            history.append(RegistryEvent(at=CREATED, action=action, version=v, actor="fixture"))
    write_json(P.registry_path(DATA), RegistryState(entries=entries, active_decision_config=CONFIG_VERSION,
                                                    history=history))
    write_json(P.training_run_path(RUN_ID, DATA), TrainingRun(
        run_id=RUN_ID, status=TrainingRunStatus.SUCCEEDED, dataset_id=DATASET_ID, created_at=CREATED,
        started_at=CREATED, finished_at=CREATED,
        feature_tables={"payments": "ft_0001", "accounts": "ft_0002", "accounts_scored": "ft_0003",
                        "payments_with_mule": "ft_0004"},
        models={ModelName.MULE: VERSIONS.mule, ModelName.FRAUD: VERSIONS.fraud, ModelName.SCAM_TYPE: VERSIONS.scam_type},
        decision_config_version=CONFIG_VERSION, control_cases_passed=True))

    info = {
        "iban_hash_key": IBAN_KEY.decode(),
        "dataset_id": DATASET_ID,
        "serving_dataset_id": SERVING_DATASET_ID,
        "feature_tables": {"payments": "ft_0001", "accounts": "ft_0002", "accounts_scored": "ft_0003",
                           "payments_with_mule": "ft_0004"},
        "models": VERSIONS.as_dict(),
        "decision_config": CONFIG_VERSION,
        "training_run": RUN_ID,
        "control_cases_as_of": AS_OF_CASES.isoformat(),
        "personas": {k: p.model_dump() for k, p in DEMO_PERSONAS.items()},
        "rows": {k: int(len(v)) for k, v in ent.items()},
        "note": "Sample data is not realistic: features are random, models are trained on dozens of rows. "
                "Expected decisions for control cases are not guaranteed on these models.",
    }
    (HERE / "fixture_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info["rows"]))


if __name__ == "__main__":
    main()
