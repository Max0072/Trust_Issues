"""Отдельный демо-датасет из мира: три персоны демо с историей под сценарии демо-банка.

Вход — папка мира в upload-форме (выход ``datalab.synth``). Выход:

* ``demo`` — только персоны демо, их история дополнена под сценарии, контрольные случаи к ним.
  Все идентификаторы и IBAN счетов персон заменены на свои (префикс ``demo_``), поэтому
  выгрузка не пересекается с исходным миром и может жить рядом с ним в сервисе;
* ``train`` (необязательно) — исходный мир без персон демо и с пустым набором контрольных случаев.

Модуль ничего не знает о генераторе: читает и пишет только файлы контракта.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ti.contracts.entities import write_entity

PERSONAS = ("cust_maria", "cust_andreas", "cust_student_mule")
ENTITIES = ("customers", "accounts", "devices", "sessions", "payees", "payments", "transactions", "labels")

CY = timezone(timedelta(hours=2))
CY_SUMMER = timezone(timedelta(hours=3))

# Получатели сценариев демо (все условные).
ELENA = {"name": "Elena Georgiou", "bank": "005", "bic": "HEBACY2N", "account": "0000908470011223"}
TICKETS = {"name": "Ticket Point Ltd", "bank": "009", "bic": "ABKLCY2N", "account": "0000388470022334"}
COINVAULT = {"name": "CoinVault Markets", "bic": "CXCHLT21"}  # CRYPTO_VASP, LT, код банка 39100
COINVAULT_BBAN = "3910047003344556"

RENT_DATES = [  # (год, месяц, день, час, минута, название месяца); 7 платежей до ноября + ноябрьский
    (2026, 4, 20, 10, 5, "April"), (2026, 5, 4, 9, 40, "May"), (2026, 6, 2, 9, 12, "June"),
    (2026, 7, 2, 10, 31, "July"), (2026, 8, 3, 9, 55, "August"), (2026, 9, 2, 9, 20, "September"),
    (2026, 10, 2, 10, 2, "October"), (2026, 11, 2, 9, 47, "November"),
]
RENT_EUR = 450.0

# Студент: пополнение от родителей и мелкие траты, чтобы 850 EUR были крупной, но возможной суммой.
STUDENT_OPS = [  # (день ноября, час, минута, направление, сумма, имя, IBAN-ключ, назначение, тип, категория)
    (19, 12, 15, "CREDIT", 900.0, "Eleni Ioannou", ("005", "0000908470055667"), "monthly allowance", "INTERNAL", "TRANSFER"),
    (20, 18, 40, "DEBIT", 20.0, "Cyta", None, "mobile top-up", "SEPA_CT", "UTILITIES"),
    (22, 21, 5, "DEBIT", 15.0, "Christos Loizou", None, "pizza", "INTERNAL", "TRANSFER"),
    (25, 13, 30, "DEBIT", 34.9, "Uni Bookshop Ltd", ("009", "0000388470066778"), "books", "SEPA_CT", "OTHER"),
]
STUDENT_KNOWN_IBAN = {"Cyta": "CY81005000000000208125194956", "Christos Loizou": "CY79018000000000856607660385"}


def _iban(country: str, bban: str) -> str:
    """IBAN с верной контрольной суммой (mod 97)."""
    digits = "".join(str(int(ch, 36)) for ch in bban + country + "00")
    return f"{country}{98 - int(digits) % 97:02d}{bban}"


def _cy_iban(bank: str, account: str) -> str:
    return _iban("CY", f"{bank}00000{account}")


def _ts(y: int, m: int, d: int, hh: int, mm: int, ss: int = 0) -> pd.Timestamp:
    tz = CY_SUMMER if (m, d) >= (3, 29) and (m, d) < (10, 25) else CY
    return pd.Timestamp(datetime(y, m, d, hh, mm, ss, tzinfo=tz))


def _read(src: Path, entity: str) -> pd.DataFrame:
    return pq.read_table(src / f"{entity}.parquet").to_pandas()


def _append(df: pd.DataFrame, rows: list[dict[str, Any]]) -> pd.DataFrame:
    add = pd.DataFrame(rows)
    for col in df.columns:
        if col not in add.columns:
            add[col] = None
    add = add[df.columns]
    for col in df.columns:
        try:
            add[col] = add[col].astype(df[col].dtype)
        except (TypeError, ValueError):
            pass
    return pd.concat([df, add], ignore_index=True)


def _rebalance(tx: pd.DataFrame, accounts: pd.DataFrame, account_id: str) -> None:
    """Пересчитать balance_after счёта по порядку проводок, сохранив стартовый остаток."""
    m = tx["account_id"] == account_id
    acc = tx[m].sort_values("booking_datetime", kind="stable")
    old = acc[acc["balance_after"].notna()]
    if old.empty:
        raise ValueError(f"{account_id}: нет исходных остатков")
    first = old.iloc[0]
    sign0 = 1.0 if first["direction"] == "CREDIT" else -1.0
    start = float(first["balance_after"]) - sign0 * float(first["amount_eur"])
    before_first = acc[acc["booking_datetime"] < first["booking_datetime"]]
    if not before_first.empty:  # новые проводки раньше первой исходной: стартуем до них
        pass
    bal = start
    out = {}
    for idx, r in acc.iterrows():
        bal = round(bal + (float(r["amount_eur"]) if r["direction"] == "CREDIT" else -float(r["amount_eur"])), 2)
        out[idx] = bal
    if min(out.values()) < 0:
        raise ValueError(f"{account_id}: остаток уходит в минус ({min(out.values())})")
    tx.loc[list(out), "balance_after"] = pd.Series(out)
    accounts.loc[accounts["account_id"] == account_id, "balance"] = bal


def _add_rent(t: dict[str, pd.DataFrame]) -> dict[str, Any]:
    iban = _cy_iban(ELENA["bank"], ELENA["account"])
    pay_tpl = t["payments"][(t["payments"]["customer_id"] == "cust_andreas")
                            & (t["payments"]["creditor_name"].str.startswith("Kition"))].iloc[-1].to_dict()
    ses_tpl = t["sessions"][t["sessions"]["session_id"] == pay_tpl["session_id"]].iloc[0].to_dict()
    tx_tpl = t["transactions"][t["transactions"]["transaction_id"] == pay_tpl["transaction_id"]].iloc[0].to_dict()
    pays, sess, txs = [], [], []
    for y, m, d, hh, mm, month in RENT_DATES:
        at, key = _ts(y, m, d, hh, mm), f"rent_{y}_{m:02d}"
        login, booked = at - pd.Timedelta(minutes=4), at + pd.Timedelta(seconds=2)
        sess.append({**ses_tpl, "session_id": f"ses_{key}", "login_at": login, "event_time": login, "known_at": login})
        pays.append({**pay_tpl, "payment_id": f"pmt_{key}", "amount": RENT_EUR, "amount_eur": RENT_EUR,
                     "creditor_iban": iban, "creditor_name": ELENA["name"], "creditor_bic": ELENA["bic"],
                     "remittance_info": f"Rent, {month}", "session_id": f"ses_{key}", "requested_at": at,
                     "transaction_id": f"tx_{key}", "event_time": at, "known_at": at})
        txs.append({**tx_tpl, "transaction_id": f"tx_{key}", "booking_datetime": booked, "amount": RENT_EUR,
                    "amount_eur": RENT_EUR, "counterparty_iban": iban, "counterparty_name": ELENA["name"],
                    "category": "RENT" if "RENT" in set(t["transactions"]["category"].dropna()) else "TRANSFER",
                    "remittance_info": f"Rent, {month}", "balance_after": None, "event_time": booked, "known_at": booked})
    t["payments"], t["sessions"] = _append(t["payments"], pays), _append(t["sessions"], sess)
    t["transactions"] = _append(t["transactions"], txs)
    created = _ts(2025, 6, 2, 11, 0)
    pye_tpl = t["payees"][(t["payees"]["customer_id"] == "cust_andreas") & (~t["payees"]["is_own_account"])].iloc[0].to_dict()
    t["payees"] = _append(t["payees"], [{**pye_tpl, "payee_id": "pye_elena_georgiou", "iban": iban, "name": ELENA["name"],
                                        "bank_bic": ELENA["bic"], "bank_country": "CY", "institution_type": "BANK",
                                        "name_type": "PERSON", "created_at": created, "event_time": created,
                                        "known_at": created}])
    return {"name": ELENA["name"], "iban": iban, "bic": ELENA["bic"], "payee_id": "pye_elena_georgiou",
            "payments": len(pays), "amount_eur": RENT_EUR, "debtor_account_id": "acc_andreas_biz"}


def _add_student(t: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    tx_tpl = t["transactions"][t["transactions"]["account_id"] == "acc_student_mule"].iloc[0].to_dict()
    pay_tpl = t["payments"][t["payments"]["customer_id"] == "cust_maria"].iloc[0].to_dict()
    ses_tpl = t["sessions"][t["sessions"]["session_id"] == pay_tpl["session_id"]].iloc[0].to_dict()
    pays, sess, txs, done = [], [], [], []
    for i, (d, hh, mm, direction, amount, name, key, info, ptype, cat) in enumerate(STUDENT_OPS, 1):
        at = _ts(2026, 11, d, hh, mm)
        iban = STUDENT_KNOWN_IBAN.get(name) or _cy_iban(*key)
        tid = f"tx_student_{i}"
        booked = at + pd.Timedelta(seconds=2) if direction == "DEBIT" else at
        txs.append({**tx_tpl, "transaction_id": tid, "booking_datetime": booked, "direction": direction, "amount": amount,
                    "amount_eur": amount, "counterparty_iban": iban, "counterparty_name": name, "payment_type": ptype,
                    "category": cat, "channel": "MOBILE" if direction == "DEBIT" else None, "remittance_info": info,
                    "device_id": "dev_student_mule" if direction == "DEBIT" else None, "balance_after": None,
                    "event_time": booked, "known_at": booked})
        if direction == "DEBIT":
            login = at - pd.Timedelta(minutes=3)
            sess.append({**ses_tpl, "session_id": f"ses_student_{i}", "customer_id": "cust_student_mule",
                         "device_id": "dev_student_mule", "login_at": login, "event_time": login, "known_at": login})
            pays.append({**pay_tpl, "payment_id": f"pmt_student_{i}", "customer_id": "cust_student_mule",
                         "debtor_account_id": "acc_student_mule", "amount": amount, "amount_eur": amount,
                         "creditor_iban": iban, "creditor_name": name, "creditor_bic": None, "remittance_info": info,
                         "payment_type": ptype, "channel": "MOBILE", "device_id": "dev_student_mule",
                         "session_id": f"ses_student_{i}", "requested_at": at, "transaction_id": tid,
                         "event_time": at, "known_at": at})
        done.append({"date": str(at.date()), "direction": direction, "amount_eur": amount, "counterparty": name})
    t["transactions"] = _append(t["transactions"], txs)
    t["payments"], t["sessions"] = _append(t["payments"], pays), _append(t["sessions"], sess)
    return done


def _add_directory_payees(t: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Получатели сценариев «билеты» и «инвестиция»: тип учреждения известен банку заранее.

    Платежей им в истории нет, поэтому для модели они остаются новыми получателями.
    """
    tpl = t["payees"][~t["payees"]["is_own_account"]].iloc[0].to_dict()
    created = _ts(2026, 11, 26, 23, 59)
    targets = [
        ("tickets", TICKETS["name"], _cy_iban(TICKETS["bank"], TICKETS["account"]), TICKETS["bic"], "CY", "BANK"),
        ("coinvault", COINVAULT["name"], _iban("LT", COINVAULT_BBAN), COINVAULT["bic"], "LT", "CRYPTO_VASP"),
    ]
    rows, out = [], []
    for key, name, iban, bic, country, itype in targets:
        for cust in PERSONAS:
            rows.append({**tpl, "payee_id": f"pye_{key}_{cust.removeprefix('cust_')}", "customer_id": cust, "iban": iban,
                         "name": name, "bank_bic": bic, "bank_country": country, "institution_type": itype,
                         "name_type": "COMPANY", "is_own_account": False, "created_at": created, "event_time": created,
                         "known_at": created})
        out.append({"name": name, "iban": iban, "bic": bic, "institution_type": itype})
    t["payees"] = _append(t["payees"], rows)
    return out


CUSTOMER_IDS = {"cust_maria": "demo_maria", "cust_andreas": "demo_andreas", "cust_student_mule": "demo_alex"}
ID_COLUMNS = ("customer_id", "account_id", "debtor_account_id", "device_id", "session_id", "payment_id",
              "transaction_id", "payee_id", "subject_id", "trusted_contact_id")
IBAN_COLUMNS = ("iban", "creditor_iban", "counterparty_iban")
ALEX_NAME = "Alex Ioannou"


def _rename(demo: dict[str, pd.DataFrame], cases: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], str]:
    """Свои идентификаторы и IBAN счетов персон; возвращает (id, iban, прежнее имя студента)."""
    ids: dict[str, str] = {**CUSTOMER_IDS, "acc_student_mule": "demo_acc_alex", "dev_student_mule": "demo_dev_alex"}
    for df in demo.values():
        for col in ID_COLUMNS:
            if col in df.columns:
                for v in df[col].dropna().unique():
                    ids.setdefault(v, f"demo_{v}")
    acc = demo["accounts"].sort_values("account_id")
    ibans = {old: _cy_iban("002", f"00007700{i:08d}") for i, old in enumerate(acc["iban"], 1)}
    old_name = demo["customers"].loc[demo["customers"]["customer_id"] == "cust_student_mule", "display_name"].iloc[0]
    for df in demo.values():
        for col in ID_COLUMNS:
            if col in df.columns:
                df[col] = df[col].map(lambda v: ids.get(v, v))
        for col in IBAN_COLUMNS:
            if col in df.columns:
                df[col] = df[col].map(lambda v: ibans.get(v, v))
        for col in ("display_name", "name", "creditor_name", "counterparty_name"):
            if col in df.columns:
                df[col] = df[col].replace(old_name, ALEX_NAME)

    def walk(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        if isinstance(o, str):
            return ALEX_NAME if o == old_name else ibans.get(o, ids.get(o, o))
        return o

    cases["cases"] = walk(cases["cases"])
    return ids, ibans, old_name


def split(src: Path, demo_out: Path, train_out: Path | None = None) -> dict[str, Any]:
    src, demo_out = Path(src), Path(demo_out)
    train_out = Path(train_out) if train_out else None
    tables = {e: _read(src, e) for e in ENTITIES}
    accounts = tables["accounts"]
    demo_accounts = set(accounts.loc[accounts["customer_id"].isin(PERSONAS), "account_id"])
    demo_payments = set(tables["payments"].loc[tables["payments"]["customer_id"].isin(PERSONAS), "payment_id"])
    demo_tx = set(tables["transactions"].loc[tables["transactions"]["account_id"].isin(demo_accounts), "transaction_id"])
    subjects = set(PERSONAS) | demo_accounts | demo_payments | demo_tx

    def is_demo(entity: str, df: pd.DataFrame) -> pd.Series:
        if entity == "transactions":
            return df["account_id"].isin(demo_accounts)
        if entity == "labels":
            return df["subject_id"].isin(subjects)
        return df["customer_id"].isin(PERSONAS)

    train = {e: df[~is_demo(e, df)].reset_index(drop=True) for e, df in tables.items()}
    demo = {e: df[is_demo(e, df)].reset_index(drop=True) for e, df in tables.items()}

    rent = _add_rent(demo)
    student_ops = _add_student(demo)
    directory = _add_directory_payees(demo)
    for acc in ("acc_andreas_biz", "acc_student_mule"):
        _rebalance(demo["transactions"], demo["accounts"], acc)
    for e in ("sessions", "payments", "transactions"):
        col = {"sessions": "login_at", "payments": "requested_at", "transactions": "booking_datetime"}[e]
        demo[e] = demo[e].sort_values(col, kind="stable").reset_index(drop=True)

    cases = json.loads((src / "control_cases.json").read_text(encoding="utf-8"))
    tpl = next(c for c in cases["cases"] if c["case_id"] == "andreas_usual_supplier")
    rent_case = json.loads(json.dumps(tpl))
    rent_case.update(case_id="andreas_rent_known_payee",
                     description="Андреас платит ежемесячную аренду 450 EUR Elena Georgiou, которой платил 8 раз",
                     expect_at_least=None, expect_at_most="ALLOW")
    rent_case["request"].update(payment_id="cc_andreas_rent", amount=RENT_EUR, creditor_iban=rent["iban"],
                                creditor_name=ELENA["name"], remittance_info="Rent, December")
    rent_case["request"]["session"]["session_id"] = "ses_cc_andreas_rent"
    demo_cases = {**cases, "cases": [*json.loads(json.dumps(cases["cases"])), rent_case]}
    source_ids = {e: set(tables[e].iloc[:, 0]) for e in ENTITIES if e != "labels"}
    source_ibans = set(tables["accounts"]["iban"])
    ids, ibans, old_name = _rename(demo, demo_cases)
    rent["payee_id"], rent["debtor_account_id"] = ids[rent["payee_id"]], ids["acc_andreas_biz"]

    rows: dict[str, dict[str, int]] = {"demo": {}}
    parts = [("demo", demo_out, demo)]
    if train_out:
        rows["train"] = {}
        parts.append(("train", train_out, train))
    for name, out, part in parts:
        out.mkdir(parents=True, exist_ok=True)
        for e in ENTITIES:
            rows[name][e] = write_entity(out / f"{e}.parquet", part[e], e, stored=False)
    (demo_out / "control_cases.json").write_text(json.dumps(demo_cases, ensure_ascii=False, indent=1), encoding="utf-8")
    if train_out:
        (train_out / "control_cases.json").write_text(
            json.dumps({**cases, "cases": []}, ensure_ascii=False, indent=1), encoding="utf-8")

    overlap = {e: len(source_ids[e] & set(demo[e].iloc[:, 0])) for e in source_ids}
    overlap["account_iban"] = len(source_ibans & set(demo["accounts"]["iban"]))
    acc = demo["accounts"]
    report = {
        "source": str(src), "demo": str(demo_out), "train": str(train_out) if train_out else None,
        "rows": rows, "id_overlap_with_source": overlap,
        "personas": {new: {
            "was": old,
            "display_name": demo["customers"].set_index("customer_id").loc[new, "display_name"],
            "devices": sorted(demo["devices"].loc[demo["devices"]["customer_id"] == new, "device_id"]),
            "accounts": acc[acc["customer_id"] == new][["account_id", "account_type", "iban", "balance"]].round(2).to_dict("records"),
        } for old, new in CUSTOMER_IDS.items()},
        "renamed": {"student_display_name": {"was": old_name, "now": ALEX_NAME}},
        "rent": rent, "student_ops": student_ops, "directory_payees": directory,
        "control_cases": [{"case_id": c["case_id"], "payment_id": c["request"]["payment_id"],
                           "customer_id": c["request"]["customer_id"], "creditor_iban": c["request"]["creditor_iban"],
                           "creditor_name": c["request"]["creditor_name"], "amount": c["request"]["amount"],
                           "expect_at_least": c.get("expect_at_least"), "expect_at_most": c.get("expect_at_most")}
                          for c in demo_cases["cases"]],
    }
    for _, out, _ in parts:
        (out / "demosplit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report
