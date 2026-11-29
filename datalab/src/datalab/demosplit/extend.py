"""Большой демо-набор: готовый набор персон + выборка клиентов из другого мира.

``python -m datalab.demosplit.extend --base <demo-personas> --world <upload> --out <dir> [--n 50]``

Персоны из ``base`` переносятся без изменений (их id и IBAN уже использует демо-банк). Клиенты из
``world`` получают id с префиксом ``demo_`` и свои IBAN счетов, поэтому набор не пересекается ни с
миром-источником, ни с обучающим миром. К контрольным случаям персон добавляются случаи «привычный
платёж давнему получателю» по нескольким новым клиентам.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from datalab.demosplit import ENTITIES, IBAN_COLUMNS, ID_COLUMNS, PERSONAS, _cy_iban, _read
from ti.contracts.entities import write_entity

# Состав выборки: (отбор, сколько). Всего 45 + 5 принудительно включённых.
QUOTAS = [
    (("RETAIL", "EMPLOYED"), 15), (("RETAIL", "SELF_EMPLOYED"), 6), (("RETAIL", "RETIRED"), 8),
    (("RETAIL", "STUDENT"), 5), (("RETAIL", "UNEMPLOYED"), 2), (("SME", None), 9),
]
FORCED_MULES, FORCED_VICTIMS = 2, 3
MIN_PAYMENTS = 15
HABIT_CASES, HABIT_MIN_PAYMENTS = 5, 6


def _pick(t: dict[str, pd.DataFrame], n: int, seed: int) -> list[str]:
    cust = t["customers"][~t["customers"]["customer_id"].isin(PERSONAS)]
    counts = t["payments"].groupby("customer_id").size()
    active = cust[cust["customer_id"].map(counts).fillna(0) >= MIN_PAYMENTS]
    lab, acc = t["labels"], t["accounts"]
    mule_acc = set(lab.loc[(lab["subject_type"] == "ACCOUNT") & (lab["label"] == "MULE"), "subject_id"])
    mules = sorted(set(acc.loc[acc["account_id"].isin(mule_acc), "customer_id"]) - set(PERSONAS))
    fraud_pay = set(lab.loc[(lab["subject_type"] == "PAYMENT") & (lab["label"] == "FRAUD"), "subject_id"])
    victims = sorted(set(t["payments"].loc[t["payments"]["payment_id"].isin(fraud_pay), "customer_id"])
                     & set(active["customer_id"]))
    chosen: list[str] = []
    for pool, k in ((mules, FORCED_MULES), (victims, FORCED_VICTIMS)):
        chosen += list(pd.Series([c for c in pool if c not in chosen]).sample(k, random_state=seed))
    scale = (n - len(chosen)) / sum(k for _, k in QUOTAS)
    for (ctype, emp), k in QUOTAS:
        m = (active["customer_type"] == ctype) & ~active["customer_id"].isin(chosen)
        if emp:
            m &= active["employment_status"] == emp
        chosen += list(active.loc[m, "customer_id"].sort_values().sample(round(k * scale), random_state=seed))
    return chosen


def _subset(t: dict[str, pd.DataFrame], customers: list[str]) -> dict[str, pd.DataFrame]:
    accounts = set(t["accounts"].loc[t["accounts"]["customer_id"].isin(customers), "account_id"])
    payments = set(t["payments"].loc[t["payments"]["customer_id"].isin(customers), "payment_id"])
    tx = set(t["transactions"].loc[t["transactions"]["account_id"].isin(accounts), "transaction_id"])
    subjects = set(customers) | accounts | payments | tx
    out = {}
    for e, df in t.items():
        if e == "transactions":
            m = df["account_id"].isin(accounts)
        elif e == "labels":
            m = df["subject_id"].isin(subjects)
        else:
            m = df["customer_id"].isin(customers)
        out[e] = df[m].reset_index(drop=True)
    return out


def _rename(part: dict[str, pd.DataFrame]) -> tuple[dict[str, str], dict[str, str]]:
    ids: dict[str, str] = {}
    for df in part.values():
        for col in ID_COLUMNS:
            if col in df.columns:
                for v in df[col].dropna().unique():
                    ids.setdefault(v, f"demo_{v}")
    acc = part["accounts"].sort_values("account_id")
    ibans = {old: _cy_iban("002", f"00007701{i:08d}") for i, old in enumerate(acc["iban"], 1)}
    for df in part.values():
        for col in ID_COLUMNS:
            if col in df.columns:
                df[col] = df[col].map(lambda v: ids.get(v, v))
        for col in IBAN_COLUMNS:
            if col in df.columns:
                df[col] = df[col].map(lambda v: ibans.get(v, v))
    return ids, ibans


def _habit_cases(part: dict[str, pd.DataFrame], template: dict[str, Any]) -> list[dict[str, Any]]:
    """Привычный платёж: получатель не свой, платили не меньше HABIT_MIN_PAYMENTS раз; сумма — медиана."""
    pay = part["payments"]
    own = set(part["payees"].loc[part["payees"]["is_own_account"], "iban"])
    g = (pay[~pay["creditor_iban"].isin(own)].groupby(["customer_id", "creditor_iban"])
         .agg(n=("payment_id", "size"), amount=("amount_eur", "median"), last=("requested_at", "max")).reset_index())
    g = g[g["n"] >= HABIT_MIN_PAYMENTS].sort_values(["n", "customer_id"], ascending=[False, True])
    g = g.drop_duplicates("customer_id").head(HABIT_CASES)
    names = part["customers"].set_index("customer_id")["display_name"]
    cases = []
    for i, r in enumerate(g.itertuples(), 1):
        last = pay[(pay["customer_id"] == r.customer_id) & (pay["creditor_iban"] == r.creditor_iban)].sort_values("requested_at").iloc[-1]
        c = json.loads(json.dumps(template))
        c.update(case_id=f"habit_{i}", expect_at_least=None, expect_at_most="ALLOW",
                 description=f"{names[r.customer_id]} платит привычную сумму получателю {last['creditor_name']}, "
                             f"которому платил(а) {r.n} раз")
        c["request"].update(payment_id=f"cc_habit_{i}", customer_id=r.customer_id,
                            debtor_account_id=last["debtor_account_id"], amount=round(float(r.amount), 2),
                            creditor_iban=r.creditor_iban, creditor_name=last["creditor_name"], creditor_bic=None,
                            remittance_info=None, payment_type=last["payment_type"], channel=last["channel"],
                            device_id=last["device_id"])
        c["request"]["session"]["session_id"] = f"ses_cc_habit_{i}"
        cases.append(c)
    return cases


def extend(base: Path, world: Path, out: Path, n: int = 50, seed: int = 1) -> dict[str, Any]:
    base, world, out = Path(base), Path(world), Path(out)
    src = {e: _read(world, e) for e in ENTITIES}
    chosen = _pick(src, n, seed)
    part = _subset(src, chosen)
    _rename(part)
    old = {e: _read(base, e) for e in ENTITIES}
    merged = {}
    for e in ENTITIES:
        key = old[e].columns[0]
        if e != "labels" and set(old[e][key]) & set(part[e][key]):
            raise ValueError(f"{e}: id новых клиентов совпали с id персон")
        merged[e] = pd.concat([old[e], part[e][old[e].columns]], ignore_index=True)
    if merged["accounts"]["iban"].duplicated().any():
        raise ValueError("accounts: повтор IBAN")

    cases = json.loads((base / "control_cases.json").read_text(encoding="utf-8"))
    template = next(c for c in cases["cases"] if c["case_id"] == "andreas_usual_supplier")
    cases["cases"] += _habit_cases(part, template)

    out.mkdir(parents=True, exist_ok=True)
    rows = {e: write_entity(out / f"{e}.parquet", merged[e], e, stored=False) for e in ENTITIES}
    (out / "control_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")

    cust, acc = part["customers"], part["accounts"]
    lab = part["labels"]
    report = {
        "base": str(base), "world": str(world), "out": str(out), "seed": seed, "rows": rows,
        "customers_total": len(merged["customers"]), "customers_added": len(cust),
        "added_by_type": cust.groupby(["customer_type", "employment_status"]).size().reset_index(name="n").to_dict("records"),
        "labels_added": lab.groupby(["subject_type", "label"]).size().reset_index(name="n").to_dict("records"),
        "customers": [{
            "customer_id": c.customer_id, "display_name": c.display_name, "age": int(c.age),
            "customer_type": c.customer_type, "employment_status": c.employment_status,
            "accounts": acc[acc["customer_id"] == c.customer_id][["account_id", "account_type", "iban", "balance"]].round(2).to_dict("records"),
            "devices": sorted(part["devices"].loc[part["devices"]["customer_id"] == c.customer_id, "device_id"]),
            "payments": int((part["payments"]["customer_id"] == c.customer_id).sum()),
        } for c in cust.itertuples()],
        "control_cases": [{"case_id": c["case_id"], "customer_id": c["request"]["customer_id"],
                           "creditor_name": c["request"]["creditor_name"], "amount": c["request"]["amount"],
                           "expect_at_least": c.get("expect_at_least"), "expect_at_most": c.get("expect_at_most")}
                          for c in cases["cases"]],
    }
    (out / "demoextend_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Персоны демо + выборка клиентов из мира → большой демо-набор")
    p.add_argument("--base", type=Path, required=True, help="готовый набор персон (выход datalab.demosplit)")
    p.add_argument("--world", type=Path, required=True, help="мир-источник в upload-форме")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    r = extend(a.base, a.world, a.out, a.n, a.seed)
    print(json.dumps({k: v for k, v in r.items() if k != "customers"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
