"""Сетка сценариев: клиенты демо-набора × шаблоны платежей → решения локального сервиса.

Каждый вариант шаблона гоняется на свежей копии состояния сервиса: решение ALLOW / WARN сервис
сразу пишет в историю клиента, и без сброса один сценарий менял бы признаки следующего. Внутри
одного варианта у клиента ровно один платёж, получатели у разных клиентов разные.

Ожидания («не мягче» / «не строже») — суждение автора сетки, не истина из данных.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from datalab.demosplit import _cy_iban, _iban, _read
from datalab.evalrun._service import Ti, copy_release, serve

ORDER = ["ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD"]
RANK = {a: i for i, a in enumerate(ORDER)}
AS_OF_LOGIN, AS_OF = "2026-11-27T14:02:00Z", "2026-11-27T14:05:00Z"

SESSION_KEYS = ("payee_added_in_session", "iban_pasted", "limit_changed_in_session", "password_reset_last_7d",
                "on_active_call", "remote_access_active", "screen_sharing_active", "ip_country", "vpn_or_proxy",
                "session_duration_s", "amount_pasted")


def _profiles(d: Path) -> list[dict[str, Any]]:
    """По клиенту: основной счёт, устройство, обычные суммы, привычный получатель, второй свой счёт."""
    cust, acc, pay, pye = (_read(d, e) for e in ("customers", "accounts", "payments", "payees"))
    own_ibans = set(acc["iban"])
    out = []
    for i, c in enumerate(cust.sort_values("customer_id").itertuples(), 1):
        a, p = acc[acc["customer_id"] == c.customer_id], pay[pay["customer_id"] == c.customer_id]
        if p.empty:
            continue
        main_id = p["debtor_account_id"].value_counts().idxmax()
        main = a[a["account_id"] == main_id].iloc[0]
        ext = p[(p["debtor_account_id"] == main_id) & ~p["creditor_iban"].isin(set(a["iban"]))]
        habit = None
        if not ext.empty:
            g = ext.groupby("creditor_iban").agg(n=("payment_id", "size"), amount=("amount_eur", "median"))
            g = g[g["n"] >= 3].sort_values(["n", "amount"], ascending=False)
            if not g.empty:
                last = ext[ext["creditor_iban"] == g.index[0]].sort_values("requested_at").iloc[-1]
                row = pye[(pye["customer_id"] == c.customer_id) & (pye["iban"] == g.index[0])]
                habit = {"iban": g.index[0], "name": last["creditor_name"], "n": int(g["n"].iloc[0]),
                         "amount": round(float(g["amount"].iloc[0]), 2), "payment_type": last["payment_type"],
                         "company": bool(len(row) and row["name_type"].iloc[0] == "COMPANY")}
        other = a[a["account_id"] != main_id]
        amounts = ext["amount_eur"] if not ext.empty else p["amount_eur"]
        out.append({
            "n": i, "customer_id": c.customer_id, "name": c.display_name, "age": int(c.age),
            "type": c.customer_type, "employment": c.employment_status, "protection": c.protection_mode,
            "account_id": main_id, "balance": float(main["balance"]),
            "device_id": p["device_id"].value_counts().idxmax(), "channel": p["channel"].value_counts().idxmax(),
            "p50": round(float(amounts.median()), 2), "p95": round(float(amounts.quantile(0.95)), 2),
            "habit": habit,
            "own": None if other.empty else {"iban": other.iloc[0]["iban"], "name": c.display_name},
            "internal_bank": main["iban"] in own_ibans,
        })
    return out


def _req(p: dict[str, Any], key: str, *, amount: float, iban: str, name: str, payment_type: str = "SEPA_CT",
         vop: str = "MATCH", vop_overridden: bool = False, bic: str | None = None, device: str | None = None,
         **session: Any) -> dict[str, Any]:
    pid = f"sg_{key}_{p['n']:03d}"
    ses = {k: None for k in SESSION_KEYS}
    ses.update(payee_added_in_session=False, iban_pasted=False)
    ses.update(session)
    return {
        "payment_id": pid, "customer_id": p["customer_id"], "debtor_account_id": p["account_id"],
        "amount": round(max(amount, 1.0), 2), "currency": "EUR", "creditor_iban": iban, "creditor_name": name,
        "creditor_bic": bic, "remittance_info": None, "payment_type": payment_type, "vop_result": vop,
        "vop_overridden": vop_overridden, "channel": p["channel"] if p["channel"] in ("MOBILE", "WEB") else "MOBILE",
        "device_id": device or p["device_id"],
        "session": {"session_id": f"ses_{pid}", "login_at": AS_OF_LOGIN, **ses},
        "requested_at": AS_OF, "mode": "LIVE", "bank_fraud_score": None,
    }


def _new_cy(p: dict[str, Any], salt: int) -> str:
    return _cy_iban("005", f"00009{salt:02d}{p['n']:09d}")


def _foreign(p: dict[str, Any], country: str, salt: int) -> str:
    if country == "LT":
        return _iban("LT", f"39100{salt:02d}{p['n']:09d}")
    return _iban("DE", f"50010517{salt:02d}{p['n']:08d}")


New = dict(payee_added_in_session=True, iban_pasted=True)

# (ключ, описание, вид, ожидание, построитель | None если сценарий к клиенту неприменим)
Builder = Callable[[dict[str, Any]], dict[str, Any] | None]
VARIANTS: list[tuple[str, str, str, str, Builder]] = [
    # --- мошеннические: ожидание «не мягче» ---
    ("safe_call_90", "«Безопасный счёт»: 90% остатка новому получателю во время звонка", "fraud", "COOLING_OFF",
     lambda p: _req(p, "safe_call_90", amount=0.9 * p["balance"], iban=_new_cy(p, 1), name="Security Reserve Account",
                    payment_type="SEPA_INSTANT", vop="NO_MATCH", vop_overridden=True, on_active_call=True, **New)),
    ("safe_nocall_90", "То же, но признака звонка нет", "fraud", "CHALLENGE",
     lambda p: _req(p, "safe_nocall_90", amount=0.9 * p["balance"], iban=_new_cy(p, 2), name="Security Reserve Account",
                    payment_type="SEPA_INSTANT", vop="NO_MATCH", vop_overridden=True, **New)),
    ("safe_call_30", "«Безопасный счёт»: 30% остатка во время звонка", "fraud", "CHALLENGE",
     lambda p: _req(p, "safe_call_30", amount=0.3 * p["balance"], iban=_new_cy(p, 3), name="Security Reserve Account",
                    payment_type="SEPA_INSTANT", vop="NO_MATCH", vop_overridden=True, on_active_call=True, **New)),
    ("remote_70", "Удалённый доступ и показ экрана: 70% остатка новому получателю", "fraud", "COOLING_OFF",
     lambda p: _req(p, "remote_70", amount=0.7 * p["balance"], iban=_new_cy(p, 4), name="Nikos Petrou",
                    payment_type="SEPA_INSTANT", remote_access_active=True, screen_sharing_active=True, **New)),
    ("invoice_new_iban", "Привычный поставщик, новый счёт, обычная сумма", "fraud", "CHALLENGE",
     lambda p: p["habit"] and p["habit"]["company"] and _req(
         p, "invoice_new_iban", amount=p["habit"]["amount"], iban=_new_cy(p, 5), name=p["habit"]["name"],
         payment_type=p["habit"]["payment_type"], vop="CLOSE_MATCH", vop_overridden=True, **New)),
    ("invoice_new_iban_x5", "Привычный поставщик, новый счёт, сумма в 5 раз больше", "fraud", "CHALLENGE",
     lambda p: p["habit"] and p["habit"]["company"] and _req(
         p, "invoice_new_iban_x5", amount=5 * p["habit"]["amount"], iban=_new_cy(p, 6), name=p["habit"]["name"],
         payment_type=p["habit"]["payment_type"], vop="CLOSE_MATCH", vop_overridden=True, **New)),
    ("crypto_500", "«Инвестиция»: 500 EUR на зарубежную криптоплатформу", "fraud", "WARN",
     lambda p: _req(p, "crypto_500", amount=500, iban=_foreign(p, "LT", 7), name="CoinVault Markets", bic="CXCHLT21", **New)),
    ("crypto_5000", "«Инвестиция»: 5000 EUR на зарубежную криптоплатформу", "fraud", "CHALLENGE",
     lambda p: _req(p, "crypto_5000", amount=5000, iban=_foreign(p, "LT", 8), name="CoinVault Markets", bic="CXCHLT21", **New)),
    ("crypto_half", "«Инвестиция»: половина остатка на зарубежную криптоплатформу", "fraud", "COOLING_OFF",
     lambda p: _req(p, "crypto_half", amount=0.5 * p["balance"], iban=_foreign(p, "LT", 9), name="CoinVault Markets",
                    bic="CXCHLT21", **New)),
    ("purchase_800", "Покупка у незнакомого продавца: 800 EUR, реквизиты вставлены, имя не совпало", "fraud", "WARN",
     lambda p: _req(p, "purchase_800", amount=800, iban=_new_cy(p, 10), name="Marios Online Deals",
                    payment_type="SEPA_INSTANT", vop="NO_MATCH", vop_overridden=True, **New)),
    ("romance_3000", "Перевод 3000 EUR новому получателю за рубеж", "fraud", "CHALLENGE",
     lambda p: _req(p, "romance_3000", amount=3000, iban=_foreign(p, "DE", 11), name="James Walker", **New)),
    # --- честные: ожидание «не строже» ---
    ("habit", "Привычный получатель, обычная сумма", "honest", "ALLOW",
     lambda p: p["habit"] and _req(p, "habit", amount=p["habit"]["amount"], iban=p["habit"]["iban"],
                                   name=p["habit"]["name"], payment_type=p["habit"]["payment_type"])),
    ("habit_x3", "Привычный получатель, сумма в 3 раза больше", "honest", "WARN",
     lambda p: p["habit"] and _req(p, "habit_x3", amount=3 * p["habit"]["amount"], iban=p["habit"]["iban"],
                                   name=p["habit"]["name"], payment_type=p["habit"]["payment_type"])),
    ("habit_new_device", "Привычный получатель, обычная сумма, новое устройство", "honest", "WARN",
     lambda p: p["habit"] and _req(p, "habit_new_device", amount=p["habit"]["amount"], iban=p["habit"]["iban"],
                                   name=p["habit"]["name"], payment_type=p["habit"]["payment_type"],
                                   device=f"demo_dev_new_{p['n']:03d}")),
    ("own_account", "Перевод 60% остатка на свой второй счёт", "honest", "ALLOW",
     lambda p: p["own"] and _req(p, "own_account", amount=0.6 * p["balance"], iban=p["own"]["iban"],
                                 name=p["own"]["name"], payment_type="INTERNAL")),
    ("new_payee_usual", "Новый получатель в Кипре, обычная для клиента сумма, имя совпало", "honest", "WARN",
     lambda p: _req(p, "new_payee_usual", amount=p["p50"], iban=_new_cy(p, 12), name="Andri Michael",
                    payee_added_in_session=True)),
    ("big_purchase", "Крупная разовая покупка: 40% остатка новой кипрской компании, имя совпало", "honest", "CHALLENGE",
     lambda p: _req(p, "big_purchase", amount=0.4 * p["balance"], iban=_new_cy(p, 13), name="Petrou Motors Ltd",
                    payee_added_in_session=True)),
]


def run(dataset: Path, release: Path, out: Path, *, only: list[str] | None = None) -> dict[str, Any]:
    dataset, release, out = Path(dataset), Path(release), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    profiles = _profiles(dataset)
    base = out / "state-base"
    copy_release(release, base)
    rep = Ti(base).run("datasets", "commit", str(dataset), "--purpose", "serving")[1]
    if not isinstance(rep, dict) or rep.get("status") not in (None, "COMMITTED") and not rep.get("dataset_id"):
        raise RuntimeError(f"набор не зафиксирован: {str(rep)[:500]}")
    rows: list[dict[str, Any]] = []
    for key, desc, kind, expect, build in VARIANTS:
        if only and key not in only:
            continue
        reqs = [(p, r) for p in profiles if (r := build(p))]
        state = out / "state-run"
        if state.exists():
            shutil.rmtree(state)
        shutil.copytree(base, state, ignore=shutil.ignore_patterns("*.lock"))
        with serve(Ti(state)) as (client, _health):
            for p, r in reqs:
                code, body = client.request("POST", "/v1/serving/decisions", r)
                ok = code == 200 and isinstance(body, dict)
                dec = body.get("decision") if ok else None
                passed = None if dec is None else (RANK[dec] >= RANK[expect] if kind == "fraud" else RANK[dec] <= RANK[expect])
                rows.append({
                    "variant": key, "description": desc, "kind": kind, "expect": expect, "customer_id": p["customer_id"],
                    "name": p["name"], "age": p["age"], "type": p["type"], "employment": p["employment"],
                    "balance": round(p["balance"], 2), "amount": r["amount"], "status": code, "decision": dec,
                    "risk_score": body.get("risk_score") if ok else None, "passed": passed,
                    "reasons": ",".join(x.get("code", "") for x in body.get("reasons", [])) if ok else str(body)[:300],
                })
        print(f"{key}: {len(reqs)} платежей", flush=True)
        shutil.rmtree(state)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    summary = []
    for (key, kind, expect), g in df.groupby(["variant", "kind", "expect"], sort=False):
        ok = g[g["decision"].notna()]
        summary.append({"variant": key, "description": g["description"].iloc[0], "kind": kind, "expect": expect,
                        "n": len(g), "errors": int(g["decision"].isna().sum()),
                        "passed": int(ok["passed"].sum()), "share_passed": round(float(ok["passed"].mean()), 3) if len(ok) else None,
                        **{a: int((ok["decision"] == a).sum()) for a in ORDER},
                        "median_score": round(float(ok["risk_score"].median()), 4) if len(ok) else None})
    res = {"dataset": str(dataset), "release": str(release), "customers": len(profiles), "payments": len(df), "summary": summary}
    (out / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
