"""Синтетический мир клиентов Bank of Cyprus в upload-форме контракта загрузки.

Требования — docs/spec/data-spec.md («Синтетический датасет»), docs/MODULES.md
(«sources/generator»), докстринг заглушки ``ti.sources.generator``. Пишет в ``out_dir``:
customers, accounts, devices, sessions, payees, transactions, payments, labels (``.parquet``,
``write_entity(..., stored=False)``), ``control_cases.json`` и ``generator_report.json``.

Как устроен мир
---------------
* Персоны (пенсионеры, самозанятые, сотрудники, студенты, SME) и демо-персонажи с id из
  ``DEMO_PERSONAS``. Все числа — в :mod:`datalab.synth.params` с пометкой «откуда»: факт из
  ``datalab/calibration/findings.json`` (ключ и надёжность), перенос UK/ЕС, допущение или
  намеренное завышение. Отчёт сверяет мир с фактами (``calibration_check``) и перечисляет
  завышения (``intentional_inflation``).
* Операции — переводы «src → dst», где каждая сторона — счёт BoC или внешний контрагент.
  Они исполняются строго по времени с остатком: списание без покрытия банк отклоняет
  (поручение REJECTED), поэтому ``balance_after`` никогда не уходит в минус.
* Цифровые переводы — это ``payments`` (+ сессия, устройство, VoP, фрод-скор банка);
  карта, банкомат, зарплата, постоянные поручения и отделение — только ``transactions``.
* Схемы SAFE_ACCOUNT, INVESTMENT, ROMANCE, INVOICE, PURCHASE, OTHER: признаки появляются с
  вероятностью, и у честных клиентов есть те же признаки по отдельности (крупные первые платежи,
  честные звонки и несовпадения VoP, мелкие переводы на биржи, смена банка поставщиком…).
* Дропы — счета BoC: входящие от жертв-клиентов BoC и от жертв других банков, быстрый вывод
  на биржи, EMI, другим дропам, картой и наличными; после подтверждения счёт заморожен.
  Возраст дропов и возраст счёта при вербовке — по данным FCA/Cifas: новые счета под схему и
  старые счета, завербованные позже (у банков ~45% дропов — счета старше 2 лет).
* Метки: FRAUD по жалобе (задержка — распределение, часть случаев без жалобы), PROBABLE_FRAUD,
  FRAUD_OTHER (вывод дропов), MULE / NOT_MULE, DISPUTE, FALSE_CLAIM. HONEST не пишется:
  его ставит сервис созреванием. ``known_at`` меток не позже конца периода.
* ``transactions.fraud_label`` — правда синтетики; признаки сервиса это поле не читают
  (проверено по ``src/ti/features``). PURCHASE и OTHER в нём — ``FRAUD_OTHER``: в
  перечислении ``FraudLabel`` контракта отдельных значений нет.

Детерминизм: у каждого компонента свой поток случайных чисел от ``seed``; идентификаторы
случайные (не кодируют метку), строки отсортированы по ``event_time`` и ключу.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ti.contracts import DEMO_PERSONAS, GenerationSummary, write_control_cases
from ti.contracts.entities import write_entity

from datalab.synth.core import PROCS, Ops, PT
from datalab.synth.devices import build_devices
from datalab.synth.execute import build_entities, execute
from datalab.synth.fraud import Dest, finalize_mule_detection, generate_fraud, mule_devices, mule_flows, plan_mules, ptype_for
from datalab.synth.honest import honest_ops
from datalab.synth.output import build_control_cases, build_labels, calibration_check, intentional_inflation, world_stats
from datalab.synth.params import PROFILES, WorldParams, make_params, params_report
from datalab.synth.population import build_population
from datalab.synth.core import stream

__all__ = ["generate", "make_params", "PROFILES", "WorldParams", "ENTITIES"]

ENTITIES = ("customers", "accounts", "devices", "sessions", "payees", "transactions", "payments", "labels")


def _retarget_after_detection(w, ops: Ops, plan, dest: Dest) -> int:
    """Платежи жертв на дропа после его заморозки уходят на внешний счёт мошенников."""
    n = 0
    fraud_proc = PROCS.index("fraud") if "fraud" in PROCS else -1
    for ch in ops.chunks:
        if ch["proc"][0] != fraud_proc:
            continue
        for i in np.flatnonzero(ch["mule_idx"] >= 0):
            m = int(ch["mule_idx"][i])
            if ch["t"][i] >= plan.detect_t[m] or ch["t"][i] >= plan.a1[m]:
                p, _ = dest.party("cy_person", int(ch["t"][i]))
                ch["dst_party"][i], ch["dst"][i], ch["mule_idx"][i] = p, -1, -1
                ch["ptype"][i] = ptype_for(w, p, ch["ptype"][i] == PT["SEPA_INSTANT"])
                n += 1
    return n


def generate(
    out_dir: Path,
    *,
    customers: int = 2000,
    seed: int = 42,
    params: WorldParams | dict[str, Any] | None = None,
    profile: str = "base",
    history_days: int | None = None,
    eval_days: int | None = None,
    eval_end: datetime | None = None,
) -> GenerationSummary:
    """Сгенерировать мир и записать upload-форму в ``out_dir``. Одинаковые аргументы → одинаковые файлы."""
    started = time.perf_counter()
    if isinstance(params, WorldParams):
        p = params
    else:
        p = make_params(profile, params or {})
    if history_days is not None:
        p.period.history_days = history_days
    if eval_days is not None:
        p.period.eval_days = eval_days
    if eval_end is not None:
        p.period.eval_end = eval_end.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    w = build_population(p, customers, seed)
    plan = plan_mules(w)
    d = build_devices(w)
    mule_devices(w, d, plan)
    ops = Ops()
    h = honest_ops(w, ops)
    cases = generate_fraud(w, ops, d, plan, h["supplier_links"])
    finalize_mule_detection(w, plan, cases)
    retargeted = _retarget_after_detection(w, ops, plan, Dest(w, plan, stream(seed, "retarget")))
    fraud_proc = PROCS.index("fraud") if "fraud" in PROCS else -1
    victim_inflows = [(int(ch["mule_idx"][i]), int(ch["t"][i]))
                      for ch in ops.chunks if ch["proc"][0] == fraud_proc
                      for i in np.flatnonzero((ch["mule_idx"] >= 0) & ~ch["cancel"])]
    mule_flows(w, ops, d, plan, victim_inflows)
    frame = ops.frame()
    ex = execute(w, frame, d, plan)
    labels, lstats = build_labels(w, ex, plan, cases)
    tables = build_entities(w, ex, d, ops.remits)
    tables["labels"] = labels
    rows: dict[str, int] = {}
    for e in ENTITIES:
        rows[e] = write_entity(out / f"{e}.parquet", tables[e], e, stored=False)
    cc = build_control_cases(w, ex, d)
    write_control_cases(out / "control_cases.json", cc)

    stats = world_stats(w, ex, tables)
    check = calibration_check(w, ex, plan, lstats)
    report = {
        "generator": "datalab.synth",
        "profile": profile if not isinstance(params, WorldParams) else "custom",
        "seed": seed,
        "customers": customers,
        "period": {"from": _iso(w.t0), "to": _iso(w.t1), "history_days": p.period.history_days, "eval_days": p.period.eval_days,
                   "eval_from": _iso(w.t1 - p.period.eval_days * 86400)},
        "rows": rows,
        "personas": {k: v.customer_id for k, v in DEMO_PERSONAS.items()},
        "persona_counts": {str(k): int(v) for k, v in zip(*np.unique(w.persona, return_counts=True))},
        "cases_by_scheme": lstats["cases"],
        "mules": lstats["mules"],
        "labels": lstats["label_counts"],
        "victim_payments_retargeted_after_mule_freeze": retargeted,
        "world": stats,
        "calibration_check": check,
        "intentional_inflation": intentional_inflation(w, check),
        "contract_notes": [
            "transactions.fraud_label: PURCHASE и OTHER записаны как FRAUD_OTHER (в FraudLabel нет отдельных значений)",
            "payees: снимок на known_at = created_at (first_paid_at = null, счётчики 0) — признаки их не используют",
            "accounts: known_at = конец периода, balance — остаток на этот момент (как в образце tests/fixtures)",
            "devices.remote_access_detected, sessions.vpn_or_proxy/session_duration_s/amount_pasted — null (нет источника)",
            "SDK-сигналы (звонок, удалённый доступ, демонстрация экрана) известны на Android с SDK (и на iOS с SDK, если sdk.ios_signals), иначе null",
            "карта, банкомат, зарплата, постоянные поручения и платежи в отделении — только transactions, без payments",
        ],
        "assumptions": params_report(p),
    }
    (out / "generator_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return GenerationSummary(
        out_dir=str(out), seed=seed, customers=customers, rows=rows,
        period_from=datetime.fromtimestamp(w.t0, tz=timezone.utc), period_to=datetime.fromtimestamp(w.t1, tz=timezone.utc),
        personas={"maria": DEMO_PERSONAS["maria"].customer_id, "andreas": DEMO_PERSONAS["andreas"].customer_id,
                  "mule_student": DEMO_PERSONAS["mule_student"].customer_id},
        control_cases_file=str(out / "control_cases.json"),
        extra={"cases_by_scheme": lstats["cases"], "mules": lstats["mules"], "elapsed_s": round(time.perf_counter() - started, 2)},
    )


def _iso(sec: int) -> str:
    return datetime.fromtimestamp(int(sec), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
