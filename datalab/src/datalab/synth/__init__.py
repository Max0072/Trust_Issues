"""A synthetic world of Bank of Cyprus customers in the upload form of the upload contract.

Requirements: docs/spec/data-spec.md ("Synthetic dataset"), docs/MODULES.md
("sources/generator"), the docstring of the ``ti.sources.generator`` stub. Writes to ``out_dir``:
customers, accounts, devices, sessions, payees, transactions, payments, labels (``.parquet``,
``write_entity(..., stored=False)``), ``control_cases.json`` and ``generator_report.json``.

How the world works
-------------------
* Personas (pensioners, self-employed, employees, students, SME) and demo personas with ids from
  ``DEMO_PERSONAS``. All numbers live in :mod:`datalab.synth.params` with a "where from" note: a fact from
  ``datalab/calibration/findings.json`` (key and reliability), a UK/EU transfer, an assumption or
  a deliberate inflation. The report checks the world against the facts (``calibration_check``) and lists
  the inflations (``intentional_inflation``).
* Operations are "src → dst" transfers, where each side is a BoC account or an external counterparty.
  They are executed strictly in time order against the balance: the bank rejects a debit without cover
  (order REJECTED), so ``balance_after`` never goes negative.
* Digital transfers are ``payments`` (+ session, device, VoP, the bank's fraud score);
  card, ATM, salary, standing orders and branch are ``transactions`` only.
* Schemes SAFE_ACCOUNT, INVESTMENT, ROMANCE, INVOICE, PURCHASE, OTHER: indicators appear with
  some probability, and honest customers have the same indicators individually (large first payments,
  honest calls and VoP mismatches, small transfers to exchanges, a supplier changing banks…).
* Mules are BoC accounts: inflows from BoC customer victims and from victims at other banks, fast cash-out
  to exchanges, EMIs, other mules, by card and in cash; after confirmation the account is frozen.
  Mule age and account age at recruitment follow FCA/Cifas data: new accounts opened for the scheme and
  old accounts recruited later (at banks ~45% of mules are accounts older than 2 years).
* Labels: FRAUD on complaint (the delay is a distribution, some cases have no complaint), PROBABLE_FRAUD,
  FRAUD_OTHER (mule cash-outs), MULE / NOT_MULE, DISPUTE, FALSE_CLAIM. HONEST is not written:
  the service sets it on maturity. Label ``known_at`` is no later than the end of the period.
* ``transactions.fraud_label`` is the synthetic ground truth; the service's features do not read this field
  (checked against ``src/ti/features``). PURCHASE and OTHER appear in it as ``FRAUD_OTHER``: the
  contract's ``FraudLabel`` enum has no separate values for them.

Determinism: each component has its own random number stream derived from ``seed``; identifiers
are random (they do not encode the label), rows are sorted by ``event_time`` and key.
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
    """Victims' payments to a mule after it is frozen go to the fraudsters' external account."""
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
    """Generate the world and write the upload form to ``out_dir``. Same arguments → same files."""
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
            "transactions.fraud_label: PURCHASE and OTHER are recorded as FRAUD_OTHER (FraudLabel has no separate values)",
            "payees: snapshot at known_at = created_at (first_paid_at = null, counters 0) — features do not use them",
            "accounts: known_at = end of period, balance — balance at that moment (as in the tests/fixtures sample)",
            "devices.remote_access_detected, sessions.vpn_or_proxy/session_duration_s/amount_pasted — null (no source)",
            "SDK signals (call, remote access, screen sharing) are known on Android with SDK (and on iOS with SDK if sdk.ios_signals), otherwise null",
            "card, ATM, salary, standing orders and branch payments — transactions only, no payments",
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
