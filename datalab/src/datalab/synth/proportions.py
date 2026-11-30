"""Checks a world against target shares: ``python -m datalab.synth.proportions <world folder> [report file]``.

Writes ``proportions_check.json`` next to the world: the fraud mix by case count and by amount
against UK Finance (keys uk.app.by_type.2025 in ``calibration/findings.json``; there is no breakdown for Cyprus or
the EU), the average loss per case, session signals by scheme and for honest payments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import duckdb

from datalab.synth.params import make_params

SIGNALS = ("on_active_call", "remote_access_active", "screen_sharing_active", "iban_pasted", "payee_added_in_session")


def check(world: Path, out_file: Path | None = None) -> dict[str, Any]:
    world = Path(world)
    rep = json.loads((world / "generator_report.json").read_text(encoding="utf-8"))
    fp = make_params().fraud
    tot = sum(s.share_of_cases for s in fp.schemes.values())
    uk_value = {k: s.share_of_cases * (s.uk_avg_loss_per_case_gbp or 0) for k, s in fp.schemes.items()}
    cases = rep["cases_by_scheme"]
    n_cases = sum(c["cases"] for c in cases.values())
    eur = sum(c["amount_eur_executed"] for c in cases.values())
    schemes = {}
    for k, c in cases.items():
        s = fp.schemes[k]
        schemes[k] = {
            "cases": c["cases"], "payments_executed": c["payments_executed"],
            "share_by_count": round(c["cases"] / n_cases, 4), "uk_share_by_count": round(s.share_of_cases / tot, 4),
            "share_by_value": round(c["amount_eur_executed"] / eur, 4),
            "uk_share_by_value": round(uk_value[k] / sum(uk_value.values()), 4),
            "avg_loss_per_case_eur": round(c["amount_eur_executed"] / max(c["cases"], 1)),
            "uk_avg_loss_per_case_eur": round((s.uk_avg_loss_per_case_gbp or 0) * fp.gbp_eur),
        }
    con = duckdb.connect()
    q = f"""
      with p as (
        select coalesce(t.fraud_label, 'LEGIT') as grp, p.amount_eur, p.vop_result, s.*
        from '{world}/payments.parquet' p
        left join '{world}/transactions.parquet' t using (transaction_id)
        join '{world}/sessions.parquet' s using (session_id)
        where p.outcome = 'EXECUTED')
      select grp, count(*) as n, round(median(amount_eur), 2) as median_eur, round(avg(amount_eur), 2) as mean_eur,
             round(avg((vop_result = 'NO_MATCH')::int), 4) as vop_no_match,
             round(avg((vop_result = 'CLOSE_MATCH')::int), 4) as vop_close_match,
             {", ".join(f"round(avg(({c} is not null)::int), 4) as {c}__known, round(avg({c}::int), 4) as {c}__true_where_known" for c in SIGNALS)}
      from p group by grp order by n desc"""
    cur = con.execute(q)
    cols = [d[0] for d in cur.description]
    signals = {r[0]: dict(zip(cols[1:], r[1:])) for r in cur.fetchall()}
    new = con.execute(f"""
      select count(*) filter (where p.amount_eur >= 1000) as honest_new_payee_1000_plus,
             count(*) filter (where p.amount_eur >= 5000) as honest_new_payee_5000_plus
      from '{world}/payments.parquet' p left join '{world}/transactions.parquet' t using (transaction_id)
      join '{world}/sessions.parquet' s using (session_id)
      where p.outcome = 'EXECUTED' and coalesce(t.fraud_label, 'LEGIT') = 'LEGIT' and s.payee_added_in_session""").fetchone()
    out = {
        "world": str(world),
        "source": "UK Finance, Annual Fraud Report (2025 data): APP type shares by case count and "
                  "average loss per case — keys uk.app.by_type.2025 in calibration/findings.json; rate 1.17 EUR/GBP. "
                  "No per-type breakdown is published for Cyprus and the EU (EBA/ECB) — only overall rates, they are in calibration_check",
        "note": "count shares are deliberately skewed by min_cases_per_1000 floors (see intentional_inflation): rare "
                "schemes are inflated for learnability; FRAUD_OTHER in signals = PURCHASE + OTHER + incoming to mules",
        "fraud_share_by_count": rep["world"]["fraud_share_by_count_true"],
        "schemes": schemes, "signals_by_group": signals,
        "honest_new_payee_large": {"payments_1000_plus": new[0], "payments_5000_plus": new[1],
                                   "large_first_ops": rep["world"]["executed_ops_by_process"].get("large_first")},
    }
    (Path(out_file) if out_file else world / "proportions_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None), ensure_ascii=False, indent=1))
