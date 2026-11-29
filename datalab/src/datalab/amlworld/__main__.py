"""python -m datalab.amlworld --trans <csv> [--accounts <csv>] --out <dir>"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datalab.amlworld import convert


def main() -> None:
    p = argparse.ArgumentParser(description="IBM AMLworld → upload-форма Trust Issues")
    p.add_argument("--trans", type=Path, required=True, help="*_Trans.csv")
    p.add_argument("--accounts", type=Path, default=None, help="*_accounts.csv (необязательно)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--home-banks", default="top:20", help="all | top:N | id через запятую")
    p.add_argument("--mule-rule", choices=["any", "receiver", "intermediary"], default="any")
    p.add_argument("--label-delay-days", type=int, default=14)
    a = p.parse_args()
    report = convert(
        a.trans, a.out, accounts_csv=a.accounts, home_banks=a.home_banks,
        mule_rule=a.mule_rule, label_delay_days=a.label_delay_days,
    )
    print(json.dumps({k: report[k] for k in ("period", "rows", "labels")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
