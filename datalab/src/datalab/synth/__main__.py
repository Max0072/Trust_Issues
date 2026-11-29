"""python -m datalab.synth --out <dir> [--customers N] [--seed S] [--params <json>] [--profile <имя>]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datalab.synth import PROFILES, generate
from datalab.synth.params import load_overrides


def main() -> None:
    p = argparse.ArgumentParser(description="Синтетический мир BoC → upload-форма Trust Issues")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--customers", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--params", type=Path, default=None, help="JSON с переопределениями параметров")
    p.add_argument("--profile", default="base", choices=sorted(PROFILES))
    a = p.parse_args()
    s = generate(a.out, customers=a.customers, seed=a.seed, params=load_overrides(a.params), profile=a.profile)
    print(json.dumps({"out": s.out_dir, "rows": s.rows, "period": [s.period_from.isoformat(), s.period_to.isoformat()],
                      "elapsed_s": s.extra.get("elapsed_s"), "mules": s.extra.get("mules")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
