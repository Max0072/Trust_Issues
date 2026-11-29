"""python -m datalab.scenarios --dataset <demo-набор> --release <TI_DATA_DIR с выпуском> --out <dir> [--only k1,k2]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datalab.scenarios import run


def main() -> None:
    p = argparse.ArgumentParser(description="Сетка сценариев по клиентам демо-набора на локальном сервисе")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True, help="TI_DATA_DIR с обученным выпуском и порогами")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", default=None, help="ключи вариантов через запятую")
    a = p.parse_args()
    res = run(a.dataset, a.release, a.out, only=a.only.split(",") if a.only else None)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
