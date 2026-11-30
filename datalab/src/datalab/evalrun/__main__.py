"""python -m datalab.evalrun --train <upload_dir> --test <имя>=<upload_dir> [--test ...] --out <dir>"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from datalab.evalrun import default_work_dir, run_eval


def _test(s: str) -> tuple[str, Path]:
    name, sep, path = s.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"ожидалось <имя>=<папка>, получено {s!r}")
    return name, Path(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Обучить сервис на одном наборе и оценить на других")
    p.add_argument("--train", type=Path, required=True, help="папка в upload-форме для обучения")
    p.add_argument("--test", type=_test, action="append", required=True, help="<имя>=<папка в upload-форме>")
    p.add_argument("--out", type=Path, required=True, help="куда положить report.json и report.md")
    p.add_argument("--work", type=Path, default=None, help="где TI_DATA_DIR прогонов (по умолчанию — новая временная папка; путь печатается)")
    p.add_argument("--eval-from", type=datetime.fromisoformat, default=None,
                   help="оценивать платежи с requested_at не раньше (ISO 8601 с зоной)")
    a = p.parse_args()
    tests = dict(a.test)
    if len(tests) != len(a.test):
        p.error("имена --test должны быть разными")
    work = a.work if a.work is not None else default_work_dir(a.out)
    print(f"evalrun: рабочие TI_DATA_DIR — {work}", file=sys.stderr, flush=True)
    rep = run_eval(a.train, tests, a.out, work_dir=work, eval_from=a.eval_from)
    print(json.dumps({"out": str(a.out), "work_dir": rep["work_dir"], "forced": rep["train"]["forced"],
                      "tests": {n: t.get("error") or "ok" for n, t in rep["tests"].items()},
                      "seconds": rep["seconds_total"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
