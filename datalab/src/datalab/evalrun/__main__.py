"""python -m datalab.evalrun --train <upload_dir> --test <name>=<upload_dir> [--test ...] --out <dir>"""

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
        raise argparse.ArgumentTypeError(f"expected <name>=<folder>, got {s!r}")
    return name, Path(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the service on one dataset and evaluate on others")
    p.add_argument("--train", type=Path, required=True, help="folder in upload form for training")
    p.add_argument("--test", type=_test, action="append", required=True, help="<name>=<folder in upload form>")
    p.add_argument("--out", type=Path, required=True, help="where to put report.json and report.md")
    p.add_argument("--work", type=Path, default=None, help="where the runs' TI_DATA_DIRs go (default: a new temp folder; the path is printed)")
    p.add_argument("--eval-from", type=datetime.fromisoformat, default=None,
                   help="evaluate payments with requested_at not earlier than this (ISO 8601 with time zone)")
    a = p.parse_args()
    tests = dict(a.test)
    if len(tests) != len(a.test):
        p.error("--test names must be distinct")
    work = a.work if a.work is not None else default_work_dir(a.out)
    print(f"evalrun: working TI_DATA_DIRs — {work}", file=sys.stderr, flush=True)
    rep = run_eval(a.train, tests, a.out, work_dir=work, eval_from=a.eval_from)
    print(json.dumps({"out": str(a.out), "work_dir": rep["work_dir"], "forced": rep["train"]["forced"],
                      "tests": {n: t.get("error") or "ok" for n, t in rep["tests"].items()},
                      "seconds": rep["seconds_total"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
