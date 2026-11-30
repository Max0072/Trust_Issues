"""python -m datalab.mule_baseline --upload <dir> --out <dir>"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datalab.mule_baseline import build_features, train


def main() -> None:
    p = argparse.ArgumentParser(description="Baseline model 3 on a dataset in upload form")
    p.add_argument("--upload", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    features = a.out / "features.parquet"
    build_features(a.upload, features)
    report = train(features, a.out)
    print(json.dumps({k: v for k, v in report.items() if k != "not_computed"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
