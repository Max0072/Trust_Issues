"""python -m datalab.demosplit --src <upload> --demo <dir> [--train <dir>]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datalab.demosplit import split


def main() -> None:
    p = argparse.ArgumentParser(description="Мир → отдельный демо-датасет (и, по желанию, мир без персон демо)")
    p.add_argument("--src", type=Path, required=True, help="папка мира в upload-форме")
    p.add_argument("--demo", type=Path, required=True)
    p.add_argument("--train", type=Path, default=None, help="необязательно: мир без персон демо")
    a = p.parse_args()
    print(json.dumps(split(a.src, a.demo, a.train), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
