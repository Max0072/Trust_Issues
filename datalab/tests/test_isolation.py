"""datalab isolation: only ti.contracts is taken from the service; datalab packages do not import each other."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "datalab"


def _imports(path: Path) -> list[str]:
    out: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out.append(node.module)
    return out


def test_only_contracts_and_own_package() -> None:
    bad: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC)
        own = f"datalab.{rel.parts[0]}" if len(rel.parts) > 1 else "datalab"
        for imp in _imports(path):
            if imp == "ti" or (imp.startswith("ti.") and not (imp + ".").startswith("ti.contracts.")):
                bad.append(f"{rel}: {imp}")
            if imp.startswith("datalab.") and not (imp + ".").startswith(own + "."):
                bad.append(f"{rel}: {imp}")
    assert not bad, bad
