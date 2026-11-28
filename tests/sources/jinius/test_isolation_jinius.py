"""ti.sources.jinius импортирует только ti.contracts и себя (правило изоляции BUILD.md)."""

from __future__ import annotations

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[3] / "src" / "ti" / "sources" / "jinius"


def _ti_imports(path: Path) -> list[str]:
    out: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: относительный импорт"
            out.append(node.module or "")
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in {
                "import_module", "__import__"}:
            out += [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    return [m for m in out if m == "ti" or m.startswith("ti.")]


def test_only_contracts_and_self():
    files = sorted(PKG.glob("*.py"))
    assert files
    bad = [(f.name, m) for f in files for m in _ti_imports(f)
           if not (m == "ti.contracts" or m.startswith("ti.contracts.") or m.startswith("ti.sources.jinius"))]
    assert bad == []
