"""Изоляция пакетов guard (разбор импортов через ast).

1. Из ядра в guard/src импортируется только ti.contracts.
2. lifecycle, cases, support, storage, core_client импортируют из guard только guard.contracts и себя.
3. guard.contracts не импортирует другие пакеты guard. Сборка — только в guard.api.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "guard"
ISOLATED = ("lifecycle", "cases", "support", "storage", "core_client")


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append(node.module)
            out += [f"{node.module}.{a.name}" for a in node.names if node.module == "guard"]
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            out.append("<relative>")
    return out


def _package(path: Path) -> str:
    rel = path.relative_to(SRC)
    return rel.parts[0].removesuffix(".py") if rel.parts else ""


def test_only_ti_contracts_from_core() -> None:
    bad = []
    for f in SRC.rglob("*.py"):
        for m in _imports(f):
            if (m == "ti" or m.startswith("ti.")) and not (m == "ti.contracts" or m.startswith("ti.contracts.")):
                bad.append(f"{f.relative_to(SRC)}: {m}")
    assert not bad, bad


def test_packages_do_not_import_each_other() -> None:
    bad = []
    for f in SRC.rglob("*.py"):
        pkg = _package(f)
        for m in _imports(f):
            if m == "<relative>":
                bad.append(f"{f.relative_to(SRC)}: относительный импорт")
                continue
            if not (m == "guard" or m.startswith("guard.")):
                continue
            parts = m.split(".")
            target = parts[1] if len(parts) > 1 else ""
            if pkg in ISOLATED and target not in ("contracts", pkg):
                bad.append(f"{f.relative_to(SRC)}: {m}")
            if pkg == "contracts" and target != "contracts":
                bad.append(f"{f.relative_to(SRC)}: {m}")
    assert not bad, bad


def test_assembly_only_in_api() -> None:
    """Импортировать несколько пакетов guard может только guard.api."""
    for f in SRC.rglob("*.py"):
        pkg = _package(f)
        targets = {m.split(".")[1] for m in _imports(f) if m.startswith("guard.") and len(m.split(".")) > 1}
        targets -= {"contracts", pkg}
        if targets:
            assert pkg == "api", f"{f.relative_to(SRC)} импортирует {targets}"
    assert (SRC / "api").is_dir()
