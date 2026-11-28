"""Правило изоляции (BUILD.md): модуль импортирует только ti.contracts и собственный пакет.

Исключения — слой сборки ti.cli и ti.api. ti.contracts не импортирует ничего из ti, кроме себя.
Проверяется разбором импортов через ast (включая importlib.import_module("ti...") и __import__).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "ti"

ASSEMBLY = {"cli", "api"}
EXPECTED = {"sources.generator", "datasets", "features", "training", "models", "decision", "registry", "mule",
            "monitoring", "storage"}
"""Модули, которые точно должны быть; новые пакеты ti.<модуль> подхватываются сами (_discover)."""


def _discover() -> list[str]:
    """Каждый пакет src/ti/<имя>/ (кроме слоя сборки и контрактов) — модуль; sources — по подпакетам."""
    out: list[str] = []
    for p in sorted(SRC.iterdir()):
        if not (p.is_dir() and (p / "__init__.py").exists()) or p.name in ASSEMBLY | {"contracts"}:
            continue
        if p.name == "sources":
            out += [f"sources.{q.name}" for q in sorted(p.iterdir()) if q.is_dir() and (q / "__init__.py").exists()]
        else:
            out.append(p.name)
    return out


MODULES = _discover()


def _imports(path: Path) -> list[tuple[int, str]]:
    """Абсолютные имена импортируемых модулей ti.* в файле (относительные приводятся к абсолютным)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(SRC.parent).with_suffix("")
    pkg_parts = list(rel.parts[:-1]) if rel.name != "__init__" else list(rel.parts[:-1])
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)] if node.level > 1 else pkg_parts
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if mod == "ti" or (node.level and not node.module):
                out += [(node.lineno, f"{mod}.{a.name}") for a in node.names]
            else:
                out.append((node.lineno, mod))
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in {"import_module", "__import__"} and node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str):
                    out.append((node.lineno, node.args[0].value))
    return [(ln, m) for ln, m in out if m == "ti" or m.startswith("ti.")]


def _allowed(module: str, imported: str) -> bool:
    own = f"ti.{module}"
    return (
        imported == "ti.contracts"
        or imported.startswith("ti.contracts.")
        or imported == own
        or imported.startswith(own + ".")
    )


def _files(module: str) -> list[Path]:
    root = SRC.joinpath(*module.split("."))
    return sorted(root.rglob("*.py"))


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_only_contracts_and_itself(module: str) -> None:
    files = _files(module)
    assert files, f"нет пакета ti.{module}"
    bad = [
        f"{p.relative_to(SRC.parent)}:{ln}: {imp}"
        for p in files
        for ln, imp in _imports(p)
        if not _allowed(module, imp)
    ]
    assert not bad, "запрещённые импорты:\n" + "\n".join(bad)


def test_contracts_import_nothing_else() -> None:
    bad = [
        f"{p.relative_to(SRC.parent)}:{ln}: {imp}"
        for p in _files("contracts")
        for ln, imp in _imports(p)
        if not _allowed("contracts", imp)
    ]
    assert not bad, "\n".join(bad)


def test_expected_modules_present() -> None:
    assert EXPECTED <= set(MODULES), sorted(EXPECTED - set(MODULES))


def test_every_package_is_covered() -> None:
    """Новый пакет в src/ti должен попасть либо в MODULES, либо в слой сборки."""
    top = {p.name for p in SRC.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    top |= {p.stem for p in SRC.glob("*.py") if p.stem != "__init__"}
    known = {m.split(".")[0] for m in MODULES} | ASSEMBLY | {"contracts"}
    assert top <= known, f"не покрыты правилом изоляции: {sorted(top - known)}"
    sources = {p.name for p in (SRC / "sources").iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    assert sources <= {m.split(".", 1)[1] for m in MODULES if m.startswith("sources.")}


def test_checker_catches_violation(tmp_path: Path) -> None:
    """Самопроверка разбора: запрещённые формы импорта видны."""
    fake = SRC / "decision" / "_probe_tmp.py"
    fake.write_text(
        "import ti.models\nfrom ti import features\nfrom ti.contracts import Decision\n"
        "import importlib\nimportlib.import_module('ti.training')\nfrom . import x\n",
        encoding="utf-8",
    )
    try:
        found = {imp for _, imp in _imports(fake) if not _allowed("decision", imp)}
    finally:
        fake.unlink()
    assert found == {"ti.models", "ti.features", "ti.training"}
