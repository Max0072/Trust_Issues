"""Settings catalog: walks DecisionConfig and nested types, texts from field ``description``."""

from __future__ import annotations

import types
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from ti.contracts import DecisionConfig, ModelVersions, SegmentPolicy, ThresholdFitReport
from ti.settings import _meta as M
from ti.settings._paths import MISSING, get_path, parse_path, segment_pattern

TITLE_SEP = " — "
LEAF_MODELS: tuple[type[BaseModel], ...] = (ModelVersions, ThresholdFitReport)
"""Nested models the catalog shows as a whole (read-only), not field by field."""


def split_description(desc: str | None) -> tuple[str, str] | None:
    """``"<Title> — <text>"`` → (title, description)."""
    if not desc or TITLE_SEP not in desc:
        return None
    title, text = desc.split(TITLE_SEP, 1)
    return title.strip(), text.strip()


def _unwrap_optional(ann: Any) -> tuple[Any, bool]:
    if get_origin(ann) in (Union, types.UnionType):
        args = get_args(ann)
        rest = [a for a in args if a is not type(None)]
        if len(rest) == 1:
            return rest[0], len(rest) < len(args)
    return ann, False


def _is_model(t: Any) -> bool:
    return isinstance(t, type) and issubclass(t, BaseModel)


def _enum_values(t: Any) -> list[Any] | None:
    if isinstance(t, type) and issubclass(t, Enum):
        return [e.value for e in t]
    if get_origin(t) is Literal:
        return list(get_args(t))
    return None


def type_info(fi: FieldInfo, key: str) -> tuple[str, dict[str, Any], bool]:
    """(type, allowed values/range, whether it can be null)."""
    ann, nullable = _unwrap_optional(fi.annotation)
    allowed: dict[str, Any] = {}
    origin = get_origin(ann)
    if (vals := _enum_values(ann)) is not None:
        kind, allowed["values"] = "enum", vals
    elif ann is bool:
        kind, allowed["values"] = "boolean", [True, False]
    elif ann is int:
        kind = "integer"
    elif ann is float:
        kind = "number"
    elif ann is str:
        kind = "string"
    elif ann is datetime or (isinstance(ann, type) and issubclass(ann, datetime)):
        kind = "datetime"
    elif origin is list:
        inner = get_args(ann)[0]
        if (vals := _enum_values(inner)) is not None:
            kind, allowed["values"] = "enum_list", vals
        else:
            kind = "list"
    elif origin is dict:
        kind = "object"
        k = get_args(ann)[0]
        if (vals := _enum_values(k)) is not None:
            allowed["keys"] = vals
        v = get_args(ann)[1]
        if (vals := _enum_values(v)) is not None:
            allowed["values"] = vals
    else:
        kind = "object"
    lo = hi = None
    for m in fi.metadata:
        for attr, is_lo in (("ge", True), ("gt", True), ("le", False), ("lt", False)):
            v = getattr(m, attr, None)
            if v is not None:
                if is_lo:
                    lo = v
                else:
                    hi = v
    lim = M.LIMITS.get(key, {})
    if "min" in lim:
        lo = lim["min"] if lo is None else max(lo, lim["min"])
    if "max" in lim:
        hi = lim["max"] if hi is None else min(hi, lim["max"])
    if kind in ("integer", "number"):
        if lo is not None:
            allowed["min"] = lo
        if hi is not None:
            allowed["max"] = hi
    return kind, allowed, nullable


def _item_models(fi: FieldInfo) -> list[type[BaseModel]]:
    """Models inside a list/dict field (list[Threshold] → [Threshold]; flows → Question,
    AnswerOption)."""
    out: list[type[BaseModel]] = []

    def visit(t: Any) -> None:
        t, _ = _unwrap_optional(t)
        if _is_model(t):
            if t not in out:
                out.append(t)
                for f in t.model_fields.values():
                    visit(f.annotation)
            return
        for a in get_args(t):
            visit(a)

    ann, _ = _unwrap_optional(fi.annotation)
    if get_origin(ann) in (list, dict):
        for a in get_args(ann):
            visit(a)
    return out


@dataclass(frozen=True)
class Leaf:
    path: str
    model: type[BaseModel]
    field: str
    group: bool = False
    """True — a container field (its fields are separate settings)."""

    @property
    def key(self) -> str:
        return f"{self.model.__name__}.{self.field}"

    @property
    def info(self) -> FieldInfo:
        return self.model.model_fields[self.field]

    @property
    def pattern(self) -> str:
        return segment_pattern(self.path)


def walk(segment_names: list[str]) -> list[Leaf]:
    """All DecisionConfig fields by catalog path (segments — by name)."""
    out: list[Leaf] = []

    def rec(model: type[BaseModel], prefix: str) -> None:
        for name, fi in model.model_fields.items():
            path = f"{prefix}.{name}" if prefix else name
            ann, _ = _unwrap_optional(fi.annotation)
            if model is DecisionConfig and name == "segments":
                out.append(Leaf(path, model, name, group=True))
                for seg in segment_names:
                    rec(SegmentPolicy, f"segments[{seg}]")
            elif _is_model(ann) and not issubclass(ann, LEAF_MODELS):
                out.append(Leaf(path, model, name, group=True))
                rec(ann, path)
            else:
                out.append(Leaf(path, model, name))

    rec(DecisionConfig, "")
    return out


def _texts(fi: FieldInfo, key: str) -> tuple[str, str]:
    parsed = split_description(fi.description)
    if parsed is None:
        return key, fi.description or ""
    return parsed


def _jsonable(v: Any) -> Any:
    if isinstance(v, BaseModel):
        return v.model_dump(mode="json", by_alias=True)
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {(k.value if isinstance(k, Enum) else k): _jsonable(x) for k, x in v.items()}
    return v


def _field_default(fi: FieldInfo) -> Any:
    if fi.is_required():
        return None
    return _jsonable(fi.get_default(call_default_factory=True))


def _value(data: dict[str, Any] | None, path: str) -> Any:
    if data is None:
        return None
    v = get_path(data, parse_path(path))
    return None if v is MISSING else v


def item_fields(fi: FieldInfo) -> list[dict[str, Any]]:
    out = []
    for model in _item_models(fi):
        for name, sub in model.model_fields.items():
            key = f"{model.__name__}.{name}"
            title, desc = _texts(sub, key)
            kind, allowed, nullable = type_info(sub, key)
            out.append({"field": key, "name": name, "title": title, "description": desc, "type": kind,
                        "allowed": allowed, "nullable": nullable, "unit": M.UNITS.get(key)})
    return out


def _model_dep(key: str) -> str | None:
    return M.MODEL_DEPENDENCY.get(key) or M.MODEL_DEPENDENCY.get(key.split(".")[0])


def _applies(leaf: Leaf) -> dict[str, Any]:
    if leaf.key in M.READ_ONLY:
        return {"immediately": None, "note": M.READ_ONLY_APPLIES}
    note = M.APPLIES.get(leaf.key) or M.APPLIES.get(leaf.model.__name__) or M.DEFAULT_APPLIES
    return {"immediately": True, "note": note}


def entry(leaf: Leaf, current: dict[str, Any] | None, defaults: dict[str, Any] | None) -> dict[str, Any]:
    fi = leaf.info
    title, desc = _texts(fi, leaf.key)
    kind, allowed, nullable = type_info(fi, leaf.key)
    default = _value(defaults, leaf.path) if defaults is not None else None
    if default is None:
        default = _field_default(fi)
    editable = leaf.key not in M.READ_ONLY
    dep = _model_dep(leaf.key)
    e: dict[str, Any] = {
        "path": leaf.path,
        "pattern": leaf.pattern,
        "field": leaf.key,
        "title": title,
        "description": desc,
        "type": kind,
        "unit": M.UNITS.get(leaf.key),
        "allowed": allowed,
        "nullable": nullable,
        "default": default,
        "current": _value(current, leaf.path),
        "depends_on_models": dep is not None,
        "model": dep,
        "editable": editable,
        "change": {**M.PATCH_ROUTE, "path": leaf.path} if editable else None,
        "applies": _applies(leaf),
    }
    if kind in ("list", "object") and (items := item_fields(fi)):
        e["item_fields"] = items
    return e


def _group(leaf: Leaf) -> dict[str, Any]:
    title, desc = _texts(leaf.info, leaf.key)
    return {"path": leaf.path, "field": leaf.key, "title": title, "description": desc}


def segment_names(current: DecisionConfig | None, defaults: DecisionConfig) -> list[str]:
    return [s.name for s in (current or defaults).segments]


def config_sections(
    current: DecisionConfig | None, defaults: DecisionConfig
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Section → {"settings": [...], "groups": [...]} for DecisionConfig fields."""
    cur = current.model_dump(mode="json", by_alias=True) if current is not None else None
    dft = defaults.model_dump(mode="json", by_alias=True)
    out: dict[str, dict[str, list[dict[str, Any]]]] = {s: {"settings": [], "groups": []} for s in M.SECTION_IDS}
    for leaf in walk(segment_names(current, defaults)):
        if leaf.group:
            sec = M.GROUP_SECTION.get(leaf.key)
            if sec:
                out[sec]["groups"].append(_group(leaf))
            continue
        out[M.FIELD_SECTION.get(leaf.key, "service")]["settings"].append(entry(leaf, cur, dft))
    return out


def editable_leaves(config: DecisionConfig) -> dict[str, Leaf]:
    return {lf.path: lf for lf in walk([s.name for s in config.segments]) if not lf.group and lf.key not in M.READ_ONLY}


def flatten(config: DecisionConfig, names: list[str] | None = None) -> dict[str, Any]:
    """Path → value over all settings (without version service fields) — for version diffs."""
    data = config.model_dump(mode="json", by_alias=True)
    out: dict[str, Any] = {}
    for leaf in walk(names if names is not None else [s.name for s in config.segments]):
        if leaf.group or leaf.key in M.VOLATILE:
            continue
        v = get_path(data, parse_path(leaf.path))
        out[leaf.path] = v
    return out


def diff(before: DecisionConfig | None, after: DecisionConfig) -> list[dict[str, Any]]:
    """The "before → after" difference by catalog path. No ``before`` — empty."""
    if before is None:
        return []
    names = [s.name for s in before.segments]
    names += [s.name for s in after.segments if s.name not in names]
    a, b = flatten(before, names), flatten(after, names)
    out = []
    for path in a:
        x = None if a[path] is MISSING else a[path]
        y = None if b[path] is MISSING else b[path]
        if x != y:
            out.append({"path": path, "before": x, "after": y})
    return out
