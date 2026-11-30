"""Settings paths: ``segments[retail_payment].budgets.challenge_or_above``.

A path is field names joined by dots; ``[key]`` after the segments list is a segment name
(``*`` — all segments, only when editing), after a dict — a key, after other lists — an element
index.
"""

from __future__ import annotations

import re
from typing import Any

_PATH = re.compile(r"^[A-Za-z_]\w*(\[[^\[\]]+\])*(\.[A-Za-z_]\w*(\[[^\[\]]+\])*)*$")
_PART = re.compile(r"([A-Za-z_]\w*)|\[([^\[\]]+)\]")

Token = tuple[str, str]
"""("field", name) or ("key", key)."""

MISSING = object()


class PathError(ValueError):
    pass


def parse_path(path: str) -> list[Token]:
    if not isinstance(path, str) or not _PATH.match(path):
        raise PathError(f"invalid path {path!r}: expected a form like segments[retail_payment].budgets.challenge_or_above")
    return [("field", m.group(1)) if m.group(1) else ("key", m.group(2)) for m in _PART.finditer(path)]


def format_path(tokens: list[Token]) -> str:
    out = ""
    for kind, v in tokens:
        out += (("." if out else "") + v) if kind == "field" else f"[{v}]"
    return out


def segment_pattern(path: str) -> str:
    """``segments[x].a`` → ``segments[*].a`` (path template without the segment name)."""
    return re.sub(r"^segments\[[^\]]+\]", "segments[*]", path)


def _child(node: Any, kind: str, key: str) -> Any:
    if kind == "field":
        return node.get(key, MISSING) if isinstance(node, dict) else MISSING
    if isinstance(node, dict):
        return node.get(key, MISSING)
    if isinstance(node, list):
        for item in node:
            if isinstance(item, dict) and item.get("name") == key:
                return item
        if key.isdigit() and int(key) < len(node):
            return node[int(key)]
    return MISSING


def get_path(data: Any, tokens: list[Token]) -> Any:
    node = data
    for kind, key in tokens:
        node = _child(node, kind, key)
        if node is MISSING:
            return MISSING
    return node


def set_path(data: Any, tokens: list[Token], value: Any) -> None:
    """Write a value at a path in the JSON representation (all intermediate nodes must exist)."""
    parent = get_path(data, tokens[:-1])
    kind, key = tokens[-1]
    if kind == "field" and isinstance(parent, dict) and key in parent:
        parent[key] = value
        return
    if kind == "key" and isinstance(parent, dict):
        parent[key] = value
        return
    if kind == "key" and isinstance(parent, list) and key.isdigit() and int(key) < len(parent):
        parent[int(key)] = value
        return
    raise PathError(f"no such location: {format_path(tokens)}")


def loc_to_path(loc: tuple[Any, ...], data: Any) -> str:
    """pydantic error loc → catalog path (segment index → its name)."""
    tokens: list[Token] = []
    node = data
    for part in loc:
        if isinstance(part, int):
            name = None
            if isinstance(node, list) and part < len(node) and isinstance(node[part], dict):
                name = node[part].get("name") if tokens and tokens[-1] == ("field", "segments") else None
            tokens.append(("key", str(name if name is not None else part)))
            node = node[part] if isinstance(node, list) and part < len(node) else MISSING
        else:
            p = str(part)
            tokens.append(("key" if _is_dict_key(tokens) else "field", p))
            node = node.get(p, MISSING) if isinstance(node, dict) else MISSING
    return format_path(tokens)


_DICT_FIELDS = {"flows", "scam_type_flows"}


def _is_dict_key(tokens: list[Token]) -> bool:
    return bool(tokens) and tokens[-1][0] == "field" and tokens[-1][1] in _DICT_FIELDS
